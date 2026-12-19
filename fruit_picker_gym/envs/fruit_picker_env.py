"""Franka Panda fruit sorting environment built on PyBullet."""

import logging
from pathlib import Path
from typing import Any

import gymnasium
import numpy as np
import pybullet as p
import pybullet_data
from gymnasium import spaces
from pybullet_utils.bullet_client import BulletClient

from fruit_picker_gym.reward import RewardInputs, compute_reward

logger = logging.getLogger(__name__)

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

EE_LINK = 11
FINGER_JOINTS = (9, 10)
ARM_JOINTS = tuple(range(7))
ARM_REST_POSES = (-1.57, 0.215, 0.0, -2.57, 0.0, 2.356, 2.356)
FINGER_MAX_OPENING_M = 0.04
ACTION_SCALE_M = 0.05
SETTLE_STEPS = 20
OBS_BOUND = 2.0

MIX_TRAY_POS = (-0.05, -0.6, 0.0)
SPAWN_HALF_EXTENT_M = 0.1
SPAWN_Z_M = 0.05

# Fruit name -> (URDF path relative to ASSETS_DIR, base position of its destination tray).
FRUITS: dict[str, tuple[str, tuple[float, float, float]]] = {
    "strawberry": ("strawberry/strawberry.urdf", (0.4, 0.45, 0.0)),
    "pear": ("pear/pear.urdf", (-0.4, 0.45, 0.0)),
}


class FruitPickerEnv(gymnasium.Env):
    """Pick the spawned fruit from the mixed tray and drop it in its destination tray.

    Observation (state mode), float32 shape (11,):
    gripper_xyz (3), finger joint positions (2), fruit_xyz (3), target_tray_xyz (3).

    Action, float32 shape (4,) in [-1, 1]:
    gripper dx, dy, dz (scaled by ACTION_SCALE_M) and finger opening (-1 closed, 1 open).
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode: str | None = None, image_size: tuple[int, int] = (120, 160)):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode {render_mode!r}")
        self.render_mode = render_mode
        self.image_size = image_size

        self._gui = render_mode == "human"
        self._p = BulletClient(connection_mode=p.GUI if self._gui else p.DIRECT)
        if self._gui:
            self._p.resetDebugVisualizerCamera(
                cameraDistance=1.8, cameraYaw=-60, cameraPitch=-40, cameraTargetPosition=[0.0, -0.1, 0.0]
            )

        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(-OBS_BOUND, OBS_BOUND, shape=(11,), dtype=np.float32)
        self._orientation = self._p.getQuaternionFromEuler([0.0, -np.pi, np.pi / 2.0])

        self.panda_uid = -1
        self.fruit_uid = -1
        self.target_tray_uid = -1
        self.fruit_name = ""
        self._fruit_rest_z = 0.0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        pb = self._p
        pb.resetSimulation()
        if self._gui:
            pb.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
        pb.setGravity(0, 0, -10)

        data = Path(pybullet_data.getDataPath())
        pb.loadURDF(str(data / "plane.urdf"), basePosition=[0, 0, -0.65])
        self.panda_uid = pb.loadURDF(
            str(data / "franka_panda/panda.urdf"), useFixedBase=True, flags=p.URDF_USE_SELF_COLLISION
        )
        for joint, pose in zip(ARM_JOINTS, ARM_REST_POSES):
            pb.resetJointState(self.panda_uid, joint, pose)
        for joint in FINGER_JOINTS:
            pb.resetJointState(self.panda_uid, joint, FINGER_MAX_OPENING_M)

        pb.loadURDF(str(data / "table/table.urdf"), basePosition=[0.0, -0.4, -0.65])
        pb.loadURDF(str(data / "table/table.urdf"), basePosition=[0.0, 0.6, -0.65])
        pb.loadURDF(str(data / "tray/traybox.urdf"), basePosition=list(MIX_TRAY_POS))
        tray_uids = {
            name: pb.loadURDF(str(data / "tray/traybox.urdf"), basePosition=list(tray_pos))
            for name, (_, tray_pos) in FRUITS.items()
        }

        self.fruit_name = str(self.np_random.choice(list(FRUITS)))
        offset = self.np_random.uniform(-SPAWN_HALF_EXTENT_M, SPAWN_HALF_EXTENT_M, size=2)
        spawn = [MIX_TRAY_POS[0] + offset[0], MIX_TRAY_POS[1] + offset[1], SPAWN_Z_M]
        self.fruit_uid = pb.loadURDF(str(ASSETS_DIR / FRUITS[self.fruit_name][0]), basePosition=spawn)
        self.target_tray_uid = tray_uids[self.fruit_name]

        self._hold_arm_at_rest()
        for _ in range(SETTLE_STEPS):
            pb.stepSimulation()
        self._fruit_rest_z = self._fruit_xyz()[2]

        if self._gui:
            pb.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
        logger.debug("reset fruit=%s spawn=%s", self.fruit_name, spawn)
        return self._observation(), self._info(success=False)

    def step(self, action):
        pb = self._p
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        gripper = np.array(pb.getLinkState(self.panda_uid, EE_LINK)[0])
        target = gripper + action[:3] * ACTION_SCALE_M
        fingers = float((action[3] + 1.0) / 2.0 * FINGER_MAX_OPENING_M)

        joint_poses = pb.calculateInverseKinematics(self.panda_uid, EE_LINK, target.tolist(), self._orientation)
        pb.setJointMotorControlArray(
            self.panda_uid,
            list(ARM_JOINTS) + list(FINGER_JOINTS),
            p.POSITION_CONTROL,
            targetPositions=list(joint_poses[: len(ARM_JOINTS)]) + [fingers, fingers],
        )
        pb.stepSimulation()

        fruit_xyz = self._fruit_xyz()
        inputs = RewardInputs(
            gripper_z=float(pb.getLinkState(self.panda_uid, EE_LINK)[0][2]),
            finger_to_fruit_distance=self._finger_to_fruit_distance(),
            grasped=self._grasped(),
            fruit_height_gain=fruit_xyz[2] - self._fruit_rest_z,
            fruit_in_target_tray=self._in_target_tray(fruit_xyz),
        )
        reward, terminated = compute_reward(inputs)
        logger.debug("step action=%s inputs=%s reward=%.3f terminated=%s", action, inputs, reward, terminated)
        return self._observation(), float(reward), terminated, False, self._info(inputs.fruit_in_target_tray)

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            return self.capture_rgb()
        return None

    def capture_rgb(self) -> np.ndarray:
        """Top-down RGB frame of the mixed tray, uint8 shape (height, width, 3)."""
        height, width = self.image_size
        view = self._p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[0.1, -0.6, 0.2], distance=0.7, yaw=0, pitch=-90, roll=0, upAxisIndex=2
        )
        proj = self._p.computeProjectionMatrixFOV(fov=60, aspect=width / height, nearVal=0.1, farVal=100.0)
        renderer = p.ER_BULLET_HARDWARE_OPENGL if self._gui else p.ER_TINY_RENDERER
        _, _, px, _, _ = self._p.getCameraImage(
            width=width, height=height, viewMatrix=view, projectionMatrix=proj, renderer=renderer
        )
        return np.reshape(np.asarray(px, dtype=np.uint8), (height, width, 4))[:, :, :3]

    def close(self) -> None:
        if self._p is None:
            return
        # Disconnect by id and mark the client closed, so BulletClient.__del__ cannot later
        # disconnect a reused id that now belongs to another environment.
        p.disconnect(physicsClientId=self._p._client)
        self._p._client = -1
        self._p = None

    def _hold_arm_at_rest(self) -> None:
        self._p.setJointMotorControlArray(
            self.panda_uid,
            list(ARM_JOINTS) + list(FINGER_JOINTS),
            p.POSITION_CONTROL,
            targetPositions=list(ARM_REST_POSES) + [FINGER_MAX_OPENING_M] * 2,
        )

    def _fruit_xyz(self) -> np.ndarray:
        return np.array(self._p.getBasePositionAndOrientation(self.fruit_uid)[0])

    def _observation(self) -> np.ndarray:
        pb = self._p
        gripper = pb.getLinkState(self.panda_uid, EE_LINK)[0]
        fingers = [pb.getJointState(self.panda_uid, j)[0] for j in FINGER_JOINTS]
        tray = pb.getBasePositionAndOrientation(self.target_tray_uid)[0]
        obs = np.concatenate([gripper, fingers, self._fruit_xyz(), tray]).astype(np.float32)
        return np.clip(obs, -OBS_BOUND, OBS_BOUND)

    def _info(self, success: bool) -> dict[str, Any]:
        return {"fruit": self.fruit_name, "is_success": bool(success)}

    def _finger_to_fruit_distance(self) -> float:
        points = self._p.getClosestPoints(
            bodyA=self.panda_uid, bodyB=self.fruit_uid, distance=2.0, linkIndexA=FINGER_JOINTS[0]
        )
        return min((pt[8] for pt in points), default=2.0)

    def _grasped(self) -> bool:
        return all(
            self._p.getContactPoints(bodyA=self.panda_uid, bodyB=self.fruit_uid, linkIndexA=link)
            for link in FINGER_JOINTS
        )

    def _in_target_tray(self, fruit_xyz: np.ndarray) -> bool:
        low, high = self._p.getAABB(self.target_tray_uid)
        return bool(np.all(fruit_xyz > np.array(low)) and np.all(fruit_xyz < np.array(high)))
