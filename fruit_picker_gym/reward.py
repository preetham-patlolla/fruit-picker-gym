"""Pure reward logic for the fruit picker task, kept free of PyBullet so it can be unit tested."""

from dataclasses import dataclass

SUCCESS_REWARD = 20.0
GRASP_REWARD = 10.0
LIFT_REWARD = 12.0
MAX_APPROACH_REWARD = 5.0
APPROACH_THRESHOLD_M = 0.2
LIFT_HEIGHT_M = 0.10
STEP_PENALTY = -0.1
FLOOR_PENALTY = -30.0
GRIPPER_MIN_Z_M = -0.01


@dataclass(frozen=True)
class RewardInputs:
    """Per-step quantities measured by the environment."""

    gripper_z: float
    finger_to_fruit_distance: float
    grasped: bool
    fruit_height_gain: float
    fruit_in_target_tray: bool


def approach_reward(distance: float) -> float:
    """Linear shaping from MAX_APPROACH_REWARD at contact down to 0 at APPROACH_THRESHOLD_M."""
    if distance >= APPROACH_THRESHOLD_M:
        return 0.0
    closeness = 1.0 - max(distance, 0.0) / APPROACH_THRESHOLD_M
    return MAX_APPROACH_REWARD * closeness


def is_lifted(fruit_height_gain: float) -> bool:
    """True once the fruit is at least LIFT_HEIGHT_M above where it rested after reset."""
    return fruit_height_gain >= LIFT_HEIGHT_M


def compute_reward(inputs: RewardInputs) -> tuple[float, bool]:
    """Return (reward, terminated) for one step."""
    if inputs.gripper_z < GRIPPER_MIN_Z_M:
        return FLOOR_PENALTY, True

    if inputs.fruit_in_target_tray:
        return SUCCESS_REWARD, True

    reward = STEP_PENALTY + approach_reward(inputs.finger_to_fruit_distance)
    if inputs.grasped and is_lifted(inputs.fruit_height_gain):
        reward += LIFT_REWARD
    elif inputs.grasped:
        reward += GRASP_REWARD
    return reward, False
