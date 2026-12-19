"""PPO training, evaluation, and single-episode inference for FruitPicker-v0."""

import logging
from dataclasses import dataclass
from pathlib import Path

import gymnasium
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecNormalize

import fruit_picker_gym  # noqa: F401  registers FruitPicker-v0
from config import Config
from fruit_picker_gym.wrappers import GrayscaleResizeObservation

ENV_ID = "FruitPicker-v0"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EpisodeResult:
    reward: float
    length: int
    is_success: bool


@dataclass(frozen=True)
class EvalResult:
    mean_reward: float
    std_reward: float
    success_rate: float
    episodes: list[EpisodeResult]


class Trainer:
    def __init__(self, config: Config):
        self.config = config

    @property
    def model_file(self) -> Path:
        return Path(f"{self.config.checkpoint_path}.zip")

    @property
    def stats_file(self) -> Path:
        return Path(f"{self.config.checkpoint_path}_vecnormalize.pkl")

    def make_env(self, render_mode: str | None = None) -> gymnasium.Env:
        """Single environment with the observation wrapper the configured mode needs."""
        env = gymnasium.make(ENV_ID, max_episode_steps=self.config.max_episode_steps, render_mode=render_mode)
        if self.config.observation == "image":
            env = GrayscaleResizeObservation(env)
        return env

    def train(self) -> PPO:
        cfg = self.config
        probe = self.make_env()
        try:
            check_env(probe, warn=True)
        finally:
            probe.close()

        venv = self._make_vec_env()
        norm_obs = cfg.normalize_obs and cfg.observation == "state"
        if norm_obs or cfg.normalize_reward:
            venv = VecNormalize(venv, norm_obs=norm_obs, norm_reward=cfg.normalize_reward)

        model = PPO(
            cfg.policy,
            venv,
            n_steps=cfg.n_steps,
            batch_size=cfg.batch_size,
            device=cfg.device,
            seed=cfg.seed,
            verbose=1,
        )
        model.learn(total_timesteps=cfg.total_timesteps)

        self.model_file.parent.mkdir(parents=True, exist_ok=True)
        model.save(self.model_file)
        if isinstance(venv, VecNormalize):
            venv.save(self.stats_file)
        else:
            self.stats_file.unlink(missing_ok=True)
        venv.close()
        logger.info("Saved model to %s", self.model_file)
        return model

    def evaluate(self, n_episodes: int = 5, gui: bool = False) -> EvalResult:
        model, venv = self._load(gui)
        try:
            episodes = [self._run_episode(model, venv) for _ in range(n_episodes)]
        finally:
            venv.close()
        rewards = np.array([e.reward for e in episodes])
        return EvalResult(
            mean_reward=float(rewards.mean()),
            std_reward=float(rewards.std()),
            success_rate=float(np.mean([e.is_success for e in episodes])),
            episodes=episodes,
        )

    def infer(self, gui: bool = False) -> EpisodeResult:
        """Run one deterministic episode with the saved policy."""
        return self.evaluate(n_episodes=1, gui=gui).episodes[0]

    def _make_vec_env(self, render_mode: str | None = None) -> VecEnv:
        return DummyVecEnv([lambda: Monitor(self.make_env(render_mode))])

    def _load(self, gui: bool) -> tuple[PPO, VecEnv]:
        venv = self._make_vec_env(render_mode="human" if gui else None)
        if self.stats_file.exists():
            venv = VecNormalize.load(str(self.stats_file), venv)
            venv.training = False
            venv.norm_reward = False
        model = PPO.load(self.model_file, env=venv, device=self.config.device)
        return model, venv

    @staticmethod
    def _run_episode(model: PPO, venv: VecEnv) -> EpisodeResult:
        obs = venv.reset()
        total, length, done, info = 0.0, 0, False, {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = venv.step(action)
            total += float(rewards[0])
            length += 1
            done, info = bool(dones[0]), infos[0]
        return EpisodeResult(reward=total, length=length, is_success=bool(info.get("is_success", False)))
