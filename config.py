"""Training configuration loaded from a JSON file."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Config(BaseModel):
    """PPO and preprocessing settings. Unknown keys are rejected to catch typos."""

    model_config = ConfigDict(extra="forbid")

    observation: Literal["state", "image"] = Field(
        default="image", description="'state' trains MlpPolicy on the (11,) vector, 'image' trains CnnPolicy on 84x84 grayscale"
    )
    total_timesteps: int = Field(default=2_000_000, gt=0)
    max_episode_steps: int = Field(default=2048, gt=0, description="Steps before the episode is truncated")
    n_steps: int = Field(default=4096, gt=0, description="Rollout length per policy update")
    batch_size: int = Field(default=128, gt=0)
    device: str = Field(default="auto", description="Torch device: auto, cpu, or cuda")
    seed: int | None = None
    checkpoint_path: str = Field(
        default="models/fruit_picker_ppo", description="Path prefix for the saved .zip and VecNormalize stats"
    )
    normalize_obs: bool = Field(default=False, description="Normalize observations (state mode only)")
    normalize_reward: bool = Field(default=True, description="Normalize rewards with a running return estimate")

    @property
    def policy(self) -> str:
        return "CnnPolicy" if self.observation == "image" else "MlpPolicy"

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
