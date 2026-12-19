import numpy as np
import pytest
from stable_baselines3 import PPO

from config import Config
from trainer import Trainer


def small_config(tmp_path, observation: str, steps: int) -> Config:
    return Config(
        observation=observation,
        total_timesteps=steps,
        n_steps=steps,
        batch_size=steps // 2,
        max_episode_steps=16,
        device="cpu",
        seed=0,
        checkpoint_path=str(tmp_path / "model"),
        normalize_obs=observation == "state",
        normalize_reward=True,
    )


def test_state_ppo_smoke_and_save_load_round_trip(tmp_path):
    trainer = Trainer(small_config(tmp_path, "state", steps=64))
    model = trainer.train()
    assert trainer.model_file.exists()
    assert trainer.stats_file.exists()

    loaded = PPO.load(trainer.model_file, device="cpu")
    obs = np.zeros(11, dtype=np.float32)
    expected, _ = model.predict(obs, deterministic=True)
    action, _ = loaded.predict(obs, deterministic=True)
    np.testing.assert_allclose(action, expected)
    assert loaded.action_space.contains(action)

    result = trainer.evaluate(n_episodes=1)
    assert result.episodes[0].length <= 16
    assert np.isfinite(result.mean_reward)


def test_image_ppo_smoke(tmp_path):
    trainer = Trainer(small_config(tmp_path, "image", steps=32))
    model = trainer.train()
    assert model.policy.__class__.__name__ == "ActorCriticCnnPolicy"
    assert model.policy.normalize_images

    episode = trainer.infer()
    assert episode.length <= 16


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError):
        Config.model_validate({"policy": "CnnPolicy"})


def test_config_derives_policy():
    assert Config(observation="state").policy == "MlpPolicy"
    assert Config(observation="image").policy == "CnnPolicy"
