import gymnasium
import numpy as np
from gymnasium.utils.env_checker import check_env as gym_check_env
from stable_baselines3.common.env_checker import check_env as sb3_check_env

import fruit_picker_gym  # noqa: F401  registers FruitPicker-v0
from fruit_picker_gym.envs import FruitPickerEnv


def test_gymnasium_check_env(rgb_env):
    gym_check_env(rgb_env)


def test_sb3_check_env(state_env):
    sb3_check_env(state_env, warn=True)


def test_reset_and_step_signatures(state_env):
    obs, info = state_env.reset(seed=0)
    assert obs.shape == (11,) and obs.dtype == np.float32
    assert state_env.observation_space.contains(obs)
    assert isinstance(info, dict)

    obs, reward, terminated, truncated, info = state_env.step(state_env.action_space.sample())
    assert state_env.observation_space.contains(obs)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool) and truncated is False
    assert set(info) == {"fruit", "is_success"}


def test_observation_includes_target_tray_for_spawned_fruit(state_env):
    from fruit_picker_gym.envs.fruit_picker_env import FRUITS

    for seed in range(4):
        obs, info = state_env.reset(seed=seed)
        np.testing.assert_allclose(obs[8:], FRUITS[info["fruit"]][1], atol=1e-5)


def test_seeded_reset_is_deterministic(state_env):
    first, _ = state_env.reset(seed=7)
    second, _ = state_env.reset(seed=7)
    np.testing.assert_array_equal(first, second)


def test_registered_env_runs_headless():
    env = gymnasium.make("FruitPicker-v0", max_episode_steps=3)
    try:
        env.reset(seed=0)
        truncated = False
        for _ in range(3):
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated:
                break
        assert truncated or terminated
    finally:
        env.close()


def test_rgb_render_shape(rgb_env):
    rgb_env.reset(seed=0)
    frame = rgb_env.render()
    assert frame.shape == (60, 80, 3) and frame.dtype == np.uint8
    assert frame.max() > 0


def test_close_is_idempotent():
    env = FruitPickerEnv()
    env.close()
    env.close()
