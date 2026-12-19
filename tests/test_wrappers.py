import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env as sb3_check_env

from fruit_picker_gym.envs import FruitPickerEnv
from fruit_picker_gym.wrappers import GrayscaleResizeObservation, to_grayscale_resized


@pytest.fixture
def image_env():
    env = GrayscaleResizeObservation(FruitPickerEnv(image_size=(60, 80)))
    yield env
    env.close()


def test_image_observation_shape_dtype_and_pixels(image_env):
    obs, _ = image_env.reset(seed=0)
    assert obs.shape == (84, 84, 1)
    assert obs.dtype == np.uint8
    assert image_env.observation_space.contains(obs)
    # Regression: the old wrapper cast [0, 1] floats to uint8 and produced an almost blank image.
    assert obs.max() > 1
    assert obs.std() > 1.0


def test_image_env_passes_sb3_check_env(image_env):
    sb3_check_env(image_env, warn=True)


@pytest.mark.parametrize("height, width", [(37, 51), (720, 960), (84, 84)])
def test_resize_accepts_any_resolution(height, width):
    frame = np.random.default_rng(0).integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    out = to_grayscale_resized(frame, (84, 84))
    assert out.shape == (84, 84, 1)
    assert out.dtype == np.uint8
    assert out.max() > 1


def test_resize_rejects_non_rgb_input():
    with pytest.raises(ValueError):
        to_grayscale_resized(np.zeros((10, 10), dtype=np.uint8), (84, 84))


def test_state_observation_unchanged_without_wrapper(state_env):
    obs, _ = state_env.reset(seed=0)
    assert obs.shape == (11,)
    assert obs.dtype == np.float32
