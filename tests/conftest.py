import pytest

from fruit_picker_gym.envs import FruitPickerEnv


@pytest.fixture
def state_env():
    env = FruitPickerEnv()
    yield env
    env.close()


@pytest.fixture
def rgb_env():
    env = FruitPickerEnv(render_mode="rgb_array", image_size=(60, 80))
    yield env
    env.close()
