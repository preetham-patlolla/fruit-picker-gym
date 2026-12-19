from gymnasium.envs.registration import register

register(
    id="FruitPicker-v0",
    entry_point="fruit_picker_gym.envs:FruitPickerEnv",
)
