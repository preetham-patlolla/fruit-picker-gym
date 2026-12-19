# fruit-picker-gym

A Gymnasium environment (`FruitPicker-v0`) where a Franka Emika Panda arm in PyBullet picks a fruit
out of a mixed tray and drops it into the tray for that fruit. Training uses PPO from Stable-Baselines3.

## Scene

![FruitPicker-v0 scene and grayscale observation](docs/env_preview.png)

`FruitPicker-v0` after `reset(seed=0)` (a pear spawns): an angled external camera on the left, and on the right the 84x84 observation, enlarged with nearest-neighbor scaling.

- A Panda arm with a fixed base, a source table with the mixed tray, and a destination table with two trays.
- Each episode spawns one fruit, a strawberry or a pear (chosen with the env seed), at a random spot in the mixed tray.
- Strawberries belong in the tray at (0.4, 0.45, 0.0). Pears belong in the tray at (-0.4, 0.45, 0.0).
- The simulation runs headless (`pybullet.DIRECT`) unless `render_mode="human"` opens the GUI.

## Observations

- State mode: float32, shape `(11,)`: gripper xyz (3), finger joint positions (2), fruit xyz (3),
  target tray xyz (3). Values are clipped to [-2, 2]. Trained with `MlpPolicy`.
- Image mode: uint8, shape `(84, 84, 1)`, values in [0, 255]. `GrayscaleResizeObservation` takes a top-down
  RGB frame of the mixed tray, converts it to grayscale and resizes it. Trained with `CnnPolicy`, which
  scales pixels to [0, 1] itself.

## Actions

float32, shape `(4,)`, each in [-1, 1]: gripper dx, dy, dz (scaled to at most 5 cm per step, then solved
with inverse kinematics at a fixed downward orientation) and finger opening (-1 closed, 1 fully open at 4 cm).

## Reward

Defined in `fruit_picker_gym/reward.py` as a pure function. The first two rows are checked in order and
replace every other term for that step. Otherwise the remaining rows add up.

| Event | Reward | Ends episode |
| --- | --- | --- |
| Gripper grasp target (link 11) below z = -0.01 m | -30 | terminated |
| Fruit position inside its target tray's bounding box | +20 | terminated |
| Every non-terminal step | -0.1 | no |
| Closest-surface distance d from the left finger link (`panda_leftfinger`) to the fruit is under 0.2 m | 5 * (1 - d / 0.2), so +5 at contact | no |
| Both finger links in contact with the fruit | +10 | no |
| Both fingers in contact and the fruit at least 0.10 m above its resting height | +12 (instead of +10) | no |

Episodes are truncated after `max_episode_steps`.

## Quickstart

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -v
python main.py train -c config.json
python main.py eval -c config.json
```

PyPI has no Windows wheels for pybullet, so `pip` tries to compile it, which needs the MSVC C++ build
tools. Without them, install pybullet from conda-forge (`conda install -c conda-forge pybullet`), create
the venv with `python -m venv --system-site-packages .venv`, and then run the `pip install` above.

Useful CLI options:

- `python main.py --log-level DEBUG --log-file run.log train -c config.json` logs every step to a file.
- `python main.py eval -c config.json --episodes 10 --gui` watches the policy in the PyBullet GUI.

## Configuration

`config.json` maps to the `Config` model in `config.py`. Unknown keys are rejected.

- `observation`: `"state"` or `"image"`. Selects the policy.
- `total_timesteps`, `max_episode_steps`, `n_steps`, `batch_size`, `seed`, `device` (`auto`, `cpu`, `cuda`).
- `checkpoint_path`: prefix for `<path>.zip` and `<path>_vecnormalize.pkl`.
- `normalize_obs` (state mode only) and `normalize_reward`: SB3 `VecNormalize`. Its statistics are saved
  with the model and frozen during evaluation.

## Layout

- `fruit_picker_gym/envs/fruit_picker_env.py`: the environment.
- `fruit_picker_gym/reward.py`: reward logic.
- `fruit_picker_gym/wrappers.py`: image observation wrapper.
- `fruit_picker_gym/assets/`: strawberry and pear meshes and URDFs.
- `config.py`, `trainer.py`, `main.py`: training configuration, PPO training and evaluation, CLI.
- `tests/`: headless tests (env API checks, wrappers, reward, PPO smoke test). They run in under a minute (29 headless tests, including Gymnasium and SB3 `check_env`).

## Known limitations

- Each `step` runs a single 1/240 s physics tick, so the arm moves very little per action and learning is slow.
- No trained checkpoint is committed. Run `train` before `eval`.
- The image-mode camera only sees the mixed tray, not the destination trays.
- Every `reset` reloads all URDFs, which makes resets slower than they need to be.
- The reward weights are hand-picked and untuned.
