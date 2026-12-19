import math

import pytest

from fruit_picker_gym import reward as r
from fruit_picker_gym.reward import RewardInputs, compute_reward


def make_inputs(**overrides) -> RewardInputs:
    values = dict(
        gripper_z=0.3,
        finger_to_fruit_distance=1.0,
        grasped=False,
        fruit_height_gain=0.0,
        fruit_in_target_tray=False,
    )
    values.update(overrides)
    return RewardInputs(**values)


def test_idle_step_gets_only_the_small_step_penalty():
    assert compute_reward(make_inputs()) == (r.STEP_PENALTY, False)


def test_approach_is_not_cancelled_by_an_idle_penalty():
    reward, terminated = compute_reward(make_inputs(finger_to_fruit_distance=0.05))
    assert reward > 0
    assert not terminated


def test_approach_reward_decreases_with_distance_and_is_bounded():
    distances = [0.0, 0.05, 0.1, 0.15, 0.19, 0.2, 0.5]
    values = [r.approach_reward(d) for d in distances]
    assert values == sorted(values, reverse=True)
    assert values[0] == r.MAX_APPROACH_REWARD
    assert values[-1] == 0.0
    assert all(math.isfinite(v) and 0.0 <= v <= r.MAX_APPROACH_REWARD for v in values)


def test_approach_reward_handles_penetration():
    assert r.approach_reward(-0.01) == r.MAX_APPROACH_REWARD


def test_success_terminates_with_success_reward():
    assert compute_reward(make_inputs(fruit_in_target_tray=True)) == (r.SUCCESS_REWARD, True)


def test_gripper_below_table_terminates_with_penalty():
    assert compute_reward(make_inputs(gripper_z=-0.05)) == (r.FLOOR_PENALTY, True)


def test_grasp_reward():
    reward, terminated = compute_reward(make_inputs(grasped=True))
    assert reward == pytest.approx(r.STEP_PENALTY + r.GRASP_REWARD)
    assert not terminated


def test_lift_threshold_is_reachable_above_spawn_height():
    # A Panda gripper easily reaches 0.3 m above the table, so the threshold must sit well below that.
    assert 0.0 < r.LIFT_HEIGHT_M <= 0.3
    assert not r.is_lifted(r.LIFT_HEIGHT_M - 0.01)
    assert r.is_lifted(r.LIFT_HEIGHT_M)


def test_lifted_fruit_earns_more_than_grasp_alone():
    grasp_only, _ = compute_reward(make_inputs(grasped=True, fruit_height_gain=0.0))
    lifted, _ = compute_reward(make_inputs(grasped=True, fruit_height_gain=r.LIFT_HEIGHT_M + 0.05))
    assert lifted == pytest.approx(r.STEP_PENALTY + r.LIFT_REWARD)
    assert lifted > grasp_only


def test_lift_without_grasp_is_not_rewarded():
    reward, _ = compute_reward(make_inputs(grasped=False, fruit_height_gain=0.5))
    assert reward == r.STEP_PENALTY
