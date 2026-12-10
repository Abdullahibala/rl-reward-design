"""Unit tests for reward wrappers (scripted fake env) + outcome labels (real env)."""

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.envs.box2d.lunar_lander import heuristic

from rlrd.envs import OutcomeWrapper, make_env_fn
from rlrd.rewards import SettleBonus, SparseReward, apply_reward


class ScriptedEnv(gym.Env):
    """Returns a fixed (obs, reward, terminated, truncated, info) on every step."""

    observation_space = gym.spaces.Box(-np.inf, np.inf, (8,), np.float32)
    action_space = gym.spaces.Discrete(4)

    def __init__(self, obs=None, reward=5.0, terminated=False, truncated=False, info=None):
        self._out = (np.zeros(8, np.float32) if obs is None else np.asarray(obs, np.float32),
                     reward, terminated, truncated, info or {})

    def reset(self, *, seed=None, options=None):
        return self._out[0], {}

    def step(self, action):
        obs, r, te, tr, info = self._out
        return obs, r, te, tr, dict(info)


def obs_with(legs=(0.0, 0.0), vel=(0.0, 0.0)):
    o = np.zeros(8, np.float32)
    o[2:4] = vel
    o[6:8] = legs
    return o


# ---------------- sparse ----------------
def test_sparse_is_zero_mid_episode():
    env = SparseReward(ScriptedEnv(reward=5.0))
    env.reset()
    assert env.step(0)[1] == 0.0


@pytest.mark.parametrize("outcome,expected", [("landed", 1.0), ("crashed", -1.0), ("timeout", 0.0), ("landed_off_pad", 0.0)])
def test_sparse_terminal_rewards(outcome, expected):
    env = SparseReward(ScriptedEnv(reward=100.0, terminated=True, info={"outcome": outcome}))
    env.reset()
    assert env.step(0)[1] == expected


# ---------------- settle ----------------
def test_settle_unchanged_when_airborne():
    env = SettleBonus(ScriptedEnv(obs=obs_with(legs=(1, 0)), reward=2.0))
    env.reset()
    assert env.step(2)[1] == pytest.approx(2.0)


def test_settle_bonus_when_down_and_still():
    env = SettleBonus(ScriptedEnv(obs=obs_with(legs=(1, 1)), reward=2.0), bonus=0.3, engine_penalty=0.3)
    env.reset()
    assert env.step(0)[1] == pytest.approx(2.3)


def test_settle_engine_penalty_on_ground():
    env = SettleBonus(ScriptedEnv(obs=obs_with(legs=(1, 1)), reward=2.0), bonus=0.3, engine_penalty=0.5)
    env.reset()
    assert env.step(1)[1] == pytest.approx(2.0 + 0.3 - 0.5)


def test_settle_no_bonus_when_moving():
    env = SettleBonus(ScriptedEnv(obs=obs_with(legs=(1, 1), vel=(0.1, 0.0)), reward=2.0), speed_threshold=0.05)
    env.reset()
    assert env.step(0)[1] == pytest.approx(2.0)


def test_unknown_variant_rejected():
    with pytest.raises(ValueError):
        apply_reward(ScriptedEnv(), "nope")


# ---------------- outcome labels on the real env ----------------
def _play(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        obs, _, te, tr, info = env.step(policy(env, obs))
        done = te or tr
    return info


def test_heuristic_pilot_lands():
    env = OutcomeWrapper(gym.make("LunarLander-v3"))
    info = _play(env, lambda e, o: heuristic(e.unwrapped, o), seed=0)
    assert info["outcome"] == "landed" and info["is_success"] is True


def test_doing_nothing_crashes():
    env = OutcomeWrapper(gym.make("LunarLander-v3"))
    info = _play(env, lambda e, o: 0, seed=0)
    assert info["outcome"] == "crashed" and info["is_success"] is False


@pytest.mark.parametrize("variant", ["default", "sparse", "settle"])
def test_original_return_is_independent_of_variant(variant):
    """The metric we compare on must not change with the training reward."""
    env = make_env_fn("LunarLander-v3", variant)()
    info = _play(env, lambda e, o: heuristic(e.unwrapped, o), seed=3)
    ref = _play(OutcomeWrapper(gym.make("LunarLander-v3")), lambda e, o: heuristic(e.unwrapped, o), seed=3)
    assert info["original_return"] == pytest.approx(ref["original_return"])
