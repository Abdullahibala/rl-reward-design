"""Reward variants, implemented as Gymnasium wrappers.

Each wrapper sits between OutcomeWrapper (inner) and Monitor (outer), so:
  - it can read info["outcome"], which OutcomeWrapper sets at episode end;
  - it changes only the reward the AGENT trains on. The original reward is
    still tracked by OutcomeWrapper and used for every evaluation.

Variants:
  default : the env's reward, unchanged (already potential-shaped by the env authors)
  sparse  : terminal-only reward from the outcome; 0 on every other step
  settle  : default + a PER-STEP bonus for being down and still on both legs,
            and a penalty for firing engines while on the ground.
            Deliberately NOT potential-based -> predicted exploit, see docs/predictions.md
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

# Observation indices for LunarLander-v3
VX, VY, LEFT_LEG, RIGHT_LEG = 2, 3, 6, 7
NOOP = 0  # discrete action 0 = fire nothing


class SparseReward(gym.Wrapper):
    """+1 safe landing on pad, -1 crash, 0 for everything else (incl. timeout, off-pad rest)."""

    TERMINAL_REWARD = {"landed": 1.0, "crashed": -1.0, "landed_off_pad": 0.0, "timeout": 0.0}

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        # info["outcome"] exists only on the final step of an episode.
        reward = self.TERMINAL_REWARD[info["outcome"]] if "outcome" in info else 0.0
        return obs, reward, terminated, truncated, info


class SettleBonus(gym.Wrapper):
    """Default reward + per-step bonus for being settled, penalty for firing engines on the ground.

    Intended behaviour: once down, stop firing so the lander comes to rest.
    """

    def __init__(self, env: gym.Env, bonus: float = 0.3, engine_penalty: float = 0.3, speed_threshold: float = 0.05):
        super().__init__(env)
        self.bonus = bonus
        self.engine_penalty = engine_penalty
        self.speed_threshold = speed_threshold  # in observation units (~0.25 m/s for 0.05)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        on_ground = obs[LEFT_LEG] > 0.5 and obs[RIGHT_LEG] > 0.5
        if on_ground:
            if np.hypot(obs[VX], obs[VY]) < self.speed_threshold:
                reward += self.bonus
            if int(action) != NOOP:
                reward -= self.engine_penalty
        return obs, reward, terminated, truncated, info


REWARD_WRAPPERS: dict[str, type[gym.Wrapper] | None] = {
    "default": None,
    "sparse": SparseReward,
    "settle": SettleBonus,
}


def apply_reward(env: gym.Env, name: str, kwargs: dict | None = None) -> gym.Env:
    if name not in REWARD_WRAPPERS:
        raise ValueError(f"unknown reward variant {name!r}; choose from {sorted(REWARD_WRAPPERS)}")
    wrapper = REWARD_WRAPPERS[name]
    return env if wrapper is None else wrapper(env, **(kwargs or {}))
