"""Environment construction and episode-outcome labelling.

Wrapper order (inner -> outer) matters:
    gym.make  ->  OutcomeWrapper  ->  [reward variant, milestone 2]  ->  Monitor

OutcomeWrapper sits innermost so it always sees the ORIGINAL env reward,
whatever reward the agent is trained on. Monitor sits outermost so it logs the
reward the agent actually optimised, plus the keys OutcomeWrapper adds.
"""

from __future__ import annotations

from typing import Callable

import gymnasium as gym
from stable_baselines3.common.monitor import Monitor

from rlrd.rewards import apply_reward

OUTCOMES = ("landed", "landed_off_pad", "crashed", "timeout")

# Keys written into `info` at episode end; Monitor copies them into its CSV.
# "is_success" is also read by SB3, which logs `rollout/success_rate`.
EPISODE_INFO_KEYS = ("is_success", "outcome", "original_return")


def classify_outcome(env: gym.Env, obs, terminated: bool, truncated: bool) -> str | None:
    """Label how an episode ended. Returns None if it hasn't ended.

    Mirrors LunarLander's own termination logic (lunar_lander.py, step()):
      - crash: lander BODY touched the ground (`game_over`) or |x| >= 1 (off-screen)
      - rest:  Box2D put the lander to sleep (`not lander.awake`) -> env pays +100
    Note the env pays +100 for coming to rest even OFF the pad, so we split that
    case out. "landed" (our success) = came to rest, no body contact, on the pad.
    """
    if terminated:
        u = env.unwrapped
        if u.game_over or abs(obs[0]) >= 1.0:
            return "crashed"
        on_pad = u.helipad_x1 <= u.lander.position.x <= u.helipad_x2
        return "landed" if on_pad else "landed_off_pad"
    if truncated:
        return "timeout"  # hit the 1000-step TimeLimit, e.g. hovering
    return None


class OutcomeWrapper(gym.Wrapper):
    """Adds outcome, success flag and original-reward return to `info` at episode end."""

    def reset(self, **kwargs):
        self._original_return = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._original_return += float(reward)
        outcome = classify_outcome(self.env, obs, terminated, truncated)
        if outcome is not None:
            info["outcome"] = outcome
            info["is_success"] = outcome == "landed"
            info["original_return"] = self._original_return
        return obs, reward, terminated, truncated, info


def make_env_fn(
    env_id: str, reward: str = "default", reward_kwargs: dict | None = None, monitor_path: str | None = None
) -> Callable[[], gym.Env]:
    """Return a thunk that builds one wrapped env (VecEnvs need thunks).

    Seeding is NOT done here: SB3's PPO(seed=s) seeds env i of the VecEnv with s+i.
    """
    def _init() -> gym.Env:
        env = gym.make(env_id)
        env = OutcomeWrapper(env)
        env = apply_reward(env, reward, reward_kwargs)
        env = Monitor(env, filename=monitor_path, info_keywords=EPISODE_INFO_KEYS)
        return env

    return _init
