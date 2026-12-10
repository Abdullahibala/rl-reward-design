"""Policy evaluation on the ORIGINAL env reward, shared by training and eval scripts.

The eval env is built WITHOUT any reward-variant wrapper, so every variant is
scored on the same thing: original return and the same success definition.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback

from rlrd.envs import OUTCOMES, OutcomeWrapper


def run_episodes(model: BaseAlgorithm, env_id: str, seeds: list[int], deterministic: bool = True) -> list[dict]:
    """Run one episode per seed. Each env.reset(seed=s) gives a reproducible start."""
    env = OutcomeWrapper(gym.make(env_id))
    episodes = []
    for s in seeds:
        obs, _ = env.reset(seed=s)
        done, length = False, 0
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            length += 1
        episodes.append(
            {"seed": s, "outcome": info["outcome"], "original_return": info["original_return"], "length": length}
        )
    env.close()
    return episodes


def summarize(episodes: list[dict]) -> dict:
    returns = np.array([e["original_return"] for e in episodes])
    counts = Counter(e["outcome"] for e in episodes)
    n = len(episodes)
    summary = {
        "n_episodes": n,
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std()),
        "success_rate": counts["landed"] / n,
        "mean_length": float(np.mean([e["length"] for e in episodes])),
    }
    summary.update({f"rate_{o}": counts[o] / n for o in OUTCOMES})
    return summary


class EvalCurveCallback(BaseCallback):
    """Every `eval_freq` timesteps, evaluate the deterministic policy on fixed held-out seeds.

    Same seeds each time -> points on the curve differ only because the policy changed.
    Writes eval_curve.csv (source of truth for plots) and logs eval/* to TensorBoard.
    Deterministic predict() samples nothing, so evaluating doesn't disturb the
    training RNG: a run is still reproducible from its seed.
    """

    def __init__(self, env_id: str, seeds: list[int], eval_freq: int, csv_path: Path):
        super().__init__()
        self.env_id, self.seeds, self.eval_freq, self.csv_path = env_id, seeds, eval_freq, csv_path
        self._next_eval = 0
        self._last_eval_step = -1

    def _evaluate(self) -> None:
        summary = summarize(run_episodes(self.model, self.env_id, self.seeds, deterministic=True))
        for key in ("mean_return", "success_rate", "mean_length", "rate_timeout", "rate_crashed"):
            self.logger.record(f"eval/{key}", summary[key])
        self.logger.dump(self.num_timesteps)
        row = {"timesteps": self.num_timesteps, **summary}
        new_file = not self.csv_path.exists()
        with self.csv_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        self._last_eval_step = self.num_timesteps

    def _on_training_start(self) -> None:
        self._evaluate()  # untrained policy = curve origin
        self._next_eval = self.eval_freq

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next_eval:
            self._evaluate()
            self._next_eval += self.eval_freq
        return True

    def _on_training_end(self) -> None:
        if self._last_eval_step != self.num_timesteps:
            self._evaluate()  # always end the curve at the final policy
