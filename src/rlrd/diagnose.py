"""Failure-mode diagnostic: does the policy keep firing engines once it is down on the pad?

    python -m rlrd.diagnose

For default and settle policies, with SAMPLED actions, on held-out seeds:
  - p_fire_on_pad : mean policy probability of any non-noop action, over steps where
                    both legs touch and speed < 0.05 (i.e. down and still: it could just stop)
  - timeout_rate  : share of episodes that hit the time limit
  - timeout_on_pad: share of those timeouts that end with both legs down within the pad x-range

Writes results/pad_firing.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from rlrd.envs import OutcomeWrapper

EVAL_SEED_START, N_EPISODES = 200_000, 20
PAD_HALF_WIDTH_OBS = 0.2  # pad spans x in [8, 12] of a 20-wide world -> |obs x| <= 0.2


def action_probs(model: PPO, obs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        dist = model.policy.get_distribution(model.policy.obs_to_tensor(obs)[0])
    return dist.distribution.probs[0].numpy()


def diagnose(run_dir: Path) -> dict:
    model = PPO.load(run_dir / "model", device="cpu")
    env = OutcomeWrapper(gym.make("LunarLander-v3"))
    set_random_seed(0)
    p_fire, timeouts, timeouts_on_pad = [], 0, 0
    for seed in range(EVAL_SEED_START, EVAL_SEED_START + N_EPISODES):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            if obs[6] > 0.5 and obs[7] > 0.5 and np.hypot(obs[2], obs[3]) < 0.05:
                p_fire.append(1.0 - action_probs(model, obs)[0])
            action, _ = model.predict(obs, deterministic=False)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        if info["outcome"] == "timeout":
            timeouts += 1
            timeouts_on_pad += bool(obs[6] > 0.5 and obs[7] > 0.5 and abs(obs[0]) <= PAD_HALF_WIDTH_OBS)
    return {
        "variant": run_dir.parent.name,
        "train_seed": int(run_dir.name.split("_")[1]),
        "episodes": N_EPISODES,
        "p_fire_on_pad": round(float(np.mean(p_fire)), 3) if p_fire else float("nan"),
        "timeout_rate": timeouts / N_EPISODES,
        "timeout_on_pad": round(timeouts_on_pad / timeouts, 2) if timeouts else float("nan"),
    }


def main(argv: list[str] | None = None) -> None:
    torch.set_num_threads(1)
    rows = [diagnose(d) for v in ("default", "settle") for d in sorted(Path("runs", v).glob("seed_*"))]
    out = Path("results/pad_firing.csv")
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
