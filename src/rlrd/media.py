"""Record GIFs of trained agents on held-out seeds.

    python -m rlrd.media

Which agents (chosen from results/per_seed.csv, see README):
  best_settle_s1_deterministic : highest held-out deterministic return of all 9 policies
  worst_sparse_s0_hover        : lowest held-out deterministic return (sparse: hovers until timeout)
  failure_settle_s1_twitch     : settle seed 1 with SAMPLED actions (86% timeouts in eval)

For each, we record the first held-out seed (200_000, 200_001, ...) whose episode
ends in the outcome we want to illustrate. A GIF shows ONE episode; how often each
outcome happens is in the results tables, not here.
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from rlrd.envs import OutcomeWrapper

EVAL_SEED_START = 200_000
FRAME_STRIDE = 3  # keep every 3rd frame: env runs at 50 FPS -> GIF at ~17 FPS is real-time
SIZE = (300, 200)

AGENTS = [
    # (name, run dir, deterministic?, wanted outcome)
    ("best_settle_s1_deterministic", "runs/settle/seed_1", True, "landed"),
    ("worst_sparse_s0_hover", "runs/sparse/seed_0", True, "timeout"),
    ("failure_settle_s1_twitch", "runs/settle/seed_1", False, "timeout"),
]


def record_episode(model: PPO, env_id: str, seed: int, deterministic: bool) -> tuple[list[Image.Image], dict]:
    env = OutcomeWrapper(gym.make(env_id, render_mode="rgb_array"))
    obs, _ = env.reset(seed=seed)
    frames, t, done = [], 0, False
    while not done:
        if t % FRAME_STRIDE == 0:
            img = Image.fromarray(env.render()).resize(SIZE)
            ImageDraw.Draw(img).text((6, 4), f"step {t}", fill=(255, 255, 255))
            frames.append(img)
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, _, terminated, truncated, info = env.step(action)
        done, t = terminated or truncated, t + 1
    env.close()
    return frames, {"seed": seed, "outcome": info["outcome"], "original_return": info["original_return"], "length": t}


def main(argv: list[str] | None = None) -> None:
    torch.set_num_threads(1)
    out = Path("figures")
    out.mkdir(exist_ok=True)
    for name, run_dir, deterministic, wanted in AGENTS:
        model = PPO.load(Path(run_dir) / "model", device="cpu")
        set_random_seed(0)  # sampled actions are reproducible
        for seed in range(EVAL_SEED_START, EVAL_SEED_START + 100):
            frames, ep = record_episode(model, "LunarLander-v3", seed, deterministic)
            if ep["outcome"] == wanted:
                break
        else:
            raise RuntimeError(f"{name}: no '{wanted}' episode in 100 held-out seeds")
        path = out / f"{name}.gif"
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 * FRAME_STRIDE / 50), loop=0)
        print(f"{path}: seed {ep['seed']}, outcome {ep['outcome']}, original return {ep['original_return']:.1f}, "
              f"{ep['length']} steps, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
