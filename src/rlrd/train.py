"""Train PPO on LunarLander-v3.

Usage:
    python -m rlrd.train --config configs/baseline.yaml --seeds 0 1 2
    python -m rlrd.train --config configs/baseline.yaml --seeds 0 --total-timesteps 2000  # smoke
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import time
from pathlib import Path

import gymnasium
import stable_baselines3
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from rlrd.config import TrainConfig, load_config
from rlrd.envs import make_env_fn
from rlrd.evaluation import EvalCurveCallback


def run_dir_for(cfg: TrainConfig) -> Path:
    return Path(cfg.output_dir) / cfg.run_name / f"seed_{cfg.seed}"


def train(cfg: TrainConfig, overwrite: bool = False) -> Path:
    run_dir = run_dir_for(cfg)
    if (run_dir / "model.zip").exists() and not overwrite:
        raise FileExistsError(f"{run_dir} already has a trained model; pass --overwrite to replace it")
    (run_dir / "monitor").mkdir(parents=True, exist_ok=True)

    # Save exactly what was run, so every result is traceable to a config + versions.
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "gymnasium": gymnasium.__version__,
    }

    # A 64x64 MLP gains nothing from multithreading; 1 thread is faster and
    # leaves cores free to run several seeds in parallel.
    torch.set_num_threads(1)

    env = DummyVecEnv(
        [
            make_env_fn(cfg.env_id, cfg.reward, cfg.reward_kwargs, str(run_dir / "monitor" / str(i)))
            for i in range(cfg.n_envs)
        ]
    )
    model = PPO(
        "MlpPolicy",
        env,
        seed=cfg.seed,  # seeds python/numpy/torch AND env i with seed+i
        device="cpu",
        tensorboard_log=str(run_dir / "tb"),
        verbose=1,
        **dataclasses.asdict(cfg.ppo),
    )

    eval_csv = run_dir / "eval_curve.csv"
    eval_csv.unlink(missing_ok=True)  # never append to a curve from an older run
    callback = EvalCurveCallback(cfg.env_id, cfg.eval.seeds, cfg.eval.freq, eval_csv)

    start = time.perf_counter()
    model.learn(total_timesteps=cfg.total_timesteps, tb_log_name="ppo", callback=callback)
    elapsed = time.perf_counter() - start

    model.save(run_dir / "model")
    env.close()
    meta = {
        "versions": versions,
        "wall_clock_s": round(elapsed, 1),
        "timesteps_trained": model.num_timesteps,
        "fps": round(model.num_timesteps / elapsed),
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[done] {run_dir}  {meta['timesteps_trained']} steps in {elapsed:.0f}s ({meta['fps']} fps)")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="overrides config seed")
    p.add_argument("--total-timesteps", type=int, default=None, help="override, e.g. for smoke runs")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.total_timesteps is not None:
        cfg = dataclasses.replace(cfg, total_timesteps=args.total_timesteps)
    if args.output_dir is not None:
        cfg = dataclasses.replace(cfg, output_dir=args.output_dir)
    for seed in args.seeds if args.seeds is not None else [cfg.seed]:
        train(dataclasses.replace(cfg, seed=seed), overwrite=args.overwrite)


if __name__ == "__main__":
    main()
