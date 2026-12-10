"""Final evaluation: every trained policy on held-out seeds, scored on the ORIGINAL reward.

For each runs/<variant>/seed_<k>/model.zip:
  - 100 episodes on env seeds 200_000..200_099 (never used in training or in-training eval)
  - two action modes:
      deterministic : always the most likely action (the deployed policy)
      stochastic    : actions sampled from the policy, as during training
  - every episode uses the original env reward + the shared success definition

Outputs (results/):
  episodes.csv   one row per episode (the raw data; everything else is derived from it)
  per_seed.csv   one row per (variant, mode, train_seed)
  summary.csv    one row per (variant, mode): mean +/- std ACROSS the 3 training seeds
  summary.md     the same as a markdown table

Usage:
    python -m rlrd.evaluate                       # all variants found in runs/
    python -m rlrd.evaluate --variants default --n-episodes 10   # quick check
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from rlrd.config import load_config
from rlrd.envs import OUTCOMES
from rlrd.evaluation import run_episodes, summarize

EVAL_SEED_START = 200_000
ACTION_SAMPLING_SEED = 0  # seeds torch before stochastic eval -> sampled actions are reproducible
MODES = ("deterministic", "stochastic")
METRICS = ("success_rate", "mean_return", "mean_length") + tuple(f"rate_{o}" for o in OUTCOMES)


def evaluate_run(run_dir: Path, n_episodes: int) -> list[dict]:
    """All episodes, both modes, for one trained policy."""
    torch.set_num_threads(1)
    cfg = load_config(run_dir / "config.yaml")
    model = PPO.load(run_dir / "model", device="cpu")
    seeds = list(range(EVAL_SEED_START, EVAL_SEED_START + n_episodes))
    rows = []
    for mode in MODES:
        set_random_seed(ACTION_SAMPLING_SEED)
        for ep in run_episodes(model, cfg.env_id, seeds, deterministic=(mode == "deterministic")):
            rows.append({"variant": cfg.run_name, "train_seed": cfg.seed, "mode": mode, **ep})
    return rows


def aggregate(episodes: list[dict]) -> tuple[list[dict], list[dict]]:
    """Per-seed summaries, then mean/std of those across training seeds.

    The std is across training seeds (n=3): it measures how much the RESULT of
    training varies, not episode-to-episode noise within one policy.
    """
    groups: dict[tuple, list[dict]] = {}
    for e in episodes:
        groups.setdefault((e["variant"], e["mode"], e["train_seed"]), []).append(e)
    per_seed = [{"variant": v, "mode": m, "train_seed": s, **summarize(eps)} for (v, m, s), eps in sorted(groups.items())]

    summary = []
    for v, m in sorted({(r["variant"], r["mode"]) for r in per_seed}):
        rows = [r for r in per_seed if r["variant"] == v and r["mode"] == m]
        out = {"variant": v, "mode": m, "n_train_seeds": len(rows), "episodes_per_seed": rows[0]["n_episodes"]}
        for k in METRICS:
            vals = np.array([r[k] for r in rows])
            out[f"{k}_mean"], out[f"{k}_std"] = float(vals.mean()), float(vals.std())
        summary.append(out)
    return per_seed, summary


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def to_markdown(summary: list[dict]) -> str:
    def pm(r, k, fmt):
        return f"{r[f'{k}_mean']:{fmt}} ± {r[f'{k}_std']:{fmt}}"

    lines = []
    for mode in MODES:
        rows = [r for r in summary if r["mode"] == mode]
        if not rows:
            continue
        lines += [
            f"### {mode.capitalize()} policy ({rows[0]['episodes_per_seed']} held-out episodes x {rows[0]['n_train_seeds']} training seeds)",
            "",
            "| Variant | Success rate | Original return | Episode length | Off-pad | Crash | Timeout |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            lines.append(
                f"| {r['variant']} | {pm(r, 'success_rate', '.2f')} | {pm(r, 'mean_return', '.1f')} | "
                f"{pm(r, 'mean_length', '.0f')} | {r['rate_landed_off_pad_mean']:.2f} | "
                f"{r['rate_crashed_mean']:.2f} | {r['rate_timeout_mean']:.2f} |"
            )
        lines.append("")
    lines.append("Mean ± std across training seeds (population std, ddof=0, of the per-seed values). Outcome rates are means across training seeds.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--variants", nargs="+", default=None, help="default: every variant in runs-dir")
    p.add_argument("--n-episodes", type=int, default=100)
    p.add_argument("--out-dir", default="results")
    p.add_argument("--workers", type=int, default=1, help="policies evaluated in parallel processes")
    args = p.parse_args(argv)

    runs_dir = Path(args.runs_dir)
    variants = args.variants or sorted(d.name for d in runs_dir.iterdir() if d.is_dir())
    run_dirs = sorted(d for v in variants for d in (runs_dir / v).glob("seed_*") if (d / "model.zip").exists())
    if not run_dirs:
        raise SystemExit(f"no trained models found under {runs_dir} for {variants}")
    print(f"evaluating {len(run_dirs)} policies x {len(MODES)} modes x {args.n_episodes} episodes")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        episodes = [row for rows in pool.map(evaluate_run, run_dirs, [args.n_episodes] * len(run_dirs)) for row in rows]

    per_seed, summary = aggregate(episodes)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "episodes.csv", episodes)
    write_csv(out / "per_seed.csv", per_seed)
    write_csv(out / "summary.csv", summary)
    (out / "summary.md").write_text(to_markdown(summary), encoding="utf-8")
    print(to_markdown(summary))


if __name__ == "__main__":
    main()
