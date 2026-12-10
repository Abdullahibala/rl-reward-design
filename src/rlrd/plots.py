"""Figures for the README. Reads only files produced by train/evaluate; computes nothing new.

    python -m rlrd.plots            # writes figures/*.png

learning_curves.png : in-training deterministic eval (20 held-out episodes per point),
                      mean across 3 training seeds, band = +/- 1 std across seeds
outcomes.png        : final held-out eval (results/episodes.csv), outcome mix per training seed
reward_gap.png      : training episodes (sampled actions): shaped return the agent optimised
                      vs the original return, binned by timestep
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display needed (CI, servers)
import matplotlib.pyplot as plt
import numpy as np

VARIANTS = ("default", "settle", "sparse")
# Categorical colours, fixed per variant (validated for colour-vision deficiency).
VARIANT_COLOR = {"default": "#257de0", "sparse": "#f47230", "settle": "#00b894"}
OUTCOME_COLOR = {"landed": "#008a17", "landed_off_pad": "#f2a600", "crashed": "#ec4647", "timeout": "#6a4ce2"}
OUTCOME_LABEL = {"landed": "Landed on pad", "landed_off_pad": "Landed off pad", "crashed": "Crashed", "timeout": "Timeout"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)


def _end_labels(ax, ends: list[tuple[float, float, str, str]], min_gap_frac: float = 0.07) -> None:
    """Direct labels at line ends, nudged apart vertically so they never overlap.

    Call after the y-limits are final: the gap is a fraction of the visible y-range.
    """
    lo, hi = ax.get_ylim()
    min_gap = min_gap_frac * (hi - lo)
    ends = sorted(ends, key=lambda e: e[1])
    placed: list[float] = []
    for x, y, text, color in ends:
        y_lab = max(y, placed[-1] + min_gap) if placed else y
        placed.append(y_lab)
        ax.annotate(text, (x, y), xytext=(x * 1.015, y_lab), color=INK, fontsize=9, va="center",
                    annotation_clip=False)
        ax.plot([x], [y], "o", color=color, markersize=6, markeredgecolor="white", markeredgewidth=1.5, zorder=4)


# ---------------------------------------------------------------- learning curves
def load_curves(runs: Path, variant: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """eval_curve.csv for each seed -> (timesteps, {metric: array[n_seeds, n_points]})."""
    per_seed = []
    for f in sorted((runs / variant).glob("seed_*/eval_curve.csv")):
        per_seed.append(list(csv.DictReader(f.open())))
    t = np.array([float(r["timesteps"]) for r in per_seed[0]])
    for rows in per_seed:  # every seed must be evaluated at the same timesteps to average
        assert [float(r["timesteps"]) for r in rows] == list(t), f"misaligned eval timesteps in {variant}"
    metrics = {k: np.array([[float(r[k]) for r in rows] for rows in per_seed]) for k in ("success_rate", "mean_return")}
    return t, metrics


def plot_learning_curves(runs: Path, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    # Return axis is clipped: sparse's early excursion (~-6000) would flatten the other
    # curves. The clipped minimum is printed on the figure, never hidden.
    panels = [("success_rate", "Success rate (landed on pad)", (-0.03, 1.05)),
              ("mean_return", "Original-reward return", (-800, 350))]
    for ax, (key, title, ylim) in zip(axes, panels):
        _style(ax)
        ends = []
        for v in VARIANTS:
            t, m = load_curves(runs, v)
            mean, std = m[key].mean(0), m[key].std(0)
            ax.fill_between(t / 1e6, mean - std, mean + std, color=VARIANT_COLOR[v], alpha=0.12, linewidth=0)
            ax.plot(t / 1e6, mean, color=VARIANT_COLOR[v], linewidth=2, solid_capstyle="round")
            ends.append((t[-1] / 1e6, mean[-1], v, VARIANT_COLOR[v]))
            if mean.min() < ylim[0]:
                i = int(mean.argmin())
                ax.annotate(f"{v} off-scale: min {mean[i]:,.0f} at {t[i] / 1e6:.2f}M",
                            (t[i] / 1e6, ylim[0]), xytext=(4, 6), textcoords="offset points",
                            color=INK_2, fontsize=8)
        ax.set_ylim(*ylim)
        _end_labels(ax, ends)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_xlabel("Training timesteps (millions)", color=INK_2, fontsize=9)
    fig.suptitle(
        "Deterministic policy, 20 held-out episodes per point; line = mean of 3 training seeds, band = ±1 std",
        x=0.01, ha="left", color=INK_2, fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- outcome mix
def plot_outcomes(episodes_csv: Path, out: Path) -> None:
    counts: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in csv.DictReader(episodes_csv.open()):
        counts[(r["mode"], r["variant"], int(r["train_seed"]))][r["outcome"]] += 1

    rows = [(v, s) for v in VARIANTS for s in (0, 1, 2)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150, sharey=True)
    for ax, mode in zip(axes, ("deterministic", "stochastic")):
        _style(ax)
        ax.grid(axis="y", visible=False)
        for i, (v, s) in enumerate(rows):
            c = counts[(mode, v, s)]
            n = sum(c.values())
            left = 0.0
            for o in OUTCOME_COLOR:
                w = c[o] / n
                if w > 0:
                    # white edge = the 2px surface gap between stacked segments
                    ax.barh(i, w, left=left, height=0.62, color=OUTCOME_COLOR[o], edgecolor="white", linewidth=1.5)
                left += w
        ax.set_yticks(range(len(rows)), [f"{v}  seed {s}" for v, s in rows])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("Share of 100 held-out episodes", color=INK_2, fontsize=9)
        ax.set_title(f"{mode.capitalize()} policy", loc="left", color=INK, fontsize=11)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in OUTCOME_COLOR.values()]
    fig.legend(handles, OUTCOME_LABEL.values(), loc="upper right", ncol=4, frameon=False, fontsize=9,
               labelcolor=INK)
    fig.suptitle("How each episode ended, per training seed", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- shaped vs original
def binned_training_returns(run_dir: Path, n_envs: int, bin_size: int, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean shaped (Monitor r) and original return of training episodes, per timestep bin.

    Monitor files are per env; envs step in lockstep, so an episode ending after
    k steps of its own env ended at global timestep ~= k * n_envs.
    """
    shaped, orig = [[] for _ in range(n_bins)], [[] for _ in range(n_bins)]
    for f in (run_dir / "monitor").glob("*.monitor.csv"):
        env_steps = 0
        for r in csv.DictReader(f.open().readlines()[1:]):
            env_steps += int(r["l"])
            b = min(env_steps * n_envs // bin_size, n_bins - 1)
            shaped[b].append(float(r["r"]))
            orig[b].append(float(r["original_return"]))
    return np.array([np.mean(x) for x in shaped]), np.array([np.mean(x) for x in orig])


def plot_reward_gap(runs: Path, out: Path, n_envs: int = 16, bin_size: int = 50_000) -> None:
    n_bins = 1_015_808 // bin_size + 1
    t = (np.arange(n_bins) + 0.5) * bin_size / 1e6
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    _style(ax)
    lines = [
        ("settle", 0, "settle: shaped reward (what it optimised)", "-"),
        ("settle", 1, "settle: original reward", "--"),
        ("default", 1, "default: original reward", "-"),
    ]
    ends = []
    for v, idx, label, ls in lines:
        per_seed = np.array([binned_training_returns(d, n_envs, bin_size, n_bins)[idx] for d in sorted((runs / v).glob("seed_*"))])
        mean = per_seed.mean(0)
        ax.plot(t, mean, color=VARIANT_COLOR[v], linewidth=2, linestyle=ls)
        ends.append((t[-1], mean[-1], label, VARIANT_COLOR[v]))
    _end_labels(ax, ends)
    ax.set_title("Training episodes (sampled actions): return per 50k-step bin, mean of 3 seeds",
                 loc="left", color=INK, fontsize=10)
    ax.set_xlabel("Training timesteps (millions)", color=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--out-dir", default="figures")
    args = p.parse_args(argv)
    runs, out = Path(args.runs_dir), Path(args.out_dir)
    out.mkdir(exist_ok=True)
    plot_learning_curves(runs, out / "learning_curves.png")
    plot_outcomes(Path(args.results_dir) / "episodes.csv", out / "outcomes.png")
    plot_reward_gap(runs, out / "reward_gap.png")
    print(f"wrote figures to {out}/")


if __name__ == "__main__":
    main()
