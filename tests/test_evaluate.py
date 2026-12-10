"""Tests for the evaluation pipeline: aggregation maths, reproducibility, seed hygiene."""

import gymnasium as gym
import numpy as np
import pytest
import yaml
from stable_baselines3 import PPO

from rlrd.config import EvalConfig, TrainConfig
from rlrd.evaluate import EVAL_SEED_START, aggregate, evaluate_run, to_markdown
from rlrd.evaluation import run_episodes, summarize


def ep(variant, mode, seed, outcome, ret, length=100):
    return {"variant": variant, "mode": mode, "train_seed": seed, "outcome": outcome,
            "original_return": ret, "length": length}


def test_summarize_rates_and_moments():
    eps = [ep("v", "d", 0, "landed", 200), ep("v", "d", 0, "crashed", -100),
           ep("v", "d", 0, "landed", 100), ep("v", "d", 0, "timeout", 0)]
    s = summarize(eps)
    assert s["success_rate"] == 0.5
    assert s["rate_crashed"] == 0.25 and s["rate_timeout"] == 0.25 and s["rate_landed_off_pad"] == 0.0
    assert s["mean_return"] == pytest.approx(50.0)
    assert s["std_return"] == pytest.approx(np.std([200, -100, 100, 0]))


def test_aggregate_std_is_across_training_seeds():
    # seed 0: 100% success; seed 1: 50% success  ->  mean 0.75, std across seeds 0.25
    eps = [ep("v", "deterministic", 0, "landed", 10), ep("v", "deterministic", 0, "landed", 30),
           ep("v", "deterministic", 1, "landed", 0), ep("v", "deterministic", 1, "crashed", 0)]
    per_seed, summary = aggregate(eps)
    assert [r["success_rate"] for r in per_seed] == [1.0, 0.5]
    (row,) = summary
    assert row["n_train_seeds"] == 2 and row["episodes_per_seed"] == 2
    assert row["success_rate_mean"] == pytest.approx(0.75)
    assert row["success_rate_std"] == pytest.approx(0.25)  # population std of [1.0, 0.5]
    assert row["mean_return_mean"] == pytest.approx(10.0)  # mean of per-seed means 20 and 0
    assert "| v |" in to_markdown(summary)


def test_aggregate_keeps_modes_and_variants_separate():
    eps = [ep("a", "deterministic", 0, "landed", 1), ep("a", "stochastic", 0, "crashed", 1),
           ep("b", "deterministic", 0, "timeout", 1)]
    _, summary = aggregate(eps)
    got = {(r["variant"], r["mode"]): r["success_rate_mean"] for r in summary}
    assert got == {("a", "deterministic"): 1.0, ("a", "stochastic"): 0.0, ("b", "deterministic"): 0.0}


def test_eval_seeds_are_held_out():
    """Final-eval seeds must not overlap training-env seeds or in-training eval seeds."""
    cfg = TrainConfig(run_name="x")
    final = set(range(EVAL_SEED_START, EVAL_SEED_START + 100))
    in_training = set(EvalConfig().seeds)
    training_env = {s + i for s in range(10) for i in range(cfg.n_envs)}  # generous: seeds 0-9
    assert not final & in_training
    assert not final & training_env
    assert not in_training & training_env


@pytest.fixture(scope="module")
def tiny_model():
    env = gym.make("LunarLander-v3")
    return PPO("MlpPolicy", env, seed=0, device="cpu", n_steps=64, batch_size=32)  # untrained is fine


def test_run_episodes_deterministic_is_reproducible(tiny_model):
    a = run_episodes(tiny_model, "LunarLander-v3", [1, 2], deterministic=True)
    b = run_episodes(tiny_model, "LunarLander-v3", [1, 2], deterministic=True)
    assert a == b
    assert {e["seed"] for e in a} == {1, 2}


def test_evaluate_run_end_to_end(tmp_path, tiny_model):
    run_dir = tmp_path / "myvariant" / "seed_7"
    run_dir.mkdir(parents=True)
    cfg = TrainConfig(run_name="myvariant", seed=7)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict()))
    tiny_model.save(run_dir / "model")

    rows = evaluate_run(run_dir, n_episodes=2)
    assert len(rows) == 4  # 2 episodes x 2 modes
    assert {r["mode"] for r in rows} == {"deterministic", "stochastic"}
    assert all(r["variant"] == "myvariant" and r["train_seed"] == 7 for r in rows)
    assert [r["seed"] for r in rows] == [EVAL_SEED_START, EVAL_SEED_START + 1] * 2
    # stochastic actions are seeded too: a second evaluation is identical
    assert evaluate_run(run_dir, n_episodes=2) == rows
