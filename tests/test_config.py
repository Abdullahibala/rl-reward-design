"""Tests for config loading: inheritance and typo safety."""

import pytest

from rlrd.config import load_config


def test_variant_inherits_baseline(tmp_path):
    (tmp_path / "base.yaml").write_text("run_name: base\ntotal_timesteps: 100\nppo:\n  gamma: 0.9\n  n_steps: 64\n")
    (tmp_path / "child.yaml").write_text("base: base.yaml\nrun_name: child\nppo:\n  n_steps: 32\n")
    cfg = load_config(tmp_path / "child.yaml")
    assert cfg.run_name == "child"
    assert cfg.total_timesteps == 100  # inherited
    assert cfg.ppo.gamma == 0.9  # nested key inherited...
    assert cfg.ppo.n_steps == 32  # ...while a sibling nested key is overridden


def test_unknown_key_is_an_error(tmp_path):
    (tmp_path / "bad.yaml").write_text("run_name: x\ntotal_timestep: 5\n")  # typo
    with pytest.raises(TypeError):
        load_config(tmp_path / "bad.yaml")


@pytest.mark.parametrize("name,reward", [("baseline", "default"), ("sparse", "sparse"), ("settle", "settle")])
def test_shipped_configs_share_ppo_settings(name, reward):
    cfg = load_config(f"configs/{name}.yaml")
    base = load_config("configs/baseline.yaml")
    assert cfg.reward == reward
    assert cfg.ppo == base.ppo and cfg.total_timesteps == base.total_timesteps and cfg.eval == base.eval
