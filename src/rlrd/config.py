"""Typed run configuration, loaded from YAML.

Dataclasses give us typo-safety: an unknown key in the YAML raises a
TypeError instead of being silently ignored.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float = 3e-4
    n_steps: int = 1024  # steps collected per env before each update
    batch_size: int = 64  # minibatch size for the gradient steps
    n_epochs: int = 4  # passes over each rollout buffer
    gamma: float = 0.999  # discount factor
    gae_lambda: float = 0.98  # bias/variance trade-off for advantage estimates
    clip_range: float = 0.2  # PPO clipping epsilon
    ent_coef: float = 0.01  # entropy bonus -> encourages exploration


@dataclass(frozen=True)
class EvalConfig:
    """In-training deterministic evaluation (for learning curves).

    Seed ranges are disjoint by design:
      training envs:        seed + i            (0..~20)
      in-training eval:     100_000 + k         (this config)
      final eval script:    200_000 + k         (milestone 3, never seen during training)
    """

    freq: int = 25_000  # timesteps between evaluations
    n_episodes: int = 20
    seed_start: int = 100_000

    @property
    def seeds(self) -> list[int]:
        return list(range(self.seed_start, self.seed_start + self.n_episodes))


@dataclass(frozen=True)
class TrainConfig:
    run_name: str
    env_id: str = "LunarLander-v3"
    reward: str = "default"  # reward variant: default | sparse | settle (see rewards.py)
    reward_kwargs: dict = field(default_factory=dict)  # passed to the reward wrapper
    total_timesteps: int = 1_000_000
    n_envs: int = 16
    seed: int = 0
    output_dir: str = "runs"
    ppo: PPOConfig = field(default_factory=PPOConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def _merge(base: dict, override: dict) -> dict:
    """Recursive dict update: nested sections (ppo, eval) are merged key by key."""
    out = dict(base)
    for k, v in override.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _load_raw(path: Path) -> dict:
    """Load YAML; a `base:` key (relative path) inherits from another config.

    Variant configs only state what differs from the baseline, so the PPO
    hyperparameters live in one place and can't drift between variants.
    """
    raw = yaml.safe_load(path.read_text())
    base = raw.pop("base", None)
    return _merge(_load_raw(path.parent / base), raw) if base else raw


def load_config(path: str | Path) -> TrainConfig:
    raw = _load_raw(Path(path))
    ppo = PPOConfig(**raw.pop("ppo", {}))
    eval_cfg = EvalConfig(**raw.pop("eval", {}))
    return TrainConfig(ppo=ppo, eval=eval_cfg, **raw)
