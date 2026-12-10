# Analysis: reward design for PPO on LunarLander-v3

Every number here comes from files in `results/` and `runs/`, produced by the commands
in the README. Setup: PPO (SB3), 1,015,808 timesteps per run, 3 reward variants x 3
training seeds. Final evaluation: 100 episodes per policy on held-out env seeds
200000-200099, always scored with the **original** env reward and one success
definition (came to rest on the pad without the body touching the ground).

## Results

Mean ± std across 3 training seeds (`results/summary.md`).

**Deterministic policy** (most likely action; the policy you would deploy)

| Variant | Success rate | Original return | Episode length | Crash | Timeout |
|---|---|---|---|---|---|
| default | 1.00 ± 0.00 | 255.6 ± 4.7 | 349 ± 23 | 0.00 | 0.00 |
| settle | 0.99 ± 0.01 | 258.5 ± 4.8 | 323 ± 27 | 0.00 | 0.01 |
| sparse | 0.00 ± 0.00 | -162.9 ± 27.8 | 1000 ± 0 | 0.00 | 1.00 |

**Stochastic policy** (actions sampled, as during training)

| Variant | Success rate | Original return | Episode length | Crash | Timeout |
|---|---|---|---|---|---|
| default | 0.64 ± 0.45 | 219.7 ± 52.7 | 534 ± 298 | 0.04 | 0.32 |
| settle | 0.31 ± 0.16 | 185.5 ± 17.8 | 844 ± 81 | 0.05 | 0.64 |
| sparse | 0.00 ± 0.00 | -127.3 ± 10.4 | 1000 ± 0 | 0.00 | 1.00 |

Per-seed stochastic success: default 0.94 / **0.00** / 0.97; settle 0.29 / 0.13 / 0.51.
Means over 3 seeds hide this split; see `figures/outcomes.png`.

![Learning curves](../figures/learning_curves.png)
![Outcomes per seed](../figures/outcomes.png)

## Failure mode 1: sparse reward, the agent never sees a success

**What happened.** Sparse policies never landed: 0 of 600 held-out episodes and 0 of
6,606 training episodes (4,291 crashes, 2,315 timeouts). Deterministic sparse policies
hold altitude far from the ground until the 1000-step limit. Final height is 1.4-2.0
in observation units, where the episode starts at about 1.4, the top edge of the
screen. Seeds 0 and 2 spend about 90% of steps above the visible screen
(`worst_sparse_s0_hover.gif` shows only exhaust particles for this reason).

**Why.** PPO learns from *differences* in return between actions (the advantage).
Landing on the pad by random exploration needs a long, precise sequence of
actions, and it never happened, so the +1 never appeared in any training batch. The
only signal left was -1 (crash) vs 0 (timeout). The policy learned the one thing
that signal teaches, *stay away from the ground*, and climbing is a reliable way to do
that. This is an **exploration** failure, not a learning failure: the reward we
care about was never observed, so there was nothing to learn from.

The learning curve also shows a large transient (original return about -6,300 at 0.33M
steps, off-scale in the figure). It happens while the crash rate drops from 100%
to 0%, which suggests the policy first learned "fly up" too eagerly. I didn't save
those checkpoints, so this is an inference from the curve, not something observed.

## Failure mode 2: settle bonus, reward hacking that only shows under sampled actions

**Design.** settle = default + 0.3 per step while both legs are down and speed < 0.05,
minus 0.3 per step for firing an engine while both legs are down. Intended: "once down,
stop firing so the lander comes to rest". It is deliberately not potential-based.

**Predicted before training** (`docs/predictions.md`): the episode only ends with +100
once Box2D puts the lander to sleep, 26-53 steps after the last engine firing, and
SB3 treats the time limit as a cut-off (it adds the value estimate of the last state).
So "stay on the pad and keep pulsing an engine" (about 0.27/step, valued at about 270)
beats "settle and end" (about 112).

**What happened.**

| Prediction | Verdict |
|---|---|
| P1: deterministic settle times out more, succeeds less than default | **Wrong**: 0.99 success, same as default |
| P2: settle timeouts end on the pad, firing often | **Holds under sampled actions**: 92-100% of settle timeouts end with both legs on the pad |
| P3: shaped training return far above original | **Holds**: gap of +125 / +141 / +138 in the last 100 training episodes |
| P4: sparse learns far more slowly | **Holds** (it never lands) |
| P5: sparse fails by timeout, not crash | **Holds** (100% timeout) |

![Shaped vs original return](../figures/reward_gap.png)

Diagnostic (`results/pad_firing.csv`, 20 held-out episodes per policy, sampled
actions): the probability of firing any engine while down and still on the pad.

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| default | 0.06 | 0.33 | 0.11 |
| settle | 0.21 | 0.26 | 0.19 |

**Explanation (a hypothesis consistent with the data, not proven).** The policy sees only
the current state, and a lander resting on the pad sees almost the same state every
step, so it cannot follow "fire once every 25 steps". The only way it can pulse
*occasionally* is to keep a moderate chance of firing on every step. Settle policies
kept that chance at 0.19-0.26. That randomness keeps the lander awake and collecting
the per-step bonus, which is the exploit. Taking the most likely action ("do nothing")
removes the randomness, so the lander settles and the deterministic policy looks perfect.

**Why this matters.** The training reward *was* hacked (shaped return about 130 above the
original), yet deterministic evaluation shows nothing wrong. Whether a reward hack hurts
you depends on how you deploy the policy. Evaluating only the deterministic policy
would have missed it.

**Caveats.** Default seed 1 shows the same twitching (0.33, 94% stochastic timeouts)
with *no* bonus, so exploration noise plus the "must be asleep" termination rule can
produce this failure on their own. The bonus made it more consistent (3/3 settle seeds
vs 1/3 default), but with 3 seeds that is a pattern, not a statistically established
effect. The baseline (seed 0, 500k steps) showed the same behaviour in 20/20 sampled
episodes, before any reward change.

## Comparison and what it does and doesn't show

- **Deterministic: default and settle are indistinguishable** (return 255.6 ± 4.7 vs
  258.5 ± 4.8; success 1.00 vs 0.99). The settle term neither helped nor hurt the
  deployed policy.
- **Learning speed:** settle's success curve sits below default's around 0.4-0.6M steps,
  but the ±1 std bands overlap, with 3 seeds and 20 episodes per point. No claim.
- **Sparse:** clearly worse on every metric, in every seed and both modes.

## Limitations

- 3 training seeds per variant: the std across seeds is a rough estimate, and default's
  stochastic result (0.64 ± 0.45) is driven by one outlier seed.
- One set of PPO hyperparameters (tuned by the RL Zoo for the *default* reward); sparse
  and settle might do better with different settings (e.g. more exploration for sparse).
- One environment and one training budget (1M steps); sparse might find a landing
  with much more training or better exploration.
- The pad-firing diagnostic uses 20 episodes per policy; the failure-mode explanation is
  a hypothesis supported by these measurements, not a proof.
- Success requires the lander's centre to be between the flags and Box2D to put it to
  sleep; a different success definition would change the stochastic numbers.
