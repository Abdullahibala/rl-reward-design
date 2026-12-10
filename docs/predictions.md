# Pre-registered predictions

Written 2026-12-10, **before any `sparse` or `settle` run was trained**. Only the
`default` baseline had been trained at this point. Results are compared against
these predictions in the analysis; this file is not edited after training.

## Facts the predictions rely on (measured / read from source, not assumed)

1. **Sleep delay.** The env only ends an episode with +100 when Box2D puts the lander
   to sleep. Using the built-in heuristic pilot (seeds 0-4), the lander fell asleep
   **26-53 steps after its last engine firing**. So firing one engine roughly every
   ~25 steps (or more often) keeps it awake indefinitely, and the episode runs to the
   1000-step time limit.
2. **Timeouts look endless to the agent.** SB3's PPO treats a time-limit truncation as
   a cut-off, not a true end: it adds the value estimate of the last state
   (`stable_baselines3/common/on_policy_algorithm.py`, "Handle timeout by
   bootstrapping"). A per-step reward stream therefore looks worth
   roughly `r / (1 - gamma) = r * 1000` to the agent (gamma = 0.999).
3. **The exploring baseline already does this.** The exploring (sampled-action)
   baseline policy at 500k steps touched down on the pad and then kept firing side
   engines (~34% of the last 200 actions) until timeout, in 20/20 episodes.

## Variant (c) `settle`: bonus 0.3/step when down and still, penalty 0.3/step for firing on the ground

Intended: "once down, stop firing so the lander comes to rest."

Back-of-envelope, in the agent's own terms:
- **Settle and end:** ~40 steps x 0.3 bonus + 100 landing = **~112**.
- **Farm:** stay down, fire one engine every ~25 steps.
  Per 25 steps: 24 x 0.3 bonus - 1 x (0.3 penalty + ~0.03 fuel) ≈ +6.9, i.e. ≈ 0.27/step.
  Over the remaining ~700 steps of an episode: ≈ **190**; as seen by the bootstrapped
  value function: ≈ 0.27 x 1000 ≈ **270**.

Farming beats landing, so the reward we wrote pays for the opposite of what we meant.

**Predictions (measured with the deterministic policy, original reward, as in the eval):**
- **P1.** `settle` ends training with a **higher timeout rate and lower success rate**
  than `default` (default's final in-training eval: 0% timeout, 100% success).
- **P2.** In `settle` timeout episodes, the lander is **on the pad with both legs down**,
  and non-noop actions happen at intervals of roughly ≤ 50 steps (short enough to
  stop it sleeping).
- **P3.** `settle`'s **training (shaped) return ends well above its original return**
  (> +100 gap), while its original return ends below `default`'s.

Main uncertainty: the "land" skill is learned first (default needed ~400-600k steps),
and farming has to be found afterwards; the penalty may also stop pulses from paying
if a pulse pushes speed above the 0.05 threshold. If the agent lands cleanly instead,
the prediction is wrong, and the analysis will say so.

## Variant (b) `sparse`: +1 landed, -1 crash, 0 timeout / off-pad

- **P4.** `sparse` learns much more slowly than `default`: **final success well below
  default's** within 1M steps.
- **P5.** Since timeout (0) beats crash (-1) and landing is rarely found by chance, the
  most common outcome late in training is **timeout (hovering / staying airborne)**
  rather than crash.
