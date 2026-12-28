# Flat teacher updates and PPO replay

GNN, Invariant and Attention consume the same offline goal labels as PendHRL,
through an auxiliary head on the shared encoder. They retain their original
primitive-action policy architecture. PendHRL's goal-conditioned worker remains
architecturally different; these changes do not make the models equivalent.

## Recorded stopping

With `--flat_replay_recorded_stop`, each rollout records `(action, stopped)`.
PPO uses the recorded stop decision when computing old and new likelihoods.
It no longer changes a recorded action into STOP when the critic crosses zero,
or forgets that stopping was disabled by episode exploration. The suite enables
this correction in both flat TD and baseline arms. Without the flag, legacy
tensor replay remains supported.

## Bounded joint-training teacher steps

`--flat_td_guard` requires teacher distillation, recorded-stop replay and no
potential shaping. After PPO, the latest rollout batch provides reference
values and the complete primitive-action distribution for each state, without
sampling actions or consuming random numbers. A candidate teacher step is
accepted only if all of the following hold:

- Teacher loss on that teacher minibatch does not increase beyond numerical
  tolerance (1e-6 in the weighted loss).
- Maximum per-state KL divergence is at most `--flat_td_max_kl` (default 0.01).
- Maximum `abs(V_new - V_old) / max(1, abs(V_old))` is at most
  `--flat_td_max_value_drift` (default 0.02).
- No sampled state changes sides of the `V <= 0` stopping rule.

`--flat_td_backtracks` defaults to 3: a full step and then encoder step scales
1/2, 1/4 and 1/8. The goal head takes its full proposed step. Accepted reduced
steps keep the candidate Adam moments. If no candidate passes, model and
optimizer state are restored, and only the goal head is updated. Fallback has
no immediate effect on acting: the head does not select actions. Any exception
restores model weights, optimizer state and parameter trainability.

Joint-training logs report encoder acceptance rate, maximum accepted KL/value
drift, mean accepted step scale (zero for fallback), and rejected candidate
count. Frequent fallback means little teacher information reaches the acting
encoder; it is a diagnostic, not evidence of successful distillation.

The guard adds inference passes, model/optimizer snapshots and occasional
retries per teacher minibatch. It is not a claim of lower training cost. The
bounds apply to the latest rollout batch and one auxiliary update at a time;
cumulative drift, unseen states and future returns are not bounded. Initial
teacher warm-up happens before PPO learning and is not guarded. Goal frequency
and confidence handling are unchanged; goals are not relabeled or equalized.

The suite uses a new frozen protocol version for these changes. Resume metadata
records the flags, guard version and bounds, and rejects changed settings.
Old stopped snapshots remain unchanged. No long training run is started by
these fixes. Better environmental returns require matched retraining and
evaluation and cannot be guaranteed by correctness tests.

## Verification

`tests/test_flat_td_guard.py` checks all three actual flat models: complete
policy probabilities, RNG preservation, recorded exploration and STOP replay,
accepted teacher learning, reduced-step acceptance, exact fallback restoration,
rollback after a failed fallback, nonfinite loss handling, real PPO updates,
legacy tensor replay and resume configuration checks. Protocol tests verify
that matched arms differ only in teacher-related settings.

On 2026-11-15 the available regression suite passed: 183 tests passed and one
skipped. Fifteen other test files could not be included because they import
the repository's absent `experiments` package. These are implementation checks,
not trained performance results. The production lock was free and both stop
markers remained present after verification.
