# Removing the incentive to earn goal bonuses through extra actions

The earlier method trained the worker on `environment reward + beta * goal success`. Even with a separate environment critic, that worker could prefer additional goal-achieving actions for their bonus. Keeping bonuses out of the manager's reward did not remove the worker's incentive or gradients through shared features.

The revised candidate uses `--dhrl_worker_goal_credit 0.5` together with goal-success logic and both replay fixes. The legacy additive flag remains available for reproducing earlier experiments, but the current suite generator no longer selects it. All existing runs remain stopped. Frozen snapshots and checkpoints are unchanged.

**What changed**

1. Both manager and worker use the original environment returns and environment value targets. There is no extra reward stream, no accumulated future goal bonus and no separate goal-bonus critic.
2. Novel goal progress receives extra action-learning credit only when that recorded action has positive sampled environmental advantage. Zero-advantage and negative-advantage actions receive none, even if their goal succeeds. STOP actions never receive it.
3. The extra gradient is requested only for the worker GAT, worker normalization and action head. It cannot directly train the manager encoder, goal embeddings/refinement, manager selector, termination head or value head.
4. The environment gradient is clipped first. Extra worker credit is fitted inside the remaining worker norm budget without rescaling the manager/critic gradient groups. This closes the indirect coupling that a second global clipping operation would introduce. The total gradient norm remains bounded.
   Before combining worker gradients, a component opposing the environmental worker gradient is projected away. Positive sample advantages alone do not prevent aggregate gradient conflict. This is a local gradient safeguard, not a guarantee about finite Adam steps or future return; the projection idea is related to [PCGrad](https://arxiv.org/abs/2001.06782).
5. Episode-level observed-count maxima prevent lost/reacquired observations from repeatedly earning credit. Detection reductions receive credit at most once per episode, preventing repeated raise/lower cycles from farming it. Ordinary goal completion may still occur repeatedly; these restrictions govern training credit only.
6. Credit is recorded once from the true transition before terminal state resets and retained with the rollout. PPO never recomputes it from a different episode or replay history. Clone/reset/teacher-state restoration includes its bookkeeping.
7. A new credit weight and rule version are recorded in checkpoint configuration and checked on resume. The additive and credit modes cannot be combined. Shared reward shaping is incompatible with the new credit mode.
8. `worker_goal_success_rate` tracks novel completion proposals in this mode. `worker_goal_credit_rate` records the fraction with positive environmental advantage on the last PPO pass, averaged across updates. This distinguishes frequent goal success from progress that supplies useful action guidance.

For a recorded continuation, the extra objective is a clipped worker-policy surrogate weighted by `beta * novel_success * max(environment_advantage, 0)`. It is not added to the reward used for value estimation. The ordinary PPO terms continue to penalize actions with negative environmental advantage.

**Scope of the protection**

The explicit bonus-return incentive is removed, and the extra gradient path into stopping is blocked. The entire learned policy is not guaranteed to remain unchanged: worker actions intentionally change, future trajectories can change, and approximate critics can misjudge an action's true advantage. TD's separate teacher updates still affect shared representations. This is not a theorem that episodes must become shorter, that the optimal policy is preserved or that TD must beat the old method.

The design draws on advantage-weighted learning and separation of manager/worker objectives, but it is a repository-specific PPO adaptation, not an implementation of either [AWR](https://arxiv.org/abs/1910.00177) or [FeUdal Networks](https://proceedings.mlr.press/v70/vezhnevets17a.html) in full.

**Regression coverage**

`tests/test_worker_goal_credit.py` covers count loss/recovery cycles, detection oscillations, signed environmental advantage, STOP exclusion, per-episode resets and state restoration, unchanged environment targets, manager/critic update isolation under clipping, finite real recurrent updates, missing rollout data, incompatible modes and changed resume settings. Existing compatibility tests still verify that disabled features preserve the original network behavior.

Create a new suite directory for `td-four-models-v2-goal-credit` when training is explicitly requested. TD and no-teacher goal-only arms must use the same credit mechanism and weight. Do not resume the stopped additive-bonus snapshot as though it were this new protocol. No training services were enabled or started for this change.
