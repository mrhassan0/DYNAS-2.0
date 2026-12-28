# Repository review and research assessment — 15 November 2026

This is a review, not an implementation change. Live training, checkpoints, launchers, datasets and simulator code were left untouched. Temporary reproductions used small local environments and temporary files; no teacher calls or new training runs were started.

The review covered the training entry point, PPO/recurrent replay, current DHRL and flat-policy paths, teacher collection/validation/storage/distillation, observation and defense/curriculum interfaces, evaluation, checkpoint/resume handling, current queues, tests and manuscript checks. It is not a line-by-line certification of every inherited agent, emulation integration or third-party module. Emulation was not exercised.

**Verification performed**

- The full `NASimEmu-agents/tests` invocation stops with 15 collection errors, all caused by imports of the removed `experiments` package. README.md already documents this limitation.
- Excluding those 15 files by their missing-package imports: **124 tests passed, 1 skipped**, across the remaining 20 test files.
- Python syntax parsing passed for 146 Python files in the agent, simulator, training service, scenario and manuscript trees, excluding training data, WandB artifacts and caches.
- `paper_cap/verify_manuscript.py` passed its manuscript/result checks. Those checks verify document consistency, not the validity of new training results.
- The corrected goal-switch replay and detection-dilution regression tests pass. Current training metadata identifies run `pw1gkgpu`, using goal success, worker reward 0.5 and true-switch replay.

**Findings, in priority order**

1. **P1 — Forced stop decisions are still reinterpreted during PPO replay.**

   `NASimEmu-agents/nasim_problem/nasim_net_base_hrl.py:534–546` first reads the recorded stop decision, then applies the current critic's `V <= 0` gate to it. After a critic update, replay can turn an action recorded as STOP into CONTINUE and score the worker action instead. The true-switch fix addresses goal switching, but not this separate stop-decision problem.

   Reproduction: with a four-environment DHRL batch, goal semantics and true-switch replay enabled, record four stops with critic output -1 after the minimum stopping age. Restore the pre-rollout recurrent state, change only the critic output to +1, and replay the recorded actions. Recorded stop decisions `[True, True, True, True]` become `[False, False, False, False]`. This directly affects the likelihoods used in training. A regression should test recorded decisions across critic updates, not only replay before updates. Preserve the recorded decision and define likelihood handling consistently with the gated behavior policy; do not silently score a different action.

2. **P1 — Resume validation omits scientifically important settings.**

   `NASimEmu-agents/main.py:186–260` saves/checks only part of the configuration. The current checkpoint omits `dhrl_goal_success`, `dhrl_worker_goal_reward`, `dhrl_replay_true_switch`, teacher dataset identity/split, teacher schedule, force-continue setting and the flat stopping-target flag from `training_state.run_config`.

   Reproduction against the current checkpoint: `validate_resume_run_config` accepts a changed worker reward of 999, disabled true-switch replay, and a different teacher dataset, with otherwise matching settings. The checkpoint's separate goal-success warning does not cover these changes. Save and validate the full algorithm configuration, dataset fingerprint, ontology/success-rule version and source revision. Preserve explicit compatibility rules for older checkpoints instead of inventing their missing metadata.

3. **P1 — Semantic-run launchers can evaluate stale checkpoints after resume.**

   `/home/user1/dynas_td_qwen_goalsem.sh:57–85` and the copied `/home/user1/dynas_pen_arm.sh` retain a nonempty `RUN` from the old state file. Main starts a new WandB directory on resume, but directory discovery is inside `if [ -z "$RUN" ]`. A resumed segment therefore never updates `RUN`, and final evaluation reads the earlier segment's checkpoints. Repeated interruptions can repeatedly resume stale progress. Track the current segment separately from the resume source and retain the best checkpoint across all segments.

4. **P1 — Semantic-run launchers can mark failed evaluations as complete.**

   The evaluation loops in those same home-directory launchers do not abort on an evaluator failure or validate all expected metric rows before setting `DONE=1`. `set -uo pipefail` alone does not exit on a failing pipeline. The parser prints `n/a` for missing values, then the script marks completion and can allow the queue to advance. Require successful evaluator exit status and complete, finite metrics for every requested checkpoint/scenario before committing completion state.

5. **P2 — Observation memory drops valid zero-valued updates.**

   `src/nasimemu/env.py:58–60` updates cached host fields only where incoming values are nonzero. This conflates an unobserved field with an observed value of zero. Reproduction: after cached access=1, compromised=1 and detection=0.5, an incoming row with those values zero still produces `[1, 1, 0.5]` after merging. Detection returning to zero and observations of lost access can remain stale. This is inherited simulator behavior, but it limits both teacher context and the new semantic-success conditions.

   Fixing it requires a field-visibility mask or action-aware merge. Replacing the rule with an unconditional overwrite would erase genuinely unobserved information. Treat an observation-interface correction as an environment version change applied consistently to all comparison arms.

6. **P2 — Teacher and student conditioning differ during distillation.**

   `state_summarizer.py` supplies recent actions, episode progress and optional goal context to the teacher. `dataset_reader.py:51–57` loads only graph observation, goal and confidence. Main performs teacher minibatch forward passes with `reset_hidden=True`, so the recurrent manager cannot reconstruct the labeled episode's preceding history from that isolated example. Teacher rationales and recommended horizons are also not distilled. This is a supervision limitation, not evidence that the label distribution must be uniform. History-dependent recommendations can be ambiguous to the student.

   Prefer short labeled sequence replay with a recurrent burn-in, or explicitly matched observable history features. A smaller no-history supervision design is another legitimate experiment. Do not claim history transfer while discarding the history used to decide the label.

7. **P2 — Reported training environment steps are undercounted by the rollout length.**

   Main takes `config.ppo_t` vectorized environment steps per outer update, but increments `tot_env_steps` only by `config.batch`. With the current `ppo_t=8`, reported training transitions are eight times too small. At 20,000 updates and batch 128 the nominal interaction count is 20,480,000, while the counter reports 2,560,000. This does not change the number of updates actually performed, but affects sample-efficiency claims, budgets and checkpoint metadata. Keep outer updates and environment transitions as separate counters; do not blindly multiply legacy metadata if combining versions.

8. **P2 — Potential shaping loses its telescoping property at rollout boundaries.**

   `llm_teacher/reward_shaping.py` emits zero on the final nonterminal transition of each rollout instead of including the next potential. The comment that this is neutral is not generally correct. Reproduction with gamma=0.99, lambda=1 and potentials `[0, 1, 0, 0, terminal 0]` split into two two-step windows: emitted shaping is `[0.99, 0, 0, 0]`, with discounted total 0.99; complete potential differences telescope to zero. Cross-window changes in lambda or the predicting network add further consistency requirements. Correctly obtain the boundary potential with preserved recurrent state, or defer/cache that transition. This path is **not enabled in the current semantic run**, so it is not a reason by itself to interrupt that run.

9. **P2 — Dataset append/resume is not compatible with every format the reader accepts.**

   `dataset_writer.py:51–65` reopens only the first pickle object, whereas `load_states` supports streamed pickle frames as well as a single list. Reproduction in temporary files: reopen two streamed tuple states and call `add`; `.append` raises `AttributeError`, after the JSONL has already gained a third record, leaving two states for three labels. Independently, writing the JSONL before truncating/rewriting the pickle makes interruption recovery fragile. Normalize supported formats when opening a writer, validate record/state alignment and make persistence recoverable. Existing capped artifacts were not modified in this review.

10. **P2 — Seed zero does not enable deterministic training.**

    Main uses `if config.seed` both for global seeding and for training-environment seeds. Thus CLI seed 0 is treated as unseeded, although standalone evaluation uses an explicit `is not None` check. Use `is not None` consistently. Current seed-1 runs are unaffected.

11. **Reproducibility debt — Important evaluation/data tooling and active launchers are not packaged together.**

    The removed `experiments` package prevents the complete test suite and its intervention/evaluation tools from running. Dataset-generation home scripts also invoke `llm_teacher.relabel_states` and `llm_teacher.balance_dataset`, which are absent from this checkout. Active semantic queues and the new goal-only arm live under `/home/user1`, outside versioned repository source. Restore/package the intended tooling and capture exact launch scripts and manifests before claiming end-to-end reproduction. Do not merely hide the collection errors and report a full-suite pass.

**Comparison design: one earlier gap is now addressed**

`/home/user1/dynas_B_queue2.sh` now schedules `MODE=goalonly` through `/home/user1/dynas_pen_arm.sh` after the TD/plain-baseline queue. In that mode, teacher flags are removed while goal-success logic, worker reward and replay fix remain. This is the appropriate additional teacher-effect comparison. Plain baseline remains useful for the complete-method comparison. Identical seed and flags do not guarantee identical trajectories, especially with extra optimizer updates and evaluation randomness; report paired evaluation seeds and uncertainty.

No goal-frequency equalization is recommended. The capped training set's unequal frequencies are not intrinsically wrong. Its 4,713 training labels contain zero REDUCE_DETECTION and six DISCOVER examples, which limits evidence for learning those decisions directly from this dataset; it does not establish that either goal ought to be more frequent. Check recommendation appropriateness in context.

**Research assessment and model-specific recommendation**

These are adaptations suggested by the code review, not methods already benchmarked against each other on DYNAS. None of the papers establishes that a particular adaptation will improve your four architectures.

| Candidate | Relevant research result | Fit to this repository |
|---|---|---|
| [Phasic Policy Gradient, ICML 2021](https://proceedings.mlr.press/v139/cobbe21a.html) | Separates RL and auxiliary phases and uses a policy-cloning constraint during auxiliary optimization. | Best first design candidate for GNN/Invariant/Attention: retain their action architecture and goal-label head, but limit policy drift caused by teacher feature updates. Protect critic predictions during the auxiliary step too, because stopping depends on their sign. This latter value-preservation addition is our proposed adaptation, not a result established by PPG. |
| [Gradient Surgery / PCGrad, NeurIPS 2020](https://arxiv.org/abs/2001.06782) | Projects conflicting task gradients in multitask supervised learning and RL. | An alternative for all four models **if measured teacher/PPO gradients conflict**. It needs both gradients before an update; the current separate Adam steps do not implement gradient surgery. It does not guarantee noninterference over finite optimizer steps or improved return. |
| [FeUdal Networks, ICML 2017](https://proceedings.mlr.press/v70/vezhnevets17a.html) | Separates manager goal setting from worker goal achievement, including worker intrinsic rewards and a gradient boundary between levels. | Strong conceptual fit for PendHRL. Your split losses and success conditions move in this direction, but the shared recurrent encoder/goal-refinement paths remain jointly trainable. Separate head gradients do not imply complete separation of manager representations. FuN's directional latent goals are also different from your discrete semantic ontology. |
| [DAgger, AISTATS 2011](https://proceedings.mlr.press/v15/ross11a.html) | Addresses imitation-learning distribution shift through expert labeling of learner-induced experience. | Later dataset improvement for all models: obtain offline Qwen labels on training states the learner actually struggles with. Preserve test isolation. Qwen is an imperfect recommender here, so the original expert assumptions and theoretical guarantees do not directly transfer. |
| [Kickstarting Deep RL, 2018](https://arxiv.org/abs/1803.03835) | Combines teacher policy supervision with RL and adjusts teacher influence. | Useful justification for combining imitation with reward optimization. Your data contains goal labels and scalar confidence, not primitive-action distributions, so action-policy KL distillation is not directly available for flat models. |
| [ELLM, ICML 2023](https://proceedings.mlr.press/v202/du23f.html) | Uses language-model-suggested goals to guide exploration/pretraining. | Supports grounding semantic recommendations in achieved behavior. It does not establish the teacher's causal contribution in your package, and it is not a direct replacement for your offline goal-label distillation. |

**Recommended next implementation experiment, after correctness fixes**

For **PendHRL**, retain grounded goal completion and separate reward targets, align distillation history, and audit where worker/teacher gradients enter shared manager features. Measure per-goal attempts, success, steps to success and environmental gain rather than maximizing histogram diversity. Keep the goal-only control identical except for teacher supervision.

For **GNN, Invariant and Attention**, first retain their flat action selection and use a PPG-inspired constrained auxiliary teacher phase. Snapshot actor and critic outputs on recent rollout observations immediately before that phase, then optimize the existing goal-label cross-entropy with bounded policy/value drift. PPO must still be free to improve both actor and critic in its own phase. This tests teacher representation learning without turning the baselines into new hierarchical agents. Full PPG with separate networks would be a larger algorithm change and should be named and controlled accordingly.

A proposed flat auxiliary objective is `lambda * L_goal + beta * KL(pi_before || pi_after) + eta * MSE(V_after, stopgrad(V_before))`, with the preservation terms evaluated on recent rollout data and goal loss on labeled training data. This is an experimental adaptation, not a claim that PPG provides a critic-sign or performance guarantee. Hard value-threshold decisions can remain sensitive even to small value changes.

Before adopting PCGrad or adding new losses, measure actor/critic changes caused by the existing teacher step, and gradient agreement between PPO and teacher objectives. Use one selected adaptation at a time; a stack of simultaneous changes would recreate the attribution problem.

The existing JSON dataset provides hard goals and confidence. Do not invent a Qwen probability distribution over primitive actions. A separate action-distillation study would require appropriate action-level teacher data or a suitable trained action teacher.

**Practical order**

1. Address recorded-stop replay and launcher/resume correctness; add regression coverage for the reproduced cases.
2. Version the protocol and preserve current artifacts. Apply any changed training algorithm consistently to future comparison arms; do not combine segments trained with different algorithms under one unchanged run label.
3. Keep the already queued goal-only comparison. Finish the matched evaluation before attributing the gain to Qwen.
4. Investigate history alignment for PendHRL and constrained auxiliary learning for flat models as the next separate experiments.
5. Restore the missing reproducibility tools and report original environmental rewards, actual interactions, stopping/coverage tradeoffs and uncertainty.

Syntax checks and unit tests support implementation correctness only within their coverage. They cannot establish semantic usefulness, causal attribution or a guaranteed improvement in return.
