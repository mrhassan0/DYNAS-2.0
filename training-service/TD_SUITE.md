# TD training and evaluation across four architectures

This suite runs one predefined TD candidate and its matched controls for PendHRL, GNN, Invariant and Attention. It produces real trained checkpoints, independently seeded test episodes, and a report. It does not select a method based on favorable test outcomes or promise that TD wins.

**Comparison arms**

| Architecture | Arms | Teacher-only comparison |
|---|---|---|
| PendHRL | TD + grounded goals; grounded goals without teacher; plain baseline | TD vs goal-only |
| GNN | TD; baseline | TD vs baseline |
| Invariant | TD; baseline | TD vs baseline |
| Attention | TD; baseline | TD vs baseline |

There are nine training runs per training seed. The default seed is 1, matching existing experiments. Additional training seeds can be supplied when creating a suite; one seed does not establish reliability across training initializations. This is a fixed comparison, not a hyperparameter sweep or a reduced training method.

All arms train for 200 epochs of 100 outer updates, batch 128, rollout length 8, using the existing three-scenario pool and curriculum. That is 20,480,000 training transitions per arm, excluding teacher minibatches and evaluation interactions. CPU workers default to 16. Stopping is allowed from epoch zero. Existing learning-rate and entropy schedules are retained.

PendHRL uses both replay fixes. TD and goal-only use the same success-based goal ending, RECOVER stall condition and environmental-advantage-gated worker goal credit of weight 0.5. The current protocol adds no goal bonus to rewards or future return targets. Credit goes only to worker action layers, for novel progress with positive sampled environmental advantage; manager/stopping gradients are protected even during clipping. Plain PendHRL omits that goal mechanism, so its comparison with TD measures the whole package. Flat policies retain their action architectures and use the same stopping-target correction, recorded-stop replay and termination exploration in TD and baseline. Only TD enables the auxiliary teacher-goal head and its guarded supervised updates. No arm uses the currently problematic potential-shaping path. Goal frequencies are not forced to be uniform.

For flat TD, every joint-training teacher step is checked against the latest rollout batch. It must reduce teacher loss, keep the full primitive-action distribution within KL 0.01 per state, keep normalized value drift within 0.02, and preserve every sampled `V <= 0` stopping decision. Up to three halvings of the encoder step are tried; if none passes, only the teacher head learns and acting parameters and their optimizer state are restored. This limits interference from teacher learning; it does not guarantee return improvement or preserve behavior on all unseen states. Teacher warm-up precedes reinforcement learning and is not covered by these bounds. See [FLAT_TD_GUARD.md](FLAT_TD_GUARD.md).

The current initializer uses `td-four-models-v5-reviewed-context`. With an aligned dataset, its observable context is enabled in every TD/control arm and evaluation. TD defaults to confidence-weighted loss without inverse-frequency class balancing; warm-up epochs and teacher minibatch size are explicitly recorded. See [the authorized reviewed protocol](REVIEWED_TD_2026-11-16.md) for the frozen dataset revision, audit, coverage limitations, preflight and production run. Earlier frozen protocols retain their original settings. The legacy `full-v2` directory remains stopped and unchanged; resuming it does not acquire later fixes.

**Reproducibility and recovery**

- Initialization freezes agent/simulator Python source, scenario YAMLs and suite tools into the output directory. Future edits in the working repository do not change that suite.
- Both teacher files are hashed. Graph structure, finite features, label/state counts, goal/confidence schema, episode split and state-hash split are checked without relabeling data. Missing goal classes are recorded, not treated as proof that the data is wrong.
- Exact commands, package versions, manifests, source hashes, run segments, checkpoint hashes and per-episode outcomes are retained.
- Each arm has separate WandB, training logs and evaluation outputs. The original shared trainer lock is respected; no competing production trainer is deliberately launched.
- Resume uses the newest segment. Best-checkpoint selection is carried across segments. A changed frozen input is refused.
- An arm is complete only after both checkpoints finish all five scenario evaluations with the exact seed list and finite metrics. Evaluation failures stop the suite; a rerun resumes incomplete work. No failed arm silently advances the queue.
- Numerical failures in logged losses, gradients or evaluation metrics stop the arm rather than consuming the remaining training budget. Low early returns and unequal goal frequencies do not trigger an automatic restart or a changed protocol.
- Create `STOP` in a suite directory to stop between arms. To terminate immediately, stop its runner process/service; it signals only the subprocess group it created. Checkpoints remain available for resumption.

**Evaluation and interpretation**

Best checkpoints are selected by Dynamic episode return during training. Both best and final checkpoints are then tested on Dynamic, Bridge, VarA, VarB and Test. These final held-out episodes do not select checkpoints.

The standalone evaluator runs exactly 100 independent episode seeds per scenario/checkpoint, beginning at 1,000,000. It explicitly resets policy state and random generators for each episode, enables final-stage defenses, and never calls Qwen. This avoids architecture-dependent episode counts caused by draining a vectorized evaluator. It records original environmental return, captures, episode length and reward per step; PendHRL also records goal occupancy and observable successes.

`summary.csv` contains all completed outcomes. `comparisons.csv` contains paired differences and 95% episode-bootstrap intervals. `report.md` is generated incrementally when an arm finishes, with an all-model table so TD models can also be compared descriptively against the other architectures' baselines. Reward per step pools reward/steps within each scenario, matching the repository's metric; the mean episode-wise rate is retained separately. Intervals describe evaluation variability conditional on a trained model; they do not measure uncertainty across training seeds. Episode return is the primary metric. Capture and length tradeoffs remain visible; a shorter episode alone is not declared a win.

These matched, retrained baselines include the specified correctness changes. They should be distinguished from historical published baseline numbers and from the earlier live protocol lacking recorded-stop replay. Do not merge checkpoints or results from different protocols.

**Commands, from the repository root**

Prepare the full comparison without starting training:

```bash
venv/bin/python training-service/td_suite.py init training-service/td-runs/full-v4-flat-guard
```

When training is explicitly authorized again, run using the frozen runner:

```bash
venv/bin/python training-service/td-runs/full-v4-flat-guard/source/tools/td_suite.py run training-service/td-runs/full-v4-flat-guard --wait
```

Run this under a persistent process supervisor or session for a multi-day job. `--wait` waits for a current trainer; it does not cancel existing queues. Do not launch a competing queue that will try to claim the trainer lock between arms.

Inspect status or regenerate a report:

```bash
venv/bin/python training-service/td_suite.py status training-service/td-runs/full-v4-flat-guard
venv/bin/python training-service/td_suite.py report training-service/td-runs/full-v4-flat-guard
```

Use `init --seeds 1 2 3` for multiple paired training seeds, or `--models gnn invariant attention` for a separately named subset. Budget changes create a separate suite; production manifests are not edited in place.

The aligned dataset supplies compact observable progress/failure context consistently to the teacher and students; it does not provide full sequence distillation. Missing goal classes remain documented. The guard uses sampled-state bounds; it is not a proof of policy invariance or stronger task performance.
