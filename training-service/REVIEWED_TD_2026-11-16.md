# Reviewed TD comparison, authorized 16 November 2026

The user instructed: **"do all steps by you"**, covering the coverage audit,
justified data revision, end-to-end verification, matched training and final
evaluation. This authorizes the new reviewed suite. Historical stopped suites
and legacy queues remain stopped and unchanged.

## Data decision made before RL outcomes

The original `llm_teacher_qwen38_aligned_v2` export remains immutable. Its audit
and a bounded supplement are retained in
`training-service/dataset-jobs/aligned-v3-review/`. Selection used unused
**training** states only: 48 exploration-frontier decisions and 46 detection
decisions, spread across available scenario/difficulty/behavior cells. It did
not request particular output goals or access validation outcomes.

Qwen accepted all 94 cases. Their labels were 57 ESCALATE, 17 ENUMERATE, 14
RECOVER and 6 GAIN_INITIAL_ACCESS. The separately frozen
`llm_teacher_qwen38_aligned_v3_reviewed` contains 12,094 labels: **9,683 training
and the original 2,411 validation labels**, with validation rows unchanged.
The new dataset passed paired-file integrity checks before READY was written.

Three teacher goal classes remain absent and PIVOT remains rare. Pressure
coverage exists; Qwen often expresses risk-aware decisions through ordinary
access/escalation goals. CAPTURE's root-access proxy overlaps those goals, and
sensitive identity is intentionally hidden. Additional queries do not establish
that every missing goal is distinct and appropriate. The experiment therefore
does **not** claim complete eight-goal teacher supervision. No labels were
fabricated or renamed to fill counts, and the ontology/success rules are retained.

## Fixed method and controls

All TD arms use confidence-weighted goal loss with the existing 0.05 label
smoothing, **without inverse-frequency class balancing**. The old default would
give each of ten original PIVOT training examples a weight of 191.78. Disabling
that option avoids strongly amplifying this tiny sample and retains the observed
teacher label mix. The tradeoff is less emphasis on rare classes. This is a
predeclared design choice, not a demonstrated optimum or a response to RL test
results. No online Qwen call occurs in training or evaluation.

The nine arms are PendHRL TD, no-teacher goal mechanism, plain baseline; and TD
plus baseline for each of GNN, Invariant and Attention. Every arm receives the
same observable context features. Matched arms share all non-teacher settings
within each architecture. PendHRL's goal-only control isolates teacher guidance;
its plain baseline comparison measures the whole semantic package. Flat TD
retains its auxiliary-head architecture and bounded teacher updates.

## End-to-end preflight

`training-service/td-runs/preflight-reviewed-context-v1` uses the reviewed data
and frozen source. Each arm receives two PPO outer updates, batch 2, rollout 8,
episode limit 32, one teacher warm-up epoch with minibatches of 64 where
applicable, and best/final evaluation on all five scenarios with two episode
seeds starting at 900000. These seeds differ from production final evaluation.
Preflight returns are implementation checks and are not used to select methods,
hyperparameters or checkpoints for production.

The initial sandbox invocation could not start WandB's offline Unix socket. The
same frozen preflight was rerun on the host; its experiment configuration was
unchanged. This was an execution restriction, not evidence about the method.
The available regression suite passed: 201 tests passed and one skipped. Fifteen
other files import the absent `experiments` package and could not be included.

## Full comparison

After all nine preflight arms pass, freeze a separate suite at
`training-service/td-runs/reviewed-context-20261116`. The fixed production budget
is seed 1, 200 epochs x 100 outer updates, batch 128, rollout 8, CPU workers 16,
episode limit 400. Teacher arms use the existing three warm-up epochs and
minibatches of 16. This is 20.48 million environmental training transitions per
arm; teacher gradient steps and evaluation interactions are additional.

Both best and final checkpoints receive 100 independent episode seeds starting
at 1000000 on Dynamic, Bridge, VarA, VarB and Test, with final-stage defenses.
Checkpoint selection uses Dynamic training-time evaluation; final held-out
episodes do not select checkpoints. Report environmental return, captures,
episode length and reward per step. Paired episode bootstrap intervals are
conditional on one trained seed and do not establish training-seed robustness.

The frozen runner writes per-arm logs/checkpoints and incremental
`summary.csv`, `comparisons.csv` and `report.md`. One trainer runs at a time
under the shared lock. Numerical failures stop the queue; low returns or unequal
goal use do not silently change the protocol. A completed pipeline can show a
loss or mixed results; it is never automatically declared a TD win.

Monitor after launch:

```bash
venv/bin/python training-service/monitor_td_suite.py training-service/td-runs/reviewed-context-20261116
```

The monitor is read-only; Ctrl+C closes it while the suite continues.

## Launch verification

All nine preflight arms completed. The production gate verified 90 evaluation
files and 180 finished episodes, matching source, dataset and roster. The full
suite started on 16 November under `dynas-td-reviewed-context.service` with
PendHRL-TD first. The service is enabled for reboot recovery and resumes the
new suite's checkpoints; it does not revive historical queues. Numerical errors
stop the service without an automatic retry loop.

To stop this suite persistently, create its own stop marker and disable the
owned service:

```bash
touch training-service/td-runs/reviewed-context-20261116/STOP
systemctl --user disable --now dynas-td-reviewed-context.service
```

Resumption requires a new instruction, clearing this suite's STOP marker and
starting its service. Completed evaluations are retained and verified.
