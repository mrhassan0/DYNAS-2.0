# Qwen dataset with shared observable context

The new job writes to
`NASimEmu-agents/training_data/llm_teacher_qwen38_aligned_v2/`.
Its fixed target is **12,000 accepted Qwen labels**. This is a collection
budget, not a claim that 12,000 is statistically optimal. Original datasets,
checkpoints, stopped training services and frozen experiment directories are
preserved. The job collects simulator rollouts and teacher labels; it never
calls a policy optimizer or starts PPO training.

## Input alignment

The teacher receives only observable host information plus the same compact
context encoded in each student's observation. There is no private 16-action
teacher history or active-manager goal. Context version 1 has thirteen columns:
elapsed/remaining episode fractions, history availability and length, recent
failure count, consecutive failures, consecutive failures on the last target,
steps without new observed progress, last action success and presence, and
per-host recent attempts, failures and last-target status. History counts
divide by 16; no-progress steps divide by the episode limit.

The success signal is the observation's action-result bit, including successful
actions with negative net reward. Progress tracks new observed discovery,
reachability, compromise, root access and known OS/services/processes. Context
contains no environmental reward, hidden sensitive-host labels or hidden
simulator state. It resets per episode and is computed identically during
training, teacher collection and evaluation.

Fresh records also retain the exact observed previous target/action ID as
metadata. The loader restores the flat models' existing previous-action one-hot
columns before the trailing context columns. PendHRL consumes the common graph
without those action columns. The teacher sees the compact context, not private
action-type metadata. Legacy records have unavailable previous-action metadata;
their zero padding is accompanied by the explicit unknown-history mask.

`--observation_context` appends these columns to **both TD and control arms**.
It is optional and off for legacy protocols. All four policy architectures
consume the added input features without an extra goal-conditioned action head
in the flat policies. New inputs require retraining; old checkpoints are only
used with their original inputs to collect behavior, and are never silently
resumed with a different input width. Teacher-only comparisons remain matched
after adding the same features to the controls. They are new matched baselines,
not reproductions of historical published baseline numbers.

## Collection and labels

- Training scenarios: Dynamic, VarA and VarB only. Curriculum stages: baseline,
  medium and full difficulty. Bridge and Test are excluded.
- Suitable states are sampled from the existing state pool, reusing observations
  rather than its labels. Their old reward-based history is discarded and
  explicitly marked unavailable. Host summaries are rebuilt from stored graph
  observations using the current schema.
- Fresh rollouts use one frozen checkpoint per architecture plus a random policy
  over discovered reachable targets. Checkpoints are selected by recorded
  training step, with a plain PendHRL collector preferred; test returns do not
  choose them. Some collector checkpoints were teacher-trained. Exact files and
  hashes are recorded; no claim of exclusively baseline behavior is made.
- Half of network episodes allow ordinary stopping; half disable stopping to
  reach later decision states. This exploration intervention is recorded.
- Each cell starts with ten episodes. If the deduplicated pool is too small,
  up to three complete collection rounds are allowed, governed by pool size
  alone. There is no adaptation to test returns or desired goal frequencies.
- Labels are requested round robin across scenario, difficulty, behavior policy
  and observable decision conditions, including detection pressure, failures,
  stalled progress, user access, frontier states and late episodes. These
  condition strata are not target goal labels. The resulting sampled goal mix
  is not claimed to represent the natural rollout distribution.
- Qwen `qwen3.8:27b` runs locally on isolated port 11435 with a 32,768-token
  context. The installed model digest, frozen code, prompt and inputs are
  retained. No model download, heuristic label substitution or equal goal quota
  is used.
- Standard output validation is supplemented with observable feasibility checks
  for access, escalation, recovery and detection goals. Invalid labels remain
  in the audit journal; they do not enter training. This checks some necessary
  conditions, not optimality or teacher confidence calibration.

## Integrity, completion and recovery

The SQLite journal commits candidate states and labels transactionally, with
compressed graph observations. Resume preserves completed cells and attempted
labels. A deterministic episode split assigns about 80% to train and 20% to
teacher validation; train base graphs also present in validation are removed
before labeling. Exact graph/layout hashes and source/checkpoint hashes are
recorded. Validation labels are not used to pick dataset size or goal quotas.

The final export writes `dataset.jsonl`, streamed `dataset_states.pkl`, rejected
records and `dataset_manifest.json`. `READY` is written last, after verifying
nonempty train/test splits, no episode/base-state overlap, the target valid
count and valid-label coverage for every network/scenario/difficulty cell.
Missing goal classes are reported; labels are not fabricated to fill them.

API failures stop without committing a fake rejection. Excessive rejection
rates or low disk space stop the job with its journal intact. Inspect
`state.json` and the worker log before resuming. Creating `STOP` inside the
dataset directory stops collection/labeling between observations or requests.
This dataset-specific stop marker is separate from the production-training
stop markers, which remain in place.

The job is supervised by the user services `dynas-qwen-aligned-v2-dataset` and
`dynas-qwen-aligned-v2-server`. The owned teacher server stops automatically
when the worker exits. No boot-time training services are enabled. Inspect or
manage this dataset job from the repository root:

```bash
venv/bin/python training-service/dataset-jobs/aligned-v2/manage.py status
venv/bin/python training-service/dataset-jobs/aligned-v2/manage.py stop
# When explicitly resuming, clear this dataset's STOP marker first, then:
venv/bin/python training-service/dataset-jobs/aligned-v2/manage.py start
```

The label-free preliminary snapshot was preserved separately before bulk
labeling to correct previous-action metadata. Its verified legacy observation
rows were reused; its fresh cells are recollected. No existing Qwen labels were
rewritten or passed off as newly generated labels.

After `READY`, prepare a new experiment explicitly using the dataset:

```bash
venv/bin/python training-service/td_suite.py init training-service/td-runs/aligned-context-v1 \
  --dataset NASimEmu-agents/training_data/llm_teacher_qwen38_aligned_v2
```

Initialization automatically applies the context contract to every TD/control
arm and to evaluation, and selects protocol `td-four-models-v4-aligned-context`.
It does not start training. Train only on the dataset's `train` split.

The revised dataset removes a specific teacher/student information mismatch and
broadens behavior coverage. It does not guarantee equal goal frequencies,
effective learning of every goal, or performance gains over any baseline.

Verification on 2026-11-15: 201 available tests passed and one skipped, including
native and teacher-input agreement before and after an action, finite real PPO
updates for all four models, recorded previous-action restoration, journal
recovery, episode/base-state separation and frozen exports. Fifteen additional
test files require the absent `experiments` package and were excluded. An actual
local Qwen preflight label passed schema and feasibility checks before the job
was launched. Production PPO training remained stopped.
