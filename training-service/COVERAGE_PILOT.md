# Dataset-only semantic coverage pilot

Completed: **192 authentic Qwen state decisions, all accepted**, with 128
training and 64 validation records. All eight goals appear in Qwen's feasible
sets in both splits. Primary counts are CAPTURE 77, ESCALATE 76, GAIN 24,
PIVOT 14 and ENUMERATE 1; DISCOVER, REDUCE and RECOVER have no primary labels.
The single ENUMERATE example is in training, with none in validation. REDUCE
and RECOVER each have only two feasible validation annotations.

The independent audit passes all 192 paired records: cue parity, hashes,
threshold exclusion, model provenance, no context truncation, and no
episode/instance/base-observation split overlap. Related regression checks
passed 57 tests. Both the dataset worker and Qwen server shut down after
completion; training remained inactive throughout.

The pilot is **not cleared for full single-label eight-goal collection or
training**. Input engineering improved, but primary-choice overlap/rarity
remains. Feasible-set annotations are preserved for explicit future use and
are never silently substituted for missing primary labels.

See the dataset's `REPORT.md`, `coverage_verdict.json`, `independent_audit.json`
and `teacher_targets_contract.json`. The updated fourteen-export comparison
is `dataset-comparison-20261116/post-pilot/comparison.md`.

The user authorized dataset corrections and a bounded pilot, excluding full
collection/training. Existing training services remain stopped, STOP markers
remain in place, and no old dataset is modified.

The successor diagnostic dataset is
`NASimEmu-agents/training_data/llm_teacher_qwen38_coverage_v4_pilot`.
Its frozen source and SHA256 manifest define the exact acquisition and teacher
contract. The only teacher is the already-installed `qwen3.8:27b`; every raw
response, retry, rejection, prompt, input hash and model digest is retained.

## What changed in the dataset contract

- ProcessScan's observation defect is corrected; exact private thresholds are
  removed defensively before graph storage and teacher summaries.
- CAPTURE identifies priority only from positive value already revealed in an
  accessed host observation. It requires new root on that user-access target;
  there is no invented post-root capture/exfiltration operation.
- PIVOT means first access in an observed subnet without a foothold; ordinary
  local access remains GAIN. DISCOVER requires a newly observed subnet.
- Scan attempt/completion, subnet ownership and discovery-age cues are stored
  in the common graph as well as the teacher summary. OS enumeration counts.
- REDUCE describes lower observed-exposure novel progress in the presence of a
  riskier alternative; it does not promise a nonexistent cooldown. The .15
  exposure contrast is an explicit contract parameter, not a private IDS limit.
- RECOVER requires actual failures or four stalled steps and a changed approach.

This is a **new dataset contract**, not an enabled training/reward change.
Context version 2 deliberately fails the current version-1 training loader.
The pilot writes `PILOT_COMPLETE`, never the training `READY` marker. Runtime
integration and matched controls are separate future work.

## Acquisition and audit

At most 192 distinct state decisions, with two recorded attempts per state.
Short episodes use four existing policy checkpoints across the three training
scenarios and three curriculum stages. The second episode in each cell mixes
observation-guided acquisition actions with the frozen policy to reach missing
decision situations. These actions produce states; they never generate labels.
No optimizer or PPO update is called by the pilot collector.

Selection rotates observable opportunities and acquisition cells before any
teacher answers exist. It imposes no label quotas. Canonical scenario-instance
seeds are grouped across policies for splitting; training base observations
matching validation are removed before selection and labeling. Bridge/Test
and final model evaluation seeds are excluded.

`REPORT.md` separates primary-choice counts, Qwen-authored feasible alternatives,
and outcomes witnessed during the next eight collector steps. Feasible labels
do not become additional primary examples. Behavioral witnesses do not imply
teacher-conditioned success or causal improvement. An absent primary class is
reported as absent. No full eight-goal or superior-return claim follows just
from successful file validation.

`training-service/audit_coverage_pilot.py` independently checks every exported
cue against its paired graph, versions/hashes, hidden-threshold exclusion, and
episode/instance/base-state split isolation. It writes `independent_audit.json`.

The independent audit also exports `teacher_targets.npz`: primary indices,
Qwen-listed feasible-goal membership, targets, horizons and primary confidence,
in exact paired-file row order. Membership is boolean, not a fabricated soft
probability or a guarantee that unlisted goals are impossible. See
`teacher_targets_contract.json`. The current cross-entropy reader uses only
primary choices; using feasible-set supervision requires an explicit future
loss integration. It is not silently enabled by exporting these arrays.

Live progress, including measured labeling ETA:

```bash
venv/bin/python training-service/monitor_coverage_pilot.py --live
```

The first collector draft was interrupted after discovering unnecessary
quadratic cue extraction. It was archived under
`training-service/dataset-jobs/coverage-pilot-initial-collector`, without teacher
labels, and is not appended to the successor. The successor freezes the tested
cached extractor before collection; its original source hashes remain intact.
