# Dataset-only next-decision supplement

Completed: 96 Qwen decisions, 86 structurally accepted, 83 retained after
excluding three proposed OS scans whose OS was already observed. Ten rejected
decisions and all raw attempts remain available for review. Raw responses and
goal names were never rewritten to fill a class.

The curated set contains 49 training and 34 validation examples. Training now
covers six primary goals: DISCOVER 2, ENUMERATE 22, GAIN 15, ESCALATE 3, PIVOT 3
and CAPTURE 4. Validation covers five, with no DISCOVER. REDUCE and RECOVER
remain absent as primary choices despite 22 observable opportunities of each
kind in the selected set. Their feasible-list annotations remain separate.

The independent audit passed observation/readiness parity, provenance, hidden
threshold exclusion, context length, canonical split isolation and absence of
base-state overlap with the prior 192 labeled examples. Related checks passed
48 tests. Both the labeling worker and Qwen server shut down, and the training
service remained inactive.

**Scaling decision: do not start full eight-class single-label collection.**
This experiment expands primary coverage from the earlier five to six under a
different, explicit next-decision contract; it does not establish superior RL
return or interchangeable labels. The remaining evidence suggests risk and
recovery often describe constraints/modes on another objective, rather than
its primary identity. That is an interpretation of these labels, not proof
that they can never be primary. Do not force those names onto ordinary goals.
Preserve their feasible annotations for a separately designed annotation/loss
contract, and obtain genuine held-out discovery support before claiming full
primary coverage. No training/reward implementation was changed here.

This follow-up preserves the completed v4 pilot and creates a separate v5
diagnostic supplement. Training remains stopped; no full collection is started.

The primary label now explains the next decision, rather than the final intent
of a multi-step plan. Missing service/process/OS prerequisites justify
ENUMERATE; known observed prerequisites are required before an access or
escalation label is eligible. DISCOVER refers to an actual non-exhausted subnet
scan. REDUCE explains a target choice changed by an observable exposure tradeoff;
RECOVER explains abandoning the last target after observed failure/stall.
Neither risk nor recovery is automatically primary merely because it is eligible.

The teacher also records an abstract next_action_type and decision_basis. All
raw outputs and rejected attempts are retained. Two readiness bits are computed
only from already observed facts and the fixed action catalog; these exact bits
are appended to the shared graph. The dataset context is version 3 and is not
enabled in the current training loader/reward implementation.

The supplement labels at most 96 unused states from the existing observed pool.
It introduces no new simulator rollouts, hidden host identities, or held-out
model evaluation seeds. The original canonical scenario-instance splits are
retained, with labeled v4 base states excluded. Outcomes in subsequent original
collector behavior are inspected only after label selection; they do not show
teacher-conditioned success or causality.

An early sample-selection audit found that a flat loop over sorted acquisition
cells favored earlier opportunity families. The dataset worker was paused,
33 completed decisions preserved, and remaining selections revised within the
96-state budget. The revised set contains 22 observed exposure and 22 recovery
opportunities. No teacher answer counts were used to choose replacements.
`selection_revision.json` records both key lists, the exact method and script
hash; the frozen acquisition/label sources remain intact. The reusable working
collector now rotates opportunity families before cells; a regression test
checks that the last families cannot be starved. Related checks passed 47 tests.

Outputs:
`NASimEmu-agents/training_data/llm_teacher_qwen38_decision_v5_supplement/`.
See REPORT.md and independent_audit.json after completion. Existing v4 and new
v5 primary labels have different decision units and must not be silently merged.
The pilot does not receive a training READY marker.

Live progress:

```bash
venv/bin/python training-service/monitor_coverage_pilot.py --live --dataset NASimEmu-agents/training_data/llm_teacher_qwen38_decision_v5_supplement
```
