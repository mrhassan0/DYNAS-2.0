# Proposed full-coverage contract — not enabled

Follow-up: the user subsequently authorized dataset-only implementation and a
bounded Qwen pilot. The versioned implementation is documented in
`../COVERAGE_PILOT.md`; no new runtime goal meanings or training are enabled.
The proposal below records the reasoning that preceded that implementation.

This is a reviewable plan. No new goal ontology, label generation, training or
checkpoint resumption was started for this comparison. Existing exports remain
unchanged. The only implemented correction is the ProcessScan visibility fix.

## Define coverage before collecting

Distinguish primary-choice coverage (Qwen selects a goal as best next choice),
feasible-goal coverage (a goal is a defensible alternative), and execution
coverage (the worker can achieve the stated success condition). Eight names
appearing in JSON does not establish all three. Multiple goals can legitimately
be feasible in a state; forcing one name to appear more often is not a solution.

Keep a single primary goal if required by the existing loss, and optionally
record a separately validated feasible-goal set for audit. Using that set for
training would be a further explicit loss/framework change, not a fabricated
teacher probability distribution.

## Required changes for the scarce goals

| Goal | Observable decision case to collect | Required alignment |
|---|---|---|
| DISCOVER_SUBNET | A real foothold with an untried or non-exhausted subnet-scan opportunity, before the scan | Record per-host/subnet scan-attempt and novelty history, and observed links, in both teacher and student inputs. Count actual newly discovered subnet structure if retaining that name. |
| PIVOT | A discovered reachable frontier in a subnet not yet entered/owned | Expose observed frontier age/ownership and known links. Distinguish crossing into a new subnet from ordinary local initial access. Define the associated success event. |
| CAPTURE_SENSITIVE_HOST | A known priority host with user access but no root | Explicitly decide whether already-observed host value can identify priority. If allowed, expose only what the observation actually revealed, with a known/unknown mask, to the teacher; students already have the value field. Require new root on an observed priority target, not any root or fictional post-root data capture. If values remain forbidden, use declared observable business roles and describe them as a proxy, or merge/rename the goal. |
| REDUCE_DETECTION | A currently risky target/action and a feasible lower-exposure route to novel progress | Use observed exposure rather than leaked exact thresholds. Measure safe novel progress/avoided exposure escalation with appropriate action/target context; do not require physically unavailable cooldown. Keep original environmental returns and anti-farming safeguards. |

ENUMERATE should credit newly observed OS facts as well as service/process
facts if its description continues to include OS enumeration. ESCALATE and
CAPTURE need an explicit priority convention to explain which primary label
applies to a known valuable user-access target. RECOVER remains contextual to
verified failures/stalled progress, with histories built from actual success
bits, not reward sign. Its eligibility and completion conditions should agree
between label validation and runtime selection.

These are semantic/input-contract changes. Record new versions and use the
same observations in TD and all matched controls. Do not resume old checkpoints
under new meanings or silently compare the result to an unchanged published
baseline. No private simulator target-value lookup or undiscovered topology is
allowed as a shortcut.

## Collection plan after the contract is approved

1. Reuse stored observations for case discovery, not automatically their labels.
   Remove leaked thresholds before presenting data to Qwen and regenerate
   affected labels. Preserve unknown history where it cannot be reconstructed.
2. Collect short, deliberately timed simulator rollouts from the four existing
   model checkpoints: post-foothold/pre-discovery; pre-entry to a frontier subnet;
   pre-root on an observed priority host; high-exposure/safer-alternative states;
   real failure/recovery states. Include successful and unsuccessful cases.
3. Use Dynamic, VarA and VarB with new training seeds and applicable difficulty
   stages. REDUCE need not appear in an IDS-disabled stage. Keep Bridge/Test and
   final evaluation seeds outside data acquisition.
4. Start with a bounded pilot of roughly 100–200 distinct decision states,
   diversified over independent episodes and the relevant conditions. This is
   a diagnostic budget, not a sufficiency guarantee. Qwen chooses goals and
   targets freely within the clarified ontology; reject infeasible outputs.
5. Check every desired goal has correct, learnable primary examples or clearly
   recorded feasible alternatives, with target/horizon validity and achievable
   completion events. Investigate any missing goal before scaling. If it never
   has a distinct observable role, merge it or honestly narrow the coverage claim.
6. Split once by canonical source episode/instance and deduplicate observations.
   Report per-goal counts, unique episodes, conditions, observed-success evidence
   and teacher-input equality in both train and held-out validation. Goal counts
   remain unequal. Do not count duplicates or oversampling as additional evidence.
7. Only after the pilot passes, freeze a successor dataset, run a short full-path
   check and obtain training authorization. More balanced counters alone cannot
   justify another multi-day run.

## What can be concluded now

The existing reviewed v3 is the best engineering starting point among audited
exports, subject to the newly discovered shared visibility defect. The older
history-capped set has broader label names but worse history/semantic alignment.
Neither is proven to produce higher returns. No existing export supports a
clean claim of complete eight-goal Qwen supervision.
