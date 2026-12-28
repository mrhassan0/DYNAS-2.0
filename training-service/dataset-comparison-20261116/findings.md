# Dataset comparison and the route to genuine eight-goal coverage

Audit date: 16 November 2026. Training remains stopped. Thirteen stored dataset
versions were read without altering their labels or paired state files.
`comparison.json`, `comparison.md` and `goal_counts.csv` contain the complete
counts and structural checks. This audit does not establish which dataset
produces the best reinforcement-learning return.

## Which existing dataset is best?

**None is perfect or supplies all eight Qwen goal classes.**

| Candidate | Train / validation | Goal classes | Useful property | Important limitation |
|---|---:|---:|---|---|
| Qwen history, full | 16,003 / 3,997 | 7/8 | Broadest existing Qwen label set | Only six training DISCOVER labels, no REDUCE; private/noisy history; RECOVER dominates |
| Qwen history, capped | 4,713 / 1,173 | 7/8 | Best existing reference for rare goal labels | History is unavailable to the current offline student; some history success flags are wrong |
| Qwen no-history, capped | 4,242 / 1,051 | 6/8 | More DISCOVER examples and no private action sequence | No RECOVER or REDUCE; no compact episode context |
| Reviewed aligned v3 | 9,683 / 2,411 | 5/8 | Strongest explicit shared-context and previous-action contract | No DISCOVER/CAPTURE/REDUCE; only ten training PIVOT labels; observation visibility bug affects its source data |
| Heuristic robust | 4,800 / 1,200 | 4/8 | Includes 1,200 training REDUCE labels | Recorded teacher is heuristic-v1, not Qwen; cannot establish an LLM-teacher result |

The reviewed v3 is the **engineering foundation**, not a demonstrated overall
winner. The old capped history set is a **source of candidate situations and
labels to inspect**, not clean material to append directly. All Qwen datasets
together cover seven classes; none contains REDUCE. The heuristic datasets add
that eighth name, but merging them would produce a mixed-teacher dataset.

All thirteen paired datasets were readable and had matching label/state counts
and finite graph layouts in this audit. Several older heuristic sets contain
identical observations across their episode splits. Independent episodes can
naturally share initial observations, so this is not by itself proof of episode
leakage; it does limit claims of strict held-out input novelty. The Qwen split
sets and aligned exports had no observed episode or base-graph overlap within
their own splits.

## Why broader label counts do not prove better supervision

1. **The old history can misdescribe successful actions.** In the history-capped
   set, 2,650 of 3,557 records triggered by first compromise after an Exploit
   nevertheless mark the last action as unsuccessful. Another 145 of 353
   privilege-change/PrivilegeEscalation records do so. This is consistent with
   the old collector treating positive reward as action success: a successful
   non-rewarding action can still incur a cost. See `semantic_audit.json`.
2. **Many old CAPTURE rationales describe a different task.** 402 of 603 CAPTURE
   records in the history-capped export mention already-achieved/finalization
   language. Examples describe capturing data after a host is already root.
   The current action space has no separate post-root exfiltration/capture
   operation, and goal success counts new root access. These labels need semantic
   review; their presence is not proof of usable coverage. All 603 omit the
   structured target_host field.
3. **Current teacher input omits a potentially useful observable priority cue.**
   Among the original aligned v2 accepted training examples, 3,980 have at least
   one user-access host with positive value in the stored student observation.
   Most of those labels are ESCALATE. `State.get_observation` exposes the value
   after a successful exploit, including user access; the teacher summary
   deliberately excludes values. A versioned policy decision could allow only
   this already-observed value, with a known/unknown mask. Reading hidden
   simulator host values would remain prohibited. See `priority_opportunities.json`.
4. **REDUCE's completion rule does not match its intended behavior.** Only 7 of
   13,620 adjacent sampled observation pairs in the fresh pool show a decrease
   in total observed detection. These are sampled, not necessarily consecutive
   environment steps, so the count is descriptive. Avoiding a risky target can
   be useful without reducing the stale accumulated total.

## Additional observation bug found and fixed in the working code

`HostVector._process_idx_slice()` extended to state_size, including the IDS
columns that follow the process bits. Consequently ProcessScan revealed the
supposedly hidden detection threshold. This was reproduced in a real simulator
rollout, despite `HostVector.observe()` documenting that threshold as hidden.

The reviewed dataset contains 1,981 valid records with some positive threshold;
1,486 are fresh-history records and 495 are legacy-history records. Both student
and teacher received the exposed field. This is a shared observation-visibility
defect, not an additional teacher-only information channel. Its structural
checks passed because the arrays were well-formed and the inputs agreed.

The working slice now ends after num_processes. Public detection level and
monitoring multiplier remain observable; the threshold remains private in
partially observable ProcessScan results. Existing frozen source, datasets,
checkpoints and stopped services were not modified. Two new regression cases
cover direct observation and a complete ProcessScan; the available suite passed
203 tests with one skipped. Fifteen other files depend on the absent experiments
package and were excluded.

A clean new dataset must be collected or relabeled against the corrected
visibility contract. Simply masking the saved threshold and retaining the old
labels would not establish that Qwen made the same decision without it.

## Why REDUCE cannot be fixed by requesting more labels alone

The implemented target-host update is `new_level = decay * (old_level + increase)`.
A decrease requires `old_level > decay*increase/(1-decay)`. In the full stage,
a successful exploit's configured increase is 0.05 and decay is 0.98: the level
would need to exceed 2.45 before that action lowers it. Normal alert thresholds
are 0.65–0.88. Even OS/ProcessScan's increase of 0.018 requires a level above
0.882 before monitoring multipliers. Thus normal safe activity does not give
the current goal a useful pre-alert decrease signal. SubnetScan returns through
a separate network branch before the IDS update; it is not a cooldown action.
The policy has no independent Wait/Cooldown action.

Useful risk management and declining total detection are different objectives
under these dynamics. Align the goal's measurable completion with its intended
lower-risk progress, or explicitly change the environment/action contract.

## Do not merge old and new splits directly

After removing the deliberate legacy: prefix when matching episode identities,
122 older history-capped **training** episodes also occur in the reviewed
**validation** split; the reverse intersection contains 121 episodes. The
no-history-capped pair has 117 and 119 respectively. This is not leakage within
either existing export. It is a leakage risk if their independently assigned
splits are concatenated. See `merge_split_risks.json`.

Any combined successor needs one canonical identity system and a fresh split
grouped by original scenario instance/episode, with observation deduplication.
When preserving the current held-out validation set, exclude all overlapping
source episodes from new training additions.

## Recommended route

Use the aligned pipeline as the base, resolve the missing goal meanings and
visible cues first, then collect a small targeted pilot. The concrete proposed
contract and collection cases are in `full_coverage_spec.md`. Do not generate
another large random dataset or copy old labels merely to fill eight counters.

The motivation for collecting learner-induced situations is consistent with
[DAgger](https://proceedings.mlr.press/v15/ross11a.html), but the current offline
Qwen pipeline is not a full DAgger implementation and inherits no expert-policy
guarantee. The need to connect manager goals to worker behavior is illustrated
by [FeUdal Networks](https://proceedings.mlr.press/v70/vezhnevets17a.html); the
proposed semantic contract is repository-specific, not that paper's algorithm.
