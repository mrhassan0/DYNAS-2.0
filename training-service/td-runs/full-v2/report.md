# TD four-model comparison

Suite status: **prepared**.

Primary outcome: original environment episode return. All four metrics are reported; shorter episodes alone do not establish improvement.

Intervals below are paired episode bootstrap intervals conditional on each trained checkpoint. They do not measure variability across training seeds or establish that TD wins generally.

| Model | Training seed | Control | Checkpoint | Scenario | TD return | Control return | Difference | Episode CI |
|---|---:|---|---|---|---:|---:|---:|---|

No completed TD/control pair yet. No performance conclusion is available.

## All-model comparison

Equal-weight means across all five scenarios, sorted by environmental return within each training seed/checkpoint. Reward per step first pools reward and steps within each scenario. These descriptive rankings are not causal comparisons across architectures.

| Training seed | Checkpoint | Model | Arm | Return | Captures | Length | Reward/step |
|---:|---|---|---|---:|---:|---:|---:|

PendHRL TD vs goalonly isolates the teacher treatment. TD vs baseline compares the whole semantic package. Flat TD vs baseline differs by offline teacher supervision. All arms use the same frozen source and predefined settings within each architecture.

Full per-episode records, goal occupancy/success counts, configuration, both teacher input hashes and source hashes are retained with the suite.
