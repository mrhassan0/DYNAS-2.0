# TD four-model comparison

Suite status: **complete**.

Primary outcome: original environment episode return. All four metrics are reported; shorter episodes alone do not establish improvement.

Intervals below are paired episode bootstrap intervals conditional on each trained checkpoint. They do not measure variability across training seeds or establish that TD wins generally.

| Model | Training seed | Control | Checkpoint | Scenario | TD return | Control return | Difference | Episode CI |
|---|---:|---|---|---|---:|---:|---:|---|
| pendhrl | 1 | baseline | best | dynamic | -0.95 | -0.95 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | goalonly | best | dynamic | -0.95 | -0.95 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | best | dynamic_bridge | -1.15 | -1.15 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | goalonly | best | dynamic_bridge | -1.15 | -1.15 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | best | dynamic_varA | -1.25 | -1.20 | -0.05 | [-0.10, 0.00] |
| pendhrl | 1 | goalonly | best | dynamic_varA | -1.25 | -1.25 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | best | dynamic_varB | -1.00 | -1.10 | +0.10 | [0.10, 0.10] |
| pendhrl | 1 | goalonly | best | dynamic_varB | -1.00 | -1.00 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | best | dynamic_test | -1.40 | -1.40 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | goalonly | best | dynamic_test | -1.40 | -1.40 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | final | dynamic | -0.95 | -0.95 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | goalonly | final | dynamic | -0.95 | -0.95 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | final | dynamic_bridge | -1.15 | -1.15 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | goalonly | final | dynamic_bridge | -1.15 | -1.15 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | final | dynamic_varA | -1.25 | -1.20 | -0.05 | [-0.10, 0.00] |
| pendhrl | 1 | goalonly | final | dynamic_varA | -1.25 | -1.25 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | final | dynamic_varB | -1.00 | -1.10 | +0.10 | [0.10, 0.10] |
| pendhrl | 1 | goalonly | final | dynamic_varB | -1.00 | -1.00 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | final | dynamic_test | -1.40 | -1.40 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | goalonly | final | dynamic_test | -1.40 | -1.40 | +0.00 | [0.00, 0.00] |
| gnn | 1 | baseline | best | dynamic | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| gnn | 1 | baseline | best | dynamic_bridge | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| gnn | 1 | baseline | best | dynamic_varA | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| gnn | 1 | baseline | best | dynamic_varB | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| gnn | 1 | baseline | best | dynamic_test | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| gnn | 1 | baseline | final | dynamic | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| gnn | 1 | baseline | final | dynamic_bridge | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| gnn | 1 | baseline | final | dynamic_varA | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| gnn | 1 | baseline | final | dynamic_varB | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| gnn | 1 | baseline | final | dynamic_test | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| invariant | 1 | baseline | best | dynamic | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| invariant | 1 | baseline | best | dynamic_bridge | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| invariant | 1 | baseline | best | dynamic_varA | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| invariant | 1 | baseline | best | dynamic_varB | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| invariant | 1 | baseline | best | dynamic_test | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| invariant | 1 | baseline | final | dynamic | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| invariant | 1 | baseline | final | dynamic_bridge | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| invariant | 1 | baseline | final | dynamic_varA | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| invariant | 1 | baseline | final | dynamic_varB | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| invariant | 1 | baseline | final | dynamic_test | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| attention | 1 | baseline | best | dynamic | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| attention | 1 | baseline | best | dynamic_bridge | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| attention | 1 | baseline | best | dynamic_varA | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| attention | 1 | baseline | best | dynamic_varB | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| attention | 1 | baseline | best | dynamic_test | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| attention | 1 | baseline | final | dynamic | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| attention | 1 | baseline | final | dynamic_bridge | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| attention | 1 | baseline | final | dynamic_varA | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| attention | 1 | baseline | final | dynamic_varB | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |
| attention | 1 | baseline | final | dynamic_test | 0.00 | 0.00 | +0.00 | [0.00, 0.00] |

## All-model comparison

Equal-weight means across all five scenarios, sorted by environmental return within each training seed/checkpoint. Reward per step first pools reward and steps within each scenario. These descriptive rankings are not causal comparisons across architectures.

| Training seed | Checkpoint | Model | Arm | Return | Captures | Length | Reward/step |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | best | gnn | td | 0.00 | 0.00 | 1.00 | 0.000 |
| 1 | best | gnn | baseline | 0.00 | 0.00 | 1.00 | 0.000 |
| 1 | best | invariant | td | 0.00 | 0.00 | 1.00 | 0.000 |
| 1 | best | invariant | baseline | 0.00 | 0.00 | 1.00 | 0.000 |
| 1 | best | attention | td | 0.00 | 0.00 | 1.00 | 0.000 |
| 1 | best | attention | baseline | 0.00 | 0.00 | 1.00 | 0.000 |
| 1 | best | pendhrl | td | -1.15 | 0.00 | 8.00 | -0.144 |
| 1 | best | pendhrl | goalonly | -1.15 | 0.00 | 8.00 | -0.144 |
| 1 | best | pendhrl | baseline | -1.16 | 0.00 | 8.00 | -0.145 |
| 1 | final | gnn | td | 0.00 | 0.00 | 1.00 | 0.000 |
| 1 | final | gnn | baseline | 0.00 | 0.00 | 1.00 | 0.000 |
| 1 | final | invariant | td | 0.00 | 0.00 | 1.00 | 0.000 |
| 1 | final | invariant | baseline | 0.00 | 0.00 | 1.00 | 0.000 |
| 1 | final | attention | td | 0.00 | 0.00 | 1.00 | 0.000 |
| 1 | final | attention | baseline | 0.00 | 0.00 | 1.00 | 0.000 |
| 1 | final | pendhrl | td | -1.15 | 0.00 | 8.00 | -0.144 |
| 1 | final | pendhrl | goalonly | -1.15 | 0.00 | 8.00 | -0.144 |
| 1 | final | pendhrl | baseline | -1.16 | 0.00 | 8.00 | -0.145 |

PendHRL TD vs goalonly isolates the teacher treatment. TD vs baseline compares the whole semantic package. Flat TD vs baseline differs by offline teacher supervision. All arms use the same frozen source and predefined settings within each architecture.

Full per-episode records, goal occupancy/success counts, configuration, both teacher input hashes and source hashes are retained with the suite.
