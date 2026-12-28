# TD four-model comparison

Suite status: **complete**.

Primary outcome: original environment episode return. All four metrics are reported; shorter episodes alone do not establish improvement.

Intervals below are paired episode bootstrap intervals conditional on each trained checkpoint. They do not measure variability across training seeds or establish that TD wins generally.

| Model | Training seed | Control | Checkpoint | Scenario | TD return | Control return | Difference | Episode CI |
|---|---:|---|---|---|---:|---:|---:|---|
| pendhrl | 1 | baseline | best | dynamic | -0.10 | -0.10 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | goalonly | best | dynamic | -0.10 | -0.10 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | best | dynamic_bridge | -0.15 | -0.15 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | goalonly | best | dynamic_bridge | -0.15 | -0.15 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | best | dynamic_varA | -0.20 | -0.20 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | goalonly | best | dynamic_varA | -0.20 | -0.20 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | best | dynamic_varB | -0.20 | -0.20 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | goalonly | best | dynamic_varB | -0.20 | -0.20 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | best | dynamic_test | -0.20 | -0.20 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | goalonly | best | dynamic_test | -0.20 | -0.20 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | final | dynamic | -0.10 | -0.10 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | goalonly | final | dynamic | -0.10 | -0.10 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | final | dynamic_bridge | -0.15 | -0.15 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | goalonly | final | dynamic_bridge | -0.15 | -0.15 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | final | dynamic_varA | -0.20 | -0.20 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | goalonly | final | dynamic_varA | -0.20 | -0.20 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | final | dynamic_varB | -0.20 | -0.20 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | goalonly | final | dynamic_varB | -0.20 | -0.20 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | baseline | final | dynamic_test | -0.20 | -0.20 | +0.00 | [0.00, 0.00] |
| pendhrl | 1 | goalonly | final | dynamic_test | -0.20 | -0.20 | +0.00 | [0.00, 0.00] |
| gnn | 1 | baseline | best | dynamic | 0.00 | -1.00 | +1.00 | [1.00, 1.00] |
| gnn | 1 | baseline | best | dynamic_bridge | 0.00 | -1.15 | +1.15 | [1.15, 1.15] |
| gnn | 1 | baseline | best | dynamic_varA | 0.00 | -1.30 | +1.30 | [1.30, 1.30] |
| gnn | 1 | baseline | best | dynamic_varB | 0.00 | -1.30 | +1.30 | [1.30, 1.30] |
| gnn | 1 | baseline | best | dynamic_test | 0.00 | -1.30 | +1.30 | [1.30, 1.30] |
| gnn | 1 | baseline | final | dynamic | 0.00 | -1.00 | +1.00 | [1.00, 1.00] |
| gnn | 1 | baseline | final | dynamic_bridge | 0.00 | -1.15 | +1.15 | [1.15, 1.15] |
| gnn | 1 | baseline | final | dynamic_varA | 0.00 | -1.30 | +1.30 | [1.30, 1.30] |
| gnn | 1 | baseline | final | dynamic_varB | 0.00 | -1.30 | +1.30 | [1.30, 1.30] |
| gnn | 1 | baseline | final | dynamic_test | 0.00 | -1.30 | +1.30 | [1.30, 1.30] |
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

PendHRL TD vs goalonly isolates the teacher treatment. TD vs baseline compares the whole semantic package. Flat TD vs baseline differs by offline teacher supervision. All arms use the same frozen source and predefined settings within each architecture.

Full per-episode records, goal occupancy/success counts, configuration, both teacher input hashes and source hashes are retained with the suite.
