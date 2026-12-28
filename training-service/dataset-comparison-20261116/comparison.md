# Teacher dataset comparison

Counts and structural checks do not establish optimal labels or RL performance. Model names are recorded provenance, not independently verified generation logs for older artifacts.

| Dataset | Recorded teacher | Train | Validation | Goal classes, train/test | Private history | Compact context | Base graph overlap |
|---|---|---:|---:|---|---:|---:|---:|
| llm_teacher_balanced | heuristic-v1 | 3200 | 1200 | 4/4 | 4130 | 0 | 28 |
| llm_teacher_dataset | heuristic-v1 | 1426 | 574 | 4/4 | 1962 | 0 | 1 |
| llm_teacher_pool_pilot | heuristic-v1 | 15054 | 3764 | 4/4 | 17512 | 0 | 144 |
| llm_teacher_qwen38_aligned_v2 | qwen3.8:27b | 9589 | 2411 | 5/5 | 0 | 12000 | 0 |
| llm_teacher_qwen38_aligned_v3_reviewed | qwen3.8:27b | 9683 | 2411 | 5/5 | 0 | 12094 | 0 |
| llm_teacher_qwen38_hist | qwen3.8:27b | 16003 | 3997 | 7/7 | 19485 | 0 | 0 |
| llm_teacher_qwen38_hist_capped | qwen3.8:27b | 4713 | 1173 | 7/7 | 5371 | 0 | 0 |
| llm_teacher_qwen38_hist_raw | qwen3.8:27b | 0 | 0 | 0/0 | 19485 | 0 | 0 |
| llm_teacher_qwen38_nohist | qwen3.8:27b | 16008 | 3992 | 6/6 | 0 | 0 | 0 |
| llm_teacher_qwen38_nohist_capped | qwen3.8:27b | 4242 | 1051 | 6/6 | 0 | 0 | 0 |
| llm_teacher_qwen38_nohist_raw | qwen3.8:27b | 0 | 0 | 0/0 | 0 | 0 | 0 |
| llm_teacher_qwen38_raw | qwen3.8:27b | 0 | 0 | 0/0 | 0 | 0 | 0 |
| llm_teacher_robust | heuristic-v1 | 4800 | 1200 | 4/4 | 5270 | 0 | 0 |

## Training-label counts

| Dataset | DISCOVER_SUBNET | ENUMERATE_HOST | GAIN_INITIAL_ACCESS | ESCALATE_PRIVILEGE | PIVOT | CAPTURE_SENSITIVE_HOST | REDUCE_DETECTION | RECOVER_OR_REPLAN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llm_teacher_balanced | 0 | 800 | 800 | 800 | 0 | 0 | 800 | 0 |
| llm_teacher_dataset | 0 | 95 | 55 | 741 | 0 | 0 | 535 | 0 |
| llm_teacher_pool_pilot | 0 | 4725 | 1221 | 5755 | 0 | 0 | 3353 | 0 |
| llm_teacher_qwen38_aligned_v2 | 0 | 1350 | 2267 | 5121 | 10 | 0 | 0 | 841 |
| llm_teacher_qwen38_aligned_v3_reviewed | 0 | 1367 | 2273 | 5178 | 10 | 0 | 0 | 855 |
| llm_teacher_qwen38_hist | 6 | 669 | 1041 | 3685 | 116 | 481 | 0 | 10005 |
| llm_teacher_qwen38_hist_capped | 6 | 669 | 1041 | 1200 | 116 | 481 | 0 | 1200 |
| llm_teacher_qwen38_hist_raw | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| llm_teacher_qwen38_nohist | 164 | 1594 | 1127 | 12572 | 31 | 520 | 0 | 0 |
| llm_teacher_qwen38_nohist_capped | 164 | 1200 | 1127 | 1200 | 31 | 520 | 0 | 0 |
| llm_teacher_qwen38_nohist_raw | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| llm_teacher_qwen38_raw | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| llm_teacher_robust | 0 | 1200 | 1200 | 1200 | 0 | 0 | 1200 | 0 |

Full schema/precondition diagnostics, scenario/stage coverage, and example rationales are in comparison.json. Some diagnostics identify questionable semantics, not conclusively invalid labels.
