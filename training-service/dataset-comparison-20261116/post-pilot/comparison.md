# Teacher dataset comparison

Counts and structural checks do not establish optimal labels or RL performance. Model names are recorded provenance, not independently verified generation logs for older artifacts.

| Dataset | Recorded teacher | Valid total | Train | Validation | Primary classes overall | Feasible classes overall | Private history | Compact context | Base graph overlap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llm_teacher_balanced | heuristic-v1 | 4400 | 3200 | 1200 | 4 | not recorded | 4130 | 0 | 28 |
| llm_teacher_dataset | heuristic-v1 | 2000 | 1426 | 574 | 4 | not recorded | 1962 | 0 | 1 |
| llm_teacher_pool_pilot | heuristic-v1 | 18818 | 15054 | 3764 | 4 | not recorded | 17512 | 0 | 144 |
| llm_teacher_qwen38_aligned_v2 | qwen3.8:27b | 12000 | 9589 | 2411 | 5 | not recorded | 0 | 12000 | 0 |
| llm_teacher_qwen38_aligned_v3_reviewed | qwen3.8:27b | 12094 | 9683 | 2411 | 5 | not recorded | 0 | 12094 | 0 |
| llm_teacher_qwen38_coverage_v4_pilot | qwen3.8:27b | 192 | 128 | 64 | 5 | 8 | 0 | 192 | 0 |
| llm_teacher_qwen38_hist | qwen3.8:27b | 20000 | 16003 | 3997 | 7 | not recorded | 19485 | 0 | 0 |
| llm_teacher_qwen38_hist_capped | qwen3.8:27b | 5886 | 4713 | 1173 | 7 | not recorded | 5371 | 0 | 0 |
| llm_teacher_qwen38_hist_raw | qwen3.8:27b | 20000 | 0 | 0 | 7 | not recorded | 19485 | 0 | 0 |
| llm_teacher_qwen38_nohist | qwen3.8:27b | 20000 | 16008 | 3992 | 6 | not recorded | 0 | 0 | 0 |
| llm_teacher_qwen38_nohist_capped | qwen3.8:27b | 5293 | 4242 | 1051 | 6 | not recorded | 0 | 0 | 0 |
| llm_teacher_qwen38_nohist_raw | qwen3.8:27b | 20000 | 0 | 0 | 6 | not recorded | 0 | 0 | 0 |
| llm_teacher_qwen38_raw | qwen3.8:27b | 79 | 0 | 0 | 5 | not recorded | 0 | 0 | 0 |
| llm_teacher_robust | heuristic-v1 | 6000 | 4800 | 1200 | 4 | not recorded | 5270 | 0 | 0 |

## Training-label counts

| Dataset | DISCOVER_SUBNET | ENUMERATE_HOST | GAIN_INITIAL_ACCESS | ESCALATE_PRIVILEGE | PIVOT | CAPTURE_SENSITIVE_HOST | REDUCE_DETECTION | RECOVER_OR_REPLAN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llm_teacher_balanced | 0 | 800 | 800 | 800 | 0 | 0 | 800 | 0 |
| llm_teacher_dataset | 0 | 95 | 55 | 741 | 0 | 0 | 535 | 0 |
| llm_teacher_pool_pilot | 0 | 4725 | 1221 | 5755 | 0 | 0 | 3353 | 0 |
| llm_teacher_qwen38_aligned_v2 | 0 | 1350 | 2267 | 5121 | 10 | 0 | 0 | 841 |
| llm_teacher_qwen38_aligned_v3_reviewed | 0 | 1367 | 2273 | 5178 | 10 | 0 | 0 | 855 |
| llm_teacher_qwen38_coverage_v4_pilot | 0 | 1 | 19 | 54 | 11 | 43 | 0 | 0 |
| llm_teacher_qwen38_hist | 6 | 669 | 1041 | 3685 | 116 | 481 | 0 | 10005 |
| llm_teacher_qwen38_hist_capped | 6 | 669 | 1041 | 1200 | 116 | 481 | 0 | 1200 |
| llm_teacher_qwen38_hist_raw | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| llm_teacher_qwen38_nohist | 164 | 1594 | 1127 | 12572 | 31 | 520 | 0 | 0 |
| llm_teacher_qwen38_nohist_capped | 164 | 1200 | 1127 | 1200 | 31 | 520 | 0 | 0 |
| llm_teacher_qwen38_nohist_raw | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| llm_teacher_qwen38_raw | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| llm_teacher_robust | 0 | 1200 | 1200 | 1200 | 0 | 0 | 1200 | 0 |

Raw exports without train/validation assignments are unsplit, not empty. Feasible-set membership is separate from primary-label coverage. Full schema/precondition diagnostics, scenario/stage coverage, and example rationales are in comparison.json. Some diagnostics identify questionable semantics, not conclusively invalid labels.
