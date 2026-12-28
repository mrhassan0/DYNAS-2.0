# Source and reference audit

Audit date: November 9, 2026 (Asia/Dhaka).

## Numerical evidence and author corrections

Numerical source: `../td_vs_baseline_cap.pdf`, page 1, both tables. Baseline values were also cross-checked against the local DYNAS paper's Tables 8 and 6–7. The user explicitly revised the protocol and confirmed the capped identity of the second TD run during this revision:

1. “table 1 is ids off for bothecsese”: Table 1 is IDS off for both base and capped TD during training and evaluation. This author correction supersedes the supplied PDF's IDS-on evaluation annotation for the baseline. The original numerical cells are retained; no baseline was rerun in this task. The original DYNAS Table 8 is annotated IDS-on at evaluation, so independently verifying the corrected protocol still requires the author's underlying evaluation records.
2. “table 2 ids on curr on both cases”: Table 2 is IDS on with curriculum training on for both methods, followed by IDS-on evaluation.
3. In response to the explicit dataset-identity question, the user answered “Yes—use those Table 2 values as the capped TD run.” The source TD column with returns 272.14, 200.90, 132.86, and 89.08 is therefore identified as a second capped Qwen run. It is not the IDS-off checkpoint relabeled as IDS-on.

`results_cap.csv` records the 16 IDS-off student outcomes. `results_cap_defended.csv` records the 16 defended student outcomes. `results_pendhrl_baselines.csv` records both baseline regimes. `results_comparisons.csv` contains all 32 comparisons. The uncapped summary TD column stays excluded throughout.

Differences are recalculated from each pair, with cap minus base and 100 × (cap − base)/base. Table 2 baseline returns and lengths are rounded integers. Decimal arithmetic rounds raw differences to two places and percentages to one. No episode dispersion, significance, or multi-seed estimate is invented.

The first capped run is documented as 4,713 records; no curriculum; run y0qvgd5t; final reporting epoch 200; 163 evaluated episodes per scenario. Its baseline has 100 reported episodes per scenario. The second run's separate ID, checkpoint status, complete settings and episode count are not supplied; first-run metadata is not copied to it.

## Full framework figure

`figures/framework_full.pdf` is a byte-identical copy of `../Pen-DHRL-TD_qwen38_framework_bw.pdf`. It is included as Figure 1 at full text width. The earlier simplified TikZ figure is retained as an artifact but is no longer used by the paper.

The paper explains all three columns and their data/gradient paths: collection (45,000 states / 285,496 environment steps); labeling and validation (20,316 answers, 20,000 valid, 316 rejected); episode split and per-goal caps (4,713 train / 1,173 test); warm start, PPO, distillation and optional shaping. These values are explicitly attributed to the supplied diagram. They are not presented as independently audited dataset statistics.

The illustration says `qwen3.8:27b`; the result source says `qwen3.8`. No public-release mapping or model digest is inferred. The diagram's iterative stratification differs from the current checkout's seeded episode-hash split. Its optional shaping/curriculum branches are not automatically treated as active in every checkpoint. Its fifth Test scenario has no supplied performance row and no result is invented.

## Implementation sources reviewed for manuscript claims

- Root README and NASimEmu-agents README: predecessor scope, scenarios, metrics, training regimes, missing artifacts and experiments package.
- `NASimEmu-agents/nasim_problem/nasim_net_base_hrl.py`: inherited manager/worker, goal persistence, masks, stopping, goal-only gradient path, recurrent-state restoration.
- `NASimEmu-agents/main.py`, `rl.py`, `net.py`, configuration and graph modules: supervised warm start, balancing normalization, separate auxiliary optimizer steps, schedule, PPO replay, checkpoint ontology.
- Entire `NASimEmu-agents/llm_teacher/` interface: ontology, summaries, prompt, schema, client, validator, cascade, collection, writer/reader, audit, splitting, loss, shaping and potentials.
- `src/nasimemu/env.py`, environment, network, host-vector, observation, action and scenario-loader interfaces: observation boundary, simulator dynamics, scenario handling.
- Corporate scenario YAML family and variants: topology/parameter distinctions and vocabulary.
- Relevant tests: schema, validation, summarization, distillation, replay isolation, splitting, ontology and checkpoint handling. Test code was inspected for intended invariants; this paper-writing task did not rerun the repository's training experiments or claim a passing full test suite.
- The supplied DYNAS paper and methodology PDF: prior contribution boundary and identification of older versus retained experiments.

Repository inventory is saved in `repository_inventory.txt`. Third-party dependencies, binary checkpoints, and deployment scripts are not independent evidence for the CAP outcomes. Review was centered on the research implementation and its interfaces; no claim is made that every third-party line was manually audited.

## Primary-source reference checks

| Key | Verified record | Check |
|---|---|---|
| dynas | https://arxiv.org/abs/2610.40214 | Title/authors/date; local supplied PDF also read. Cited as preprint, no unverified proceedings DOI invented. |
| schwartz | https://arxiv.org/abs/1905.05965 | Title/authors/year and simulator/RL scope. |
| nasimemu | https://link.springer.com/chapter/10.1007/978-3-031-54129-2_35 | Publisher confirms authors, 2024 publication, pp. 589–608, shared simulation/emulation interface. |
| pengym | https://github.com/blocksek/pengym | Author-maintained source confirms Computers & Security 148 (2025), 104140 and DOI. Publisher DOI also found: https://doi.org/10.1016/j.cose.2024.104140 . |
| expert | https://www.sciencedirect.com/science/article/abs/pii/S0167404823002687 | Publisher search record confirms title, journal 132 (2023), 103358, DOI and expert-prior/hierarchy scope. Full publisher page returned 403; no claims about unaccessed experimental details. |
| feudal | https://proceedings.mlr.press/v70/vezhnevets17a.html | Official proceedings title/authors/pages/year; manager–worker decomposition. |
| hinton | https://arxiv.org/abs/1503.02531 | Author preprint and metadata; no claim that this implementation has soft teacher distributions. |
| rusu | https://arxiv.org/abs/1511.06295 | Author preprint, original 2015 submission; cited as preprint rather than inventing proceedings metadata. |
| czarnecki | https://proceedings.mlr.press/v89/czarnecki19a.html | Official proceedings title/authors/pages/year. |
| dagger | https://proceedings.mlr.press/v15/ross11a.html | Official proceedings title/authors/pages/year; distribution-shift motivation. |
| ellm | https://proceedings.mlr.press/v202/du23f.html | Official proceedings title/authors/pages/year; LM-suggested exploration goals. |
| pentestgpt | https://www.usenix.org/conference/usenixsecurity24/presentation/deng | Corrected old bibliography to published 2024 USENIX title, venue and pp. 847–864. |
| ppo | https://arxiv.org/abs/1707.06347 | Author preprint and objective scope. |

The existing extension_paper/references.bib was not copied wholesale: it contains explicitly unverified entries and an older PentestGPT citation. DynPen was not included because this audit did not retrieve a sufficient primary record for a substantive comparison.

## Outstanding research limitations

No raw capped checkpoints, datasets, model digest, complete run configurations, episode traces, uncertainty estimates or completed ablation outcomes are present. Protocol labels now follow the author corrections recorded above; the original files have not been edited. The paper describes this openly. The model label qwen3.8 is retained verbatim as a local experiment identifier; no mapping to Qwen3-8B, a 3.8B model, or any public release is asserted.
