# Capped-teacher paper

Open `paper.pdf`. The manuscript is eight pages including references, using the official ACM `acmart` class with `sigconf` two-column layout. Anonymous authors are placeholders because authorship for this new manuscript was not supplied.

## Files

- `paper.tex`: editable manuscript.
- `references.bib`: 13 references checked against primary publication records or author-maintained sources.
- `figures/framework_full.pdf`: unchanged copy of the supplied full framework PDF, embedded in the paper.
- `figures/framework.tikz` and `framework.pdf`: retained earlier simplified diagram sources; these are not used in the revised paper.
- `results_cap.csv`: IDS-off capped-run transcription.
- `results_cap_defended.csv`: IDS-on/curriculum-on capped-run transcription, confirmed by the author.
- `results_pendhrl_baselines.csv`: the two Pen-DHRL baseline regimes.
- `results_comparisons.csv`: all 32 raw and percentage differences.
- `comparison_table_1.tex` and `comparison_table_2.tex`: generated comparison tables.
- `SOURCE_AUDIT.md`: evidence, reference verification, and limitations.
- `build.sh`: compile manuscript and figure, then check page count, outcome inclusion/exclusion, citations, and overflow.

Build with `bash build.sh` from this directory. Requires pdfLaTeX, BibTeX, Python 3, Poppler tools, TikZ, and the dependencies of `acmart`. The official class and bibliography style are bundled from CTAN (retrieved November 9, 2026), with upstream licensing in `ACM_TEMPLATE_README.txt`.

This machine lacks Libertine, Inconsolata, and NewTX Math. The unmodified ACM class uses its built-in fallback fonts and emits font warnings; the PDF has the actual ACM sigconf layout. Install the ACM-recommended fonts before a venue submission and rebuild, checking the page count again. No margin or body-font-size reductions were used to meet the page limit.

## Confirmed comparison protocols

The revised paper compares Pen-DHRL base with Pen-DHRL-TD cap in both tables:

- Table 1: IDS off for both methods in training and evaluation, following the author's explicit correction to the supplied comparison PDF. Capped TD uses run y0qvgd5t, final reporting epoch 200, no curriculum, 4,713 records, and 163 evaluated episodes per scenario. The base column reports 100 episodes per scenario.
- Table 2: IDS on and the training curriculum on for both methods, with IDS-on evaluation. The author explicitly confirmed that the source PDF's TD column (returns 272.14, 200.90, 132.86, 89.08) also belongs to a capped Qwen dataset run. This is a separate student from Table 1. Its run ID and separate episode count are not supplied.

The uncapped summary TD run remains excluded throughout. All differences are recomputed as cap minus base and percentage change relative to base; no source deltas from a different comparison are reused. Table 2 baseline returns and lengths are rounded published integers.

The full source framework is embedded unchanged. Its collection counts, split description, model tag, and optional branches are explained as supplied pipeline documentation. The paper distinguishes those annotations from checkpoint-specific evidence and identifies the split-utility discrepancy.

The paper has a distinct question and original wording with the supplied framework figure while explicitly citing inherited DYNAS components. This is not a guarantee of global novelty or an automated plagiarism clearance. Missing raw data, complete run manifests, and repeated training prevent treating the comparisons as a causal evaluation.

Existing code files, including the user's edits to dataset_reader.py and dataset_writer.py, were not modified.
