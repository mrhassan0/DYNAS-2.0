"""Build both comparison tables from source transcriptions using Decimal."""
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent
with (ROOT / "results_cap.csv").open() as f:
    cap = {r["scenario"]: r for r in csv.DictReader(f)}
with (ROOT / "results_cap_defended.csv").open() as f:
    cap_defended = {r["scenario"]: r for r in csv.DictReader(f)}
with (ROOT / "results_pendhrl_baselines.csv").open() as f:
    baselines = list(csv.DictReader(f))
metrics = [("reward_per_step", "Reward/step $\\uparrow$"),
           ("episode_return", "Episode return $\\uparrow$"),
           ("episode_length", "Episode length $\\downarrow$"),
           ("captured_hosts", "Captured hosts $\\uparrow$")]
records = []
for index, regime in enumerate(("ids_off_training", "curriculum"), start=1):
    if index == 1:
        caption = ("Pen-DHRL base versus Pen-DHRL-TD cap, using the Pen-DHRL baseline from Table 1 of the supplied CAP report (DYNAS Table 8). "
                   "IDS is off for both methods during training and evaluation. "
                   "The cap run has no curriculum. Differences are descriptive single-checkpoint comparisons.")
    else:
        caption = ("Pen-DHRL base versus the defended Pen-DHRL-TD cap run, from Table 2 of the supplied CAP report (base: DYNAS Tables 6--7). "
                   "Both methods use IDS-on training with the three-stage curriculum and IDS-on evaluation. "
                   "This is a separate capped TD run from Table 1. Base returns and lengths are published as rounded integers.")
    lines = [r"\begin{table*}[t]", "\\caption{" + caption + "}",
             "\\label{tab:comparison" + str(index) + "}", r"\centering\small",
             r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Scenario & Metric & Pen-DHRL base & Pen-DHRL-TD cap & $\Delta$ (cap $-$ base) & $\Delta\%$\\",
             r"\midrule"]
    for j, baseline in enumerate(r for r in baselines if r["regime"] == regime):
        scenario = baseline["scenario"]
        student = (cap if index == 1 else cap_defended)[scenario]
        if j:
            lines.append(r"\addlinespace[2pt]")
        for k, (metric, label) in enumerate(metrics):
            c, b = Decimal(student[metric]), Decimal(baseline[metric])
            delta = (c - b).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            pct = ((c - b) / b * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
            ds, ps = f"{delta:+.2f}", f"{pct:+.1f}"
            lines.append(f"{scenario if k == 0 else ''} & {label} & {baseline[metric]} & {student[metric]} & ${ds}$ & ${ps}$\\\\")
            records.append(dict(table=index, scenario=scenario, metric=metric, baseline=str(b), cap=str(c), delta=str(delta), percent=str(pct)))
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
              r"\begin{minipage}{0.96\textwidth}\footnotesize",
              (r"Base: 100 reported episodes per scenario; cap: 163. " if index == 1 else r"The supplied Table 2 does not separately state the defended cap run's episode count or run identifier. ") +
              r"$\Delta\%=100(\mathrm{cap}-\mathrm{base})/\mathrm{base}$. Positive $\Delta$ means numerically larger; for length, negative is shorter. No significance test is available.",
              r"\end{minipage}", r"\end{table*}"]
    (ROOT / f"comparison_table_{index}.tex").write_text("\n".join(lines) + "\n")
with (ROOT / "results_comparisons.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)
print("Generated Tables 1–2: 32 cap-minus-base differences from source values.")
