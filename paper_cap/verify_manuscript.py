"""Check both capped comparisons, arithmetic, original figure, and page limit."""
import csv
import hashlib
import re
import subprocess
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent
info = subprocess.check_output(["pdfinfo", str(ROOT / "paper.pdf")], text=True)
pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
assert 6 <= pages <= 8, f"Paper has {pages} pages; expected 6–8 including references"
tex = (ROOT / "paper.tex").read_text()
pdf_text = subprocess.check_output(["pdftotext", "-layout", str(ROOT / "paper.pdf"), "-"], text=True)
normalized = pdf_text.replace("−", "-")
with (ROOT / "results_comparisons.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 32
for row in rows:
    base, cap = Decimal(row["baseline"]), Decimal(row["cap"])
    delta = (cap - base).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    percent = (100 * (cap - base) / base).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    assert delta == Decimal(row["delta"]) and percent == Decimal(row["percent"])
    numbers = [row["baseline"], row["cap"], f"{delta:+.2f}", f"{percent:+.1f}"]
    pattern = r"\s+".join(map(re.escape, numbers))
    assert re.search(pattern, normalized), f"Missing comparison row: {row}"
# Only the uncapped summary TD run remains excluded; the author confirmed
# that the source Table 2 TD column belongs to a second capped-data run.
excluded = ["259.12", "205.48", "80.47", "46.04", "29.63", "24.67", "17.50", "13.25"]
for value in excluded:
    assert value not in tex and value not in pdf_text, f"Excluded result leaked: {value}"
log = (ROOT / "paper.log").read_text()
assert "Overfull" not in log, "Layout overflow remains"
assert not re.search(r"Citation .*undefined|Reference .*undefined", log), "Unresolved reference"
assert "There were undefined references" not in log
assert len(re.findall(r"\\bibitem", (ROOT / "paper.bbl").read_text())) == 13
original = ROOT.parent / "Pen-DHRL-TD_qwen38_framework_bw.pdf"
assert hashlib.sha256(original.read_bytes()).digest() == hashlib.sha256((ROOT / "figures/framework_full.pdf").read_bytes()).digest()
assert r"\includegraphics[width=\textwidth]{figures/framework_full.pdf}" in tex
assert "Both methods use IDS-on training with the three-stage curriculum" in (ROOT / "comparison_table_2.tex").read_text()
assert "IDS is off for both methods during training and evaluation" in (ROOT / "comparison_table_1.tex").read_text()
assert "Table 1: Pen-DHRL base" in pdf_text and "Table 2: Pen-DHRL base" in pdf_text
print(f"Verified: {pages} pages; 32 comparison rows and deltas; both corrected protocols; original full framework PDF; 13 references; no overflow.")
