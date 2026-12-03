#!/usr/bin/env python
"""Extract result tables that exist only as printed text in the executed notebooks.

The notebooks of runs 02 (Hybrid, three seeds), 03 (readers3 training) and 06 (protocol ladder) wrote
their summary JSON/CSV files to /kaggle/working, but those output folders were not exported. Their numbers
are, however, printed in the stored cell outputs of the executed notebooks in this repository. This script
parses those outputs (it does not run any model) and writes:

    results/lidc/hybrid_three_seeds.csv          one row per run of notebooks 02 and 03
    results/protocol_ladder/ladder_<split>_s42.csv   one table per notebook 06 run

Usage (from the repository root):  python tools/extract_notebook_results.py
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"


def outputs(path):
    """All text outputs of a notebook, in cell order."""
    nb = json.loads(Path(path).read_text())
    chunks = []
    for cell in nb["cells"]:
        for o in cell.get("outputs", []):
            t = o.get("text") or o.get("data", {}).get("text/plain", "")
            chunks.append("".join(t))
    return "\n".join(chunks)


NUM = r"([0-9.]+)"
CI_LINE = re.compile(r"slice Dice  \(patient-cluster 95% CI\): " + NUM + r" \[" + NUM + r", " + NUM + r"\]")
HEADER = re.compile(r"===== TEST \[(\w+)\] - (.+?) - (\d+) slices / (\d+) nodules / (\d+) patients =====")


def seed_rows():
    runs = [NB / "02_hybrid_three_seeds" / f"02_hybrid_s{s}.ipynb" for s in (42, 43, 44)]
    runs.append(NB / "03_readers3_training.ipynb")
    rows = []
    for p in runs:
        text = outputs(p)
        run = re.search(r"RUN_NAME : (\S+)", text).group(1)
        th = re.search(r"tuned th = ([0-9.]+)", text)
        row = {"notebook": p.relative_to(ROOT).as_posix(), "run_name": run,
               "val_threshold": th.group(1) if th else ""}
        lines = text.splitlines()
        for i, line in enumerate(lines):
            h = HEADER.search(line)
            if not h:
                continue
            subset = h.group(1)
            m = next(CI_LINE.search(l) for l in lines[i + 1:i + 4] if CI_LINE.search(l))
            row[f"dice_{subset}"], row[f"ci_lo_{subset}"], row[f"ci_hi_{subset}"] = m.groups()
            row[f"n_slices_{subset}"], row[f"n_patients_{subset}"] = h.group(3), h.group(5)
        rows.append(row)
    return rows


LADDER_COLS = ["split", "level", "tag", "headline_metric", "headline", "fg_dice", "bg_incl_dice", "pix_acc",
               "global_dice", "n_slices", "n_seeds", "description"]
CI_FG = re.compile(r"\] (L\d) .*\n\[.*headline .*\| fg " + NUM + r" \[" + NUM + "," + NUM + r"\]")


def ladder_rows(path):
    text = outputs(path)
    block = text.split("Found 1 ladder file(s):", 1)[1].splitlines()
    rows = []
    for line in block[2:]:
        parts = line.split()
        if len(parts) < 12 or not re.fullmatch(r"L\d", parts[1]):
            break
        r = dict(zip(LADDER_COLS[:-1], parts[:11]))
        r["description"] = " ".join(parts[11:])
        r["n_slices"] = str(int(float(r["n_slices"])))
        rows.append(r)
    cis = {m.group(1): (m.group(3), m.group(4)) for m in CI_FG.finditer(text)}
    for r in rows:
        r["fg_ci_lo"], r["fg_ci_hi"] = cis.get(r["level"], ("", ""))
    return rows


def write(path, rows, cols=None):
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows)")


if __name__ == "__main__":
    write(ROOT / "results" / "lidc" / "hybrid_three_seeds.csv", seed_rows())
    for split in ("patient", "nodule_random", "slice_random"):
        rows = ladder_rows(NB / "06_protocol_ladder" / f"06_ladder_{split}.ipynb")
        write(ROOT / "results" / "protocol_ladder" / f"ladder_{split}_s42.csv", rows,
              LADDER_COLS[:6] + ["fg_ci_lo", "fg_ci_hi"] + LADDER_COLS[6:])
