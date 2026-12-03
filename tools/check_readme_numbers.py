#!/usr/bin/env python
"""Compare every number in README.md's "Key results" with the result files in results/ (3 decimals).

Prints one line per check and a list of mismatches; exits 1 if any number in the README disagrees with
its result file. The result files are the reference: a mismatch means the README is wrong.
"""
import json
import re
import statistics
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
README = (ROOT / "README.md").read_text()
F = lambda x: f"{float(x):.3f}"                                        # noqa: E731
NUM = r"(\d+\.\d+)"
CI = NUM + r" \[" + NUM + r", " + NUM + r"\]"
mismatches, n_checks = [], 0


def check(label, readme_value, file_value, source):
    global n_checks
    n_checks += 1
    ok = readme_value == file_value
    print(f"{'ok ' if ok else 'BAD'} {label:<55} README {readme_value:<8} file {file_value:<8} ({source})")
    if not ok:
        mismatches.append(f"{label}: README {readme_value} vs {file_value} in {source}")


def row(name, lndb=False):
    """The README table row whose first cell starts with `name` (bold markers removed).

    The LIDC and LNDb tables share model names; the LNDb rows are the ones whose last cell is a change (−)."""
    for line in README.splitlines():
        cells = [c.strip().replace("**", "") for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and cells[0].startswith(name) and ("−" in cells[-1]) == lndb:
            return cells
    raise KeyError(name)


# ---------------------------------------------------------------- 1. LIDC-IDRI main table (notebook 05)
ms = pd.read_csv(RES / "lidc" / "models_summary.csv").set_index("model")
LIDC = {"Hybrid": "full", "w/o Transformer": "mamba_only", "Final": "backbone_only", "U-Net": "unet",
        "UNet3+": "unet3plus"}
src = "results/lidc/models_summary.csv"
for name, key in LIDC.items():
    cells, r = row(name), ms.loc[key]
    check(f"LIDC {name} params", cells[1].rstrip("M"), f"{r.params_M:.2f}", src)
    for col, sub in ((2, "all"), (3, "r3")):
        d, lo, hi = re.search(CI, cells[col]).groups()
        check(f"LIDC {name} Dice {sub}", d, F(r[f"test_dice_{sub}"]), src)
        check(f"LIDC {name} Dice {sub} CI low", lo, F(r[f"test_dice_{sub}_ci_lo"]), src)
        check(f"LIDC {name} Dice {sub} CI high", hi, F(r[f"test_dice_{sub}_ci_hi"]), src)
    js = json.loads((RES / "lidc" / f"summary_{key}_all_patient_s42.json").read_text())["test"]["all"]
    ci = js["dice_ci_patient_cluster"]
    check(f"LIDC {name} Dice all (summary json, B={ci['B']})", re.search(CI, cells[2]).group(1), F(ci["mean"]),
          f"results/lidc/summary_{key}_all_patient_s42.json")

# test-set size
js = json.loads((RES / "lidc" / "summary_full_all_patient_s42.json").read_text())
m = re.search(r"test: ([0-9,]+) slices, (\d+) patients", README)
check("LIDC test slices", m.group(1).replace(",", ""), str(js["data"]["rows"]["test_full"]), "summary_full json")
check("LIDC test patients", m.group(2), str(js["data"]["patients"]["test_full"]), "summary_full json")
m = re.search(r"(\d+)/(\d+)/(\d+) patients; ([0-9,]+)/([0-9,]+)/([0-9,]+) slices", README)
for i, s in enumerate(("train", "val", "test_full")):
    check(f"split patients {s}", m.group(i + 1), str(js["data"]["patients"][s]), "summary_full json")
    check(f"split slices {s}", m.group(i + 4).replace(",", ""), str(js["data"]["rows"][s]), "summary_full json")

# ---------------------------------------------------------------- 2. Hybrid, three seeds (notebooks 02)
seeds = pd.read_csv(RES / "lidc" / "hybrid_three_seeds.csv")
seeds = seeds[seeds.run_name.str.startswith("full_all_patient_s")]
m = re.search(r"three seeds: " + NUM + r" ± " + NUM + r" \(all\), " + NUM + r" ± " + NUM + r" \(readers3\)", README)
src = "results/lidc/hybrid_three_seeds.csv"
check("seeds n", "3", str(len(seeds)), src)
check("seeds mean all", m.group(1), F(seeds.dice_all.mean()), src)
check("seeds SD all", m.group(2), F(statistics.stdev(seeds.dice_all)), src)
check("seeds mean readers3", m.group(3), F(seeds.dice_readers3.mean()), src)
check("seeds SD readers3", m.group(4), F(statistics.stdev(seeds.dice_readers3)), src)

# ---------------------------------------------------------------- 3. LNDb (notebook 07b)
ext = pd.read_csv(RES / "external_lndb" / "t_ext1_lidc_vs_lndb_numeric.csv").set_index("model")
src = "results/external_lndb/t_ext1_lidc_vs_lndb_numeric.csv"
for name, key in {"Hybrid": "full", "Final": "backbone_only", "UNet3+": "unet3plus", "U-Net": "unet"}.items():
    cells, r = row(name, lndb=True), ext.loc[key]
    check(f"LNDb {name} LIDC Dice", cells[1], F(r.lidc_dice), src)
    d, lo, hi = re.search(CI, cells[2]).groups()
    check(f"LNDb {name} Dice", d, F(r.lndb_dice), src)
    check(f"LNDb {name} CI low", lo, F(r.lndb_lo), src)
    check(f"LNDb {name} CI high", hi, F(r.lndb_hi), src)
    check(f"LNDb {name} change", cells[3].replace("−", "-"), F(r["drop"]), src)

es = json.loads((RES / "external_lndb" / "external_summary.json").read_text())
m = re.search(r"([0-9,]+) slices, (\d+) nodules, (\d+) patients", README)
check("LNDb slices", m.group(1).replace(",", ""), str(es["qa"]["slices"]), "external_summary.json qa")
check("LNDb nodules", m.group(2), str(es["qa"]["nodules"]), "external_summary.json qa")
check("LNDb patients", m.group(3), str(es["qa"]["scans"]), "external_summary.json qa")

strata = pd.read_csv(RES / "external_lndb" / "t_ext2_lndb_strata.csv")
r3 = strata[(strata.Stratum == "n_readers") & (strata.Level.astype(str) == "3")].iloc[0]
vals = [float(r3[c].split("/")[0]) for c in strata.columns[3:]]
m = re.search(r"three radiologists every model reached " + NUM + "–" + NUM, README)
check("LNDb 3-reader Dice min", m.group(1), F(min(vals)), "t_ext2_lndb_strata.csv")
check("LNDb 3-reader Dice max", m.group(2), F(max(vals)), "t_ext2_lndb_strata.csv")

rec = [v["lndb"]["all"]["recall"]["mean"] for v in es["results"].values()]
m = re.search(r"recall\s+" + r"([0-9.]+)–([0-9.]+) on LNDb", README)
check("LNDb recall min (2 dp)", m.group(1), f"{min(rec):.2f}", "external_summary.json results")
check("LNDb recall max (2 dp)", m.group(2), f"{max(rec):.2f}", "external_summary.json results")

# ---------------------------------------------------------------- 4. Protocol ladder (notebooks 06)
lad = {s: pd.read_csv(RES / "protocol_ladder" / f"ladder_{s}_s42.csv").set_index("level")
       for s in ("patient", "nodule_random", "slice_random")}
src = "results/protocol_ladder/"
m = re.search(r"same predictions from " + NUM + r" to " + NUM + r"; a\s+slice-random split adds \+" + NUM, README)
base = lad["patient"].loc["L0", "fg_dice"]
top = max(lad["patient"][c].max() for c in ("fg_dice", "bg_incl_dice", "pix_acc", "global_dice"))
check("ladder honest L0", m.group(1), F(base), src)
check("ladder top (max over all metrics, patient split)", m.group(2), F(top), src)
check("ladder slice-random gain", m.group(3), F(lad["slice_random"].loc["L0", "fg_dice"] - base), src)
nod_gain = lad["nodule_random"].loc["L0", "fg_dice"] - base
check("ladder nodule-random adds nothing (gain <= 0)", "True", str(nod_gain <= 0), f"{src} (gain {nod_gain:+.4f})")
m = re.search(r"nodule-random split gave " + NUM + r" and the slice-random split " + NUM, README)
check("ladder nodule-random L0", m.group(1), F(lad["nodule_random"].loc["L0", "fg_dice"]), src)
check("ladder slice-random L0", m.group(2), F(lad["slice_random"].loc["L0", "fg_dice"]), src)

# ---------------------------------------------------------------- 5. the one-sentence summary
arch = (ms.test_dice_all.max() - ms.test_dice_all.min()) * 100
rd = {d["n_readers"]: d["dice_mean"] for d in js["test"]["all"]["by_n_readers"]}
agree = (rd[4] - rd[2]) * 100
proto = (top - base) * 100
check("architecture effect < 1 point", "True", str(arch < 1), f"models_summary.csv ({arch:.2f} points)")
check("annotation effect ~9-10 points (2 vs 4 readers)", "True", str(9 <= agree <= 10.5),
      f"summary_full json ({agree:.2f} points)")
check("protocol effect > 11 points", "True", str(proto > 11), f"ladder ({proto:.2f} points)")

# ---------------------------------------------------------------- informational: table t1 vs per-run summaries
print("\nInformational (not README checks): t1_main_results.csv vs models_summary.csv")
t1 = pd.read_csv(RES / "lidc" / "tables" / "t1_main_results.csv")
names = {"Full (ours)": "full", "w/o Transformer": "mamba_only", "w/o Mamba+Transf.": "backbone_only",
         "U-Net": "unet", "UNet3+": "unet3plus"}
for _, r in t1.iterrows():
    sub = "all" if r["Test set"] == "full" else "r3"
    k = names[r.Model]
    want = f"{F(ms.loc[k, f'test_dice_{sub}'])} [{F(ms.loc[k, f'test_dice_{sub}_ci_lo'])}, " \
           f"{F(ms.loc[k, f'test_dice_{sub}_ci_hi'])}]"
    if r.Dice != want:
        print(f"  differs: t1 {r.Model} / {r['Test set']}: {r.Dice}  vs models_summary {want}")

print(f"\n{n_checks} checks, {len(mismatches)} mismatches")
for m in mismatches:
    print("MISMATCH", m)
sys.exit(1 if mismatches else 0)
