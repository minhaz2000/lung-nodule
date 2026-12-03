#!/usr/bin/env python
"""End-to-end CPU test for 05_unified_experiments.ipynb on synthetic data.

Not part of the notebook. Usage (from the repo root):

    python tests/test_05_unified_experiments.py            # full matrix: 6 MODEL x 2 SUBSET x 3 SPLIT, 1 epoch each
    python tests/test_05_unified_experiments.py --jobs 4   # parallel processes

What it does
  1. Writes a mock roi_dataset64/ (synthetic discs in noise, 30 patients, several nodules each, n_readers 1..5,
     same images/ masks/ splits/*.csv layout and columns as the real dataset).
  2. Executes the notebook's code cells (config cell overridden: 1 epoch, batch 4, CPU) for EVERY
     MODEL x SUBSET x SPLIT combination in a separate process, and checks the outputs.
  3. Re-runs one configuration to check seeded determinism (with 2 DataLoader workers).
  4. Runs the aggregate section on all produced outputs.

ImageNet weights cannot be downloaded in an offline sandbox, so torchvision's efficientnet_b0 is wrapped to build
the architecture with weights=None; the test records whether weights were *requested* and asserts that
only full / mamba_only / backbone_only request them.
"""
import argparse, json, os, subprocess, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "05_unified_ablation.ipynb"
MODELS = ["full", "mamba_only", "backbone_only", "full_scratch", "unet", "unet3plus"]
SUBSETS = ["all", "readers3"]
SPLITS = ["patient", "slice_random", "aug_before_split"]
COLUMNS = ["patient_id", "scan_id", "nodule_idx", "slice_z", "n_readers", "malignancy", "mask_area",
           "image_path", "mask_path"]


# ------------------------------------------------------------------------------------------------ mock data
def make_mock_dataset(root, n_patients=30, crop=64, seed=0):
    """Synthetic discs in noise with the exact roi_dataset64 layout. Returns the roi_dataset64 path."""
    rng = np.random.default_rng(seed)
    base = Path(root) / "roi_dataset64"
    for sub in ["images", "masks", "splits"]:
        (base / sub).mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[:crop, :crop]
    rows = []
    for p in range(n_patients):
        pid = f"LIDC-IDRI-{p + 1:04d}"
        scan = int(rng.integers(1, 1000))
        for nod in range(int(rng.integers(1, 4))):
            # first nodule of each patient has 3 or 4 readers, so every split has readers3 rows
            n_readers = int(rng.choice([3, 4])) if nod == 0 else int(rng.integers(1, 6))
            mal = int(rng.integers(1, 6)); z0 = int(rng.integers(50, 250))
            cy, cx = crop / 2 + rng.normal(0, 3, 2)
            r_max = rng.uniform(4.5, 13.5)
            n_sl = int(rng.integers(2, 7))
            for k in range(n_sl):
                r = max(4.2, r_max * (1 - 0.5 * abs(k - (n_sl - 1) / 2) / max(n_sl / 2, 1)))
                ecc = rng.uniform(0.75, 1.25)
                mask = ((((yy - cy) / ecc) ** 2 + ((xx - cx) * ecc) ** 2) <= r ** 2).astype(np.uint8)
                img = rng.normal(0.30, 0.12, (crop, crop)) + 0.22 * mask
                if rng.random() < 0.5:                       # distractor blob (vessel-like), not in the mask
                    dy, dx = rng.choice([-1, 1], 2) * rng.uniform(17, 24, 2)
                    img += 0.22 * ((((yy - cy - dy) ** 2 + (xx - cx - dx) ** 2) <= rng.uniform(2, 4) ** 2))
                img = np.clip(img + 0.1 * np.sin(xx / 7.0 + p), 0, 1).astype(np.float32)
                z = z0 + k
                ip = f"images/{pid}_s{scan}_n{nod}_z{z}_img.npz"; mp = f"masks/{pid}_s{scan}_n{nod}_z{z}_mask.npz"
                np.savez_compressed(base / ip, img=img); np.savez_compressed(base / mp, mask=mask)
                rows.append([pid, scan, nod, z, n_readers, mal, int(mask.sum()), ip, mp])
    df = pd.DataFrame(rows, columns=COLUMNS)
    pats = np.array(sorted(df["patient_id"].unique())); rng.shuffle(pats)
    n_tr, n_va = int(0.7 * len(pats)), int(0.15 * len(pats))
    groups = {"train": pats[:n_tr], "val": pats[n_tr:n_tr + n_va], "test": pats[n_tr + n_va:]}
    for s, ps in groups.items():
        df[df["patient_id"].isin(ps)].to_csv(base / "splits" / f"{s}.csv", index=False)
    return str(base)


# ------------------------------------------------------------------------------------------------ notebook exec
def notebook_code_cells():
    nb = json.load(open(NB_PATH))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    i_cfg = next(i for i, c in enumerate(cells) if "CONFIG (edit per run)" in c)
    i_agg = next(i for i, c in enumerate(cells) if "AGG_DIRS" in c and "AGG_OUT" in c)
    return cells, i_cfg, i_agg


def pub_start():
    cells, _, _ = notebook_code_cells()
    return next(i for i, c in enumerate(cells) if "PUB_DIRS" in c and "PUB_OUT" in c)


def _patch_effnet(ns):
    import torchvision.models as tvm
    real = tvm.efficientnet_b0
    ns["_WEIGHTS_REQUESTED"] = []
    def fake_efficientnet_b0(weights=None, **kw):
        ns["_WEIGHTS_REQUESTED"].append(weights is not None)
        return real(weights=None, **kw)                       # offline: same architecture, random init
    ns["efficientnet_b0"] = fake_efficientnet_b0


def run_notebook(overrides):
    """Execute config cell, apply overrides, then every code cell up to the aggregate section."""
    cells, i_cfg, i_agg = notebook_code_cells()
    ns = {"__name__": "__main__"}
    exec(compile(cells[i_cfg], "<config>", "exec"), ns)
    ns.update(overrides)
    for i in range(i_cfg + 1, i_agg):
        exec(compile(cells[i], f"<cell {i}>", "exec"), ns)
        if "from torchvision.models import efficientnet_b0" in cells[i]:
            _patch_effnet(ns)
    return ns


def run_aggregate(agg_dirs, agg_out, pair_a, pair_b):
    cells, _, i_agg = notebook_code_cells()
    ns = {"__name__": "__main__"}
    exec(compile(cells[i_agg], "<agg config>", "exec"), ns)
    ns.update(AGG_DIRS=agg_dirs, AGG_OUT=agg_out, PAIR_A=pair_a, PAIR_B=pair_b)
    for i in range(i_agg + 1, pub_start()):
        exec(compile(cells[i], f"<agg cell {i}>", "exec"), ns)
    return ns


# ------------------------------------------------------------------------------------------------ checks
def unit_checks(ns):
    """Metric / bootstrap / loss invariants, using the functions defined by the notebook."""
    import torch
    sm = ns["slice_metrics"]; crop = ns["CROP"]; diag = ns["DIAG"]
    yy, xx = np.mgrid[:crop, :crop]
    disc = ((yy - 32) ** 2 + (xx - 30) ** 2) <= 81
    empty = np.zeros_like(disc)
    m = sm(disc, disc)
    assert m["dice"] == 1.0 and m["hd95"] == 0.0 and m["assd"] == 0.0 and m["iou"] == 1.0, m
    assert abs(m["dice_bg_incl"] - 1.0) < 1e-12 and m["pix_acc"] == 1.0, m
    e = sm(empty, empty)
    assert e["hd95"] == 0.0 and e["assd"] == 0.0 and e["dice"] == 1.0 and e["iou"] == 1.0, e
    p = sm(empty, disc)
    assert abs(p["hd95"] - diag) < 1e-9 and abs(p["assd"] - diag) < 1e-9 and p["dice"] < 0.02, p
    shifted = np.roll(disc, 3, axis=1)
    s = sm(shifted, disc)
    assert 0 < s["hd95"] <= 3.0 + 1e-9 and 0 < s["dice"] < 1, s

    pcb = ns["patient_cluster_bootstrap"]; cb = ns["crop_bootstrap"]
    rng = np.random.default_rng(1); vals = rng.uniform(0.5, 1.0, 300); pats = rng.integers(0, 25, 300).astype(str)
    a, b = pcb(vals, pats, 5000, 7), pcb(vals, pats, 5000, 7)
    assert a == b, "patient bootstrap not deterministic for a fixed seed"
    assert pcb(vals, pats, 5000, 8) != a, "patient bootstrap ignores the seed"
    assert a["ci_lo"] < a["mean"] < a["ci_hi"] and a["n_clusters"] == 25
    assert cb(vals, 5000, 7) == cb(vals, 5000, 7)
    # one patient with many slices dominating: cluster CI must be wider than crop CI
    pats2 = np.where(np.arange(300) < 150, "P0", pats)
    vals2 = np.where(np.arange(300) < 150, 0.2, vals)
    w_cl = pcb(vals2, pats2, 5000, 0); w_cr = cb(vals2, 5000, 0)
    assert (w_cl["ci_hi"] - w_cl["ci_lo"]) > (w_cr["ci_hi"] - w_cr["ci_lo"])

    # nodule volumetric dice: sums TP/FP/FN over slices
    ps = pd.DataFrame({"patient_id": ["A", "A", "B"], "scan_id": [1, 1, 2], "nodule_idx": [0, 0, 0],
                       "tp": [10, 0, 5], "fp": [0, 10, 0], "fn": [0, 0, 5], "dice": [1, 0, .67], "n_readers": [3, 3, 4]})
    nd = ns["nodule_dice_table"](ps).set_index("patient_id")["nodule_dice"]
    assert abs(nd["A"] - 20 / 30) < 1e-12 and abs(nd["B"] - 10 / 15) < 1e-12, nd

    # focal-Tversky clamp: perfect prediction gives finite gradients
    ftl = ns["focal_tversky_loss"]
    t = torch.zeros(2, 1, 8, 8); t[:, :, 2:6, 2:6] = 1
    logit = (t * 60 - 30).clone().requires_grad_(True)
    loss = ftl(logit, t, 0.3, 0.7, 0.75, 1e-6); loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logit.grad).all()


def check_run(ns, model, subset, split, seed, out_dir):
    rn = f"{model}_{subset}_{split}_s{seed}"
    assert ns["RUN_NAME"] == rn
    for k in ["summary", "per_sample", "worst_cases", "curves", "best"]:
        ext = {"summary": ".json", "per_sample": ".csv", "best": ".pt"}.get(k, ".png")
        f = Path(out_dir) / f"{k}_{rn}{ext}"
        assert f.exists() and f.stat().st_size > 0, f"missing {f}"
    S = json.load(open(Path(out_dir) / f"summary_{rn}.json"))
    PS = pd.read_csv(Path(out_dir) / f"per_sample_{rn}.csv")
    dfs, test_df = ns["dfs"], ns["test_df"]
    assert S["run_name"] == rn and S["config"]["MODEL"] == model and S["leaky_protocol"] == (split != "patient")

    # split checks
    if split == "patient":
        assert all(v["patients"] == 0 for v in S["data"]["overlap"].values()), S["data"]["overlap"]
        tr, va, te = (set(d["patient_id"]) for d in (dfs["train"], dfs["val"], test_df))
        assert not (tr & va) and not (tr & te) and not (va & te)
    else:
        assert sum(v["patients"] for v in S["data"]["overlap"].values()) > 0, "leaky split shows no overlap?"
        n_pool = sum(len(ns["raw"][s]) for s in ["train", "val", "test"]) * (4 if split == "aug_before_split" else 1)
        assert sum(len(ns["splits_full"][s]) for s in ["train", "val", "test"]) == n_pool
        frac = len(ns["splits_full"]["train"]) / n_pool
        assert abs(frac - 0.70) < 0.01, frac
        if split == "aug_before_split":
            assert set(ns["splits_full"]["train"]["vaug"]) == {"identity", "hflip", "vflip", "rot90"}
    # subset checks
    if subset == "readers3":
        for s in ["train", "val"]:
            assert dfs[s]["n_readers"].isin([3, 4]).all(), f"readers3 left other n_readers in {s}"
            assert (~ns["splits_full"][s]["n_readers"].isin([3, 4])).any(), "mock data has nothing to filter"
    else:
        for s in ["train", "val"]:
            assert len(dfs[s]) == len(ns["splits_full"][s])
    # test is always the full split; readers3 view consistent
    assert len(PS) == len(test_df) == len(ns["splits_full"]["test"])
    n_r3 = int(test_df["n_readers"].isin([3, 4]).sum())
    assert S["test"]["readers3"]["n_slices"] == n_r3 == int(PS["in_readers3"].sum())
    assert S["test"]["all"]["n_slices"] == len(PS)
    assert (~test_df["n_readers"].isin([3, 4])).any(), "mock test split lacks non-readers3 rows"
    for c in ["patient_id", "scan_id", "nodule_idx", "slice_z", "n_readers", "mask_area", "dice", "iou", "hd95",
              "assd", "dice_bg_incl", "pix_acc", "dice_raw", "tp", "fp", "fn"]:
        assert c in PS.columns, c
    assert PS["dice"].between(0, 1).all() and (PS["hd95"] >= 0).all()
    # pos_weight inline from filtered train
    exp_pw = (len(dfs["train"]) * 64 * 64 - dfs["train"]["mask_area"].sum()) / dfs["train"]["mask_area"].sum()
    assert abs(S["data"]["pos_weight"] - exp_pw) < 1e-6
    # summary content
    for k in ["dice_ci_patient_cluster", "dice_ci_crop_level_old", "dice_patient_weighted", "nodule_dice",
              "by_n_readers", "size_buckets"]:
        assert k in S["test"]["all"], k
    assert [b["bucket"] for b in S["test"]["all"]["size_buckets"]][-5:] == ["50-80", "80-120", "120-200", "200-400", ">400"]
    assert len(S["val"]["threshold_search"]) == 31 and 0.20 <= S["val"]["best_threshold"] <= 0.95
    assert "NOT VALID" in S["test"]["oracle_NOT_VALID"]["label"]
    assert len({r["step"] for r in S["test"]["inference_ladder"]}) == 6
    assert S["efficiency"]["flops"] > 0 and S["efficiency"]["latency_ms_mean"] > 0
    # model / loss wiring
    wants_imagenet = model in ("full", "mamba_only", "backbone_only")
    req = ns["_WEIGHTS_REQUESTED"]
    if model in ("unet", "unet3plus"):
        assert req == [], req
    else:
        assert req and all(r == wants_imagenet for r in req), (model, req)
    lt = S["config"]["loss_terms"]
    exp_lt = {"full": 4, "mamba_only": 4, "backbone_only": 4, "full_scratch": 4, "unet": 2, "unet3plus": 3}[model]
    assert len(lt) == exp_lt, (model, lt)
    hist = S["training"]["history"]
    assert len(hist["val_dice"]) == 1 and np.isfinite(hist["train_loss"][0])
    return {"run": rn, "params_M": S["efficiency"]["params_M"], "dice_all": S["test"]["all"]["dice"]["mean"],
            "val_dice": hist["val_dice"], "train_loss": hist["train_loss"], "n_test": len(PS),
            "skipped": S["training"]["skipped_batches_total"]}


def one(model, subset, split, seed, data_dir, out_dir, workers):
    import torch
    torch.set_num_threads(1)
    os.makedirs(out_dir, exist_ok=True)
    ns = run_notebook(dict(MODELS=None, MODEL=model, SUBSET=subset, SPLIT=split, SEED=seed, DATA_DIR=data_dir, OUT_DIR=out_dir,
                           EPOCHS=1, BATCH_SIZE=4, NUM_WORKERS=workers, LAT_WARMUP=2, LAT_REPS=5))
    assert ns["DEVICE"] == "cpu"
    res = check_run(ns, model, subset, split, seed, out_dir)
    unit_checks(ns)
    return res


# ------------------------------------------------------------------------------------------------ driver
def spawn(args, model, subset, split, seed, out_dir, workers=0):
    cmd = [sys.executable, __file__, "--one", model, subset, split, str(seed), "--data", args.data,
           "--out", out_dir, "--workers", str(workers)]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
    tag = f"{model}_{subset}_{split}_s{seed}"
    if p.returncode != 0:
        return tag, None, time.time() - t0, p.stdout[-3000:] + "\n" + p.stderr[-6000:]
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")][-1]
    return tag, json.loads(line[len("RESULT "):]), time.time() - t0, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", nargs=4, metavar=("MODEL", "SUBSET", "SPLIT", "SEED"))
    ap.add_argument("--data"); ap.add_argument("--out"); ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--work", default=str(ROOT / "tests" / "_work"))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2)))
    args = ap.parse_args()

    if args.one:
        m, s, sp, sd = args.one
        res = one(m, s, sp, int(sd), args.data, args.out, args.workers)
        print("RESULT " + json.dumps(res)); return

    work = Path(args.work); out_root = work / "outputs"
    if work.exists():
        import shutil; shutil.rmtree(work)
    out_root.mkdir(parents=True)
    args.data = make_mock_dataset(work / "mock")
    n = sum(len(pd.read_csv(Path(args.data) / "splits" / f"{s}.csv")) for s in ["train", "val", "test"])
    print(f"mock dataset: {args.data} ({n} slices)")

    jobs = [(m, s, sp, 42, str(out_root / "runs"), 0) for m in MODELS for s in SUBSETS for sp in SPLITS]
    jobs += [("full", "all", "patient", 43, str(out_root / "runs"), 0),
             ("backbone_only", "all", "patient", 43, str(out_root / "runs"), 0),
             ("unet", "all", "patient", 42, str(out_root / "repeat_a"), 2),     # determinism, 2 workers
             ("unet", "all", "patient", 42, str(out_root / "repeat_b"), 2)]
    results, failures, t0 = {}, [], time.time()
    with ThreadPoolExecutor(args.jobs) as ex:
        futs = [ex.submit(spawn, args, *j) for j in jobs]
        for f, j in zip(futs, jobs):
            tag, res, dt, err = f.result()
            key = tag + ("" if j[4].endswith("runs") else f"@{Path(j[4]).name}")
            if res is None:
                failures.append((key, err)); print(f"FAIL {key} ({dt:.0f}s)\n{err}")
            else:
                results[key] = res
                print(f"ok   {key:45s} {dt:5.0f}s  params {res['params_M']:.2f}M  test dice {res['dice_all']:.3f}")
    print(f"\n{len(results)}/{len(jobs)} runs passed in {time.time() - t0:.0f}s")
    assert not failures, f"{len(failures)} runs failed: {[f[0] for f in failures]}"

    # cross-run checks
    P = {k.split("_all_patient_s42")[0]: v["params_M"] for k, v in results.items() if k.endswith("_all_patient_s42")}
    assert P["backbone_only"] < P["mamba_only"] < P["full"], P
    assert abs(P["full"] - P["full_scratch"]) < 1e-9, P
    a, b = results["unet_all_patient_s42@repeat_a"], results["unet_all_patient_s42@repeat_b"]
    assert a["val_dice"] == b["val_dice"] and a["train_loss"] == b["train_loss"], (a, b)
    print("params ordering OK:", {k: round(v, 3) for k, v in P.items()})
    print("determinism OK: two identical seeded runs (2 DataLoader workers) give identical loss/val Dice")

    # aggregate section
    agg_out = out_root / "agg"; agg_out.mkdir()
    ns = run_aggregate([str(out_root / "runs")], str(agg_out), "full_all_patient", "backbone_only_all_patient")
    AGG = ns["AGG"]
    assert len(AGG) == len(MODELS) * len(SUBSETS) * len(SPLITS), len(AGG)
    row = AGG[(AGG.MODEL == "full") & (AGG.SUBSET == "all") & (AGG.SPLIT == "patient")].iloc[0]
    assert row["n_seeds"] == 2 and "n/a" not in row["slice_dice_all"], row
    pr = ns["PAIRED"]
    n_test = results["full_all_patient_s42"]["n_test"]
    assert pr is not None and pr["n_matched"] == n_test and pr["runs_A"] == ["full_all_patient_s42", "full_all_patient_s43"]
    assert 0 <= pr["all"]["wilcoxon_p"] <= 1 and pr["all"]["diff_ci95_patient_cluster"][0] <= pr["all"]["diff_ci95_patient_cluster"][1]
    assert ns["paired_compare"]("full_all_slice_random_s42", "unet_all_slice_random_s42") is None   # leaky refused
    r1 = ns["paired_compare"]("full_all_patient_s42", "unet3plus_readers3_patient_s42")
    assert r1["n_matched"] == n_test                       # trained on different subsets, same full test set
    for f in ["agg_seed_table.csv", "agg_protocol_ladder.csv", "agg_paired_full_all_patient_vs_backbone_only_all_patient.json"]:
        assert (agg_out / f).exists(), f
    lad = pd.read_csv(agg_out / "agg_protocol_ladder.csv")
    assert list(lad[(lad.MODEL == "full") & (lad.SUBSET == "all")]["SPLIT"]) == SPLITS
    print("aggregate section OK")
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); sys.exit(1)
