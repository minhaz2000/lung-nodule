#!/usr/bin/env python
"""End-to-end CPU test for 06_protocol_ladder.ipynb on synthetic data. Not part of the notebook.

    python tests/test_06_protocol_ladder.py --jobs 4

1. Writes the mock roi_dataset64/ (shared generator with tests/test_05_unified_experiments.py).
2. Runs the notebook (config overridden: 1 epoch, batch 4, CPU) for every SPLIT in its own process and checks
   overlaps, ladder invariants and outputs.
3. Checks that the 06 'patient' run trains bit-identically to 05 MODEL=full SUBSET=all SPLIT=patient (same code).
4. Checks the MAX_TRAIN_MINUTES guard, and the aggregate section with 1 and with 4 ladder files.

ImageNet weights cannot be downloaded offline, so efficientnet_b0 is built with weights=None (same architecture).
"""
import argparse, json, os, shutil, subprocess, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_05_unified_experiments as T05          # noqa: E402  (mock generator + 05 runner)

NB06 = ROOT / "notebooks" / "06_protocol_ladder" / "06_ladder_patient.ipynb"
SPLITS = ["patient", "nodule_random", "slice_random", "aug_before_split"]
LEVELS = [f"L{i}" for i in range(9)]


def cells06():
    nb = json.load(open(NB06))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    i_cfg = next(i for i, c in enumerate(cells) if "CONFIG (edit per run)" in c)
    i_agg = next(i for i, c in enumerate(cells) if "AGG_DIRS" in c and "AGG_OUT" in c)
    return cells, i_cfg, i_agg


def run06(overrides):
    cells, i_cfg, i_agg = cells06()
    ns = {"__name__": "__main__"}
    exec(compile(cells[i_cfg], "<config>", "exec"), ns)
    ns.update(overrides)
    for i in range(i_cfg + 1, i_agg):
        exec(compile(cells[i], f"<06 cell {i}>", "exec"), ns)
        if "from torchvision.models import efficientnet_b0" in cells[i]:
            T05._patch_effnet(ns)
    return ns


def run_agg06(agg_dirs, agg_out):
    cells, _, i_agg = cells06()
    ns = {"__name__": "__main__"}
    exec(compile(cells[i_agg], "<agg config>", "exec"), ns)
    ns.update(AGG_DIRS=agg_dirs, AGG_OUT=agg_out)
    for i in range(i_agg + 1, len(cells)):
        exec(compile(cells[i], f"<agg cell {i}>", "exec"), ns)
    return ns


# ------------------------------------------------------------------------------------------------ checks
def unit_checks(ns):
    sm, gd = ns["slice_metrics"], ns["global_dice"]
    yy, xx = np.mgrid[:64, :64]
    disc = ((yy - 30) ** 2 + (xx - 33) ** 2) <= 64
    m = sm(disc, disc)
    assert m["dice"] == 1.0 and m["hd95"] == 0.0 and m["iou"] == 1.0, m
    assert gd([m["tp"]], [m["fp"]], [m["fn"]]) == 1.0
    # global Dice == per-slice Dice on a single slice (both eps=1)
    for shift in [0, 2, 5, 40]:
        p = sm(np.roll(disc, shift, axis=1), disc)
        assert abs(gd([p["tp"]], [p["fp"]], [p["fn"]]) - p["dice"]) < 1e-12, (shift, p)
    # pooled Dice weights big slices more: big perfect + small missed -> global > mean per-slice
    small = ((yy - 30) ** 2 + (xx - 33) ** 2) <= 9
    a, b = sm(disc, disc), sm(np.zeros_like(small), small)
    g = gd([a["tp"], b["tp"]], [a["fp"], b["fp"]], [a["fn"], b["fn"]])
    assert g > (a["dice"] + b["dice"]) / 2
    # cluster bootstrap of the ratio is deterministic
    bs = ns["global_dice_cluster_bootstrap"]
    r = np.random.default_rng(0); tp, fp, fn = r.integers(0, 50, (3, 200)); pid = r.integers(0, 20, 200)
    assert bs(tp, fp, fn, pid, 2000, 3) == bs(tp, fp, fn, pid, 2000, 3)


def check_run(ns, split, seed, out):
    rn = f"ladder_{split}_s{seed}"
    assert ns["RUN_NAME"] == rn
    for f in [f"ladder_{rn}.csv", f"summary_{rn}.json", f"per_sample_{rn}.csv", f"history_{rn}.json",
              f"curves_{rn}.png", f"best_{rn}.pt", f"best_on_test_{rn}.pt"]:
        assert (Path(out) / f).exists() and (Path(out) / f).stat().st_size > 0, f
    L = pd.read_csv(Path(out) / f"ladder_{rn}.csv").set_index("level")
    S = json.load(open(Path(out) / f"summary_{rn}.json"))
    PS = pd.read_csv(Path(out) / f"per_sample_{rn}.csv")
    H = json.load(open(Path(out) / f"history_{rn}.json"))
    ov = S["data"]["overlap"]["train-test"]
    test_df = ns["test_df"]; NK = ["patient_id", "scan_id", "nodule_idx"]

    assert abs(ns["N_PARAMS"] / 1e6 - 5.04) < 0.01
    assert list(L.index) == LEVELS
    assert dict(L["tag"]) == {"L0": "VALID", "L1": "METRIC", "L2": "METRIC", "L3": "LEAKY", "L4": "LEAKY",
                              "L5": "SUBSET", "L6": "SUBSET", "L7": "METRIC", "L8": "COMBINED"}
    if split == "patient":
        assert all(v["patients"] == 0 for v in S["data"]["overlap"].values())
        assert set(L["effective_tag"]) == set(L["tag"])
    else:
        assert L.loc["L0", "effective_tag"] == "LEAKY" and L.loc["L1", "effective_tag"] == "LEAKY+METRIC"
        assert ov["patients"] > 0, ov
    if split == "nodule_random":
        assert ov["nodules"] == 0 and ov["source_slices"] == 0, ov
    if split == "slice_random":
        assert ov["nodules"] > 0, ov
    if split == "aug_before_split":
        assert ov["source_slices"] > 0 and ov["test_rows_with_source_slice_in_train"] > 0, ov   # the leak is real
        assert len(test_df) + len(ns["dfs"]["train"]) + len(ns["dfs"]["val"]) == 4 * sum(len(ns["raw"][s]) for s in ["train", "val", "test"])

    n_nod = test_df.groupby(NK).ngroups; n_pat = test_df["patient_id"].nunique()
    assert L.loc["L0", "n_slices"] == len(test_df) == len(PS)
    assert L.loc["L0", "n_nodules"] == n_nod and L.loc["L0", "n_patients"] == n_pat
    # L6: exactly one row per nodule, and it is the largest-area slice
    assert L.loc["L6", "n_slices"] == L.loc["L6", "n_nodules"] == n_nod
    lg = PS[PS["is_largest_slice"]]
    assert len(lg) == n_nod and not lg.duplicated(NK).any()
    assert (lg.set_index(NK)["mask_area"].sort_index() == PS.groupby(NK)["mask_area"].max().sort_index()).all()
    assert L.loc["L5", "n_slices"] == int(test_df["n_readers"].isin([3, 4]).sum())
    assert L.loc["L8", "n_slices"] == int((PS["is_largest_slice"] & PS["in_readers3"]).sum())
    # same-prediction levels share numbers; headlines point to the right metric
    for lv in ["L1", "L2", "L7"]:
        assert abs(L.loc[lv, "fg_dice"] - L.loc["L0", "fg_dice"]) < 1e-12
    assert L.loc["L1", "headline"] == L.loc["L0", "bg_incl_dice"] and L.loc["L2", "headline"] == L.loc["L0", "pix_acc"]
    assert L.loc["L7", "headline"] == L.loc["L0", "global_dice"]
    g = PS[["val_ckpt_tp", "val_ckpt_fp", "val_ckpt_fn"]].sum()
    assert abs(L.loc["L7", "global_dice"] - (2 * g.iloc[0] + 1) / (2 * g.iloc[0] + g.iloc[1] + g.iloc[2] + 1)) < 1e-12
    assert abs(L.loc["L0", "fg_dice"] - PS["val_ckpt_dice"].mean()) < 1e-12
    # test-tuned threshold on the same predictions can only help (val threshold is on the same grid)
    assert L.loc["L3", "fg_dice"] >= L.loc["L0", "fg_dice"] - 1e-12
    for lv in LEVELS:
        r = L.loc[lv]
        assert r["fg_dice_ci_lo"] <= r["fg_dice"] + 1e-12 and r["fg_dice"] <= r["fg_dice_ci_hi"] + 1e-12, lv
    # history and checkpoints
    assert len(H["val_dice"]) == len(H["test_dice"]) == len(H["train_loss"]) == H["epochs_completed"]
    if H["epochs_completed"] == 1:   # one epoch: both checkpoints are the same weights -> L4 == L3
        assert H["best_val_epoch"] == H["best_test_epoch"] == 1
        assert abs(L.loc["L4", "fg_dice"] - L.loc["L3", "fg_dice"]) < 1e-12
    assert L.loc["L4", "checkpoint"] == "TEST (LEAKY)" and L.loc["L0", "checkpoint"] == "val"
    assert S["honest_reference"]["value"] == 0.874 and len(S["ladder"]) == 9
    assert len(S["thresholds"]["val_search"]) == 31
    return {"run": rn, "L0": float(L.loc["L0", "fg_dice"]), "top": float(L["headline"].max()),
            "train_loss": H["train_loss"], "val_dice": H["val_dice"], "epochs": H["epochs_completed"],
            "stopped_early": H["stopped_early"]}


def one(split, seed, data, out, epochs, max_min):
    import torch
    torch.set_num_threads(1)
    os.makedirs(out, exist_ok=True)
    ns = run06(dict(SPLIT=split, SEED=seed, DATA_DIR=data, OUT_DIR=out, EPOCHS=epochs, BATCH_SIZE=4, NUM_WORKERS=0,
                    MAX_TRAIN_MINUTES=max_min))
    assert ns["DEVICE"] == "cpu"
    res = check_run(ns, split, seed, out)
    unit_checks(ns)
    return res


def one05(data, out):
    import torch
    torch.set_num_threads(1)
    os.makedirs(out, exist_ok=True)
    ns = T05.run_notebook(dict(MODELS=None, MODEL="full", SUBSET="all", SPLIT="patient", SEED=42, DATA_DIR=data, OUT_DIR=out,
                               EPOCHS=1, BATCH_SIZE=4, NUM_WORKERS=0, LAT_WARMUP=1, LAT_REPS=2))
    return {"train_loss": ns["hist"]["train_loss"], "val_dice": ns["hist"]["val_dice"]}


def spawn(args, mode, *a):
    cmd = [sys.executable, __file__, "--mode", mode, "--data", args.data, *map(str, a)]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
    if p.returncode != 0:
        return None, time.time() - t0, p.stdout[-3000:] + "\n" + p.stderr[-6000:]
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")][-1]
    return json.loads(line[7:]), time.time() - t0, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="driver"); ap.add_argument("--data")
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--work", default=str(ROOT / "tests" / "_work06"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()
    if args.mode == "one":
        split, seed, out, epochs, max_min = args.rest
        print("RESULT " + json.dumps(one(split, int(seed), args.data, out, int(epochs), float(max_min)))); return
    if args.mode == "one05":
        print("RESULT " + json.dumps(one05(args.data, args.rest[0]))); return

    work = Path(args.work)
    if work.exists(): shutil.rmtree(work)
    runs = work / "runs"; runs.mkdir(parents=True)
    args.data = T05.make_mock_dataset(work / "mock")
    print("mock dataset:", args.data)
    jobs = [("one", s, 42, runs, 1, 600) for s in SPLITS]
    jobs += [("one", "patient", 42, work / "guard", 3, 1e-4),        # time guard: stops after epoch 1 of 3
             ("one05", work / "ref05")]
    res, fails = {}, []
    with ThreadPoolExecutor(args.jobs) as ex:
        futs = {ex.submit(spawn, args, *j): j for j in jobs}
        for f, j in futs.items():
            r, dt, err = f.result()
            key = "/".join(map(str, j[:2])) + ("" if len(j) < 4 or str(j[3]) == str(runs) else "@" + Path(j[3]).name)
            if r is None:
                fails.append(key); print(f"FAIL {key} ({dt:.0f}s)\n{err}")
            else:
                res[key] = r; print(f"ok   {key:32s} {dt:5.0f}s  " + (f"L0 {r['L0']:.3f} top {r['top']:.3f}" if "L0" in r else ""))
    assert not fails, fails

    g = res["one/patient@guard"]
    assert g["stopped_early"] and g["epochs"] == 1, g
    print("time guard OK: stopped cleanly after 1/3 epochs and still evaluated")
    a, b = res["one/patient"], res[f"one05/{work / 'ref05'}"]
    assert a["train_loss"] == b["train_loss"] and a["val_dice"] == b["val_dice"], (a, b)
    print("06 'patient' training is identical to 05 full/all/patient (same seed): loss and val Dice match exactly")

    # aggregate with 4 files and with 1 file
    for name, dirs in [("agg4", [str(runs)]), ("agg1", [str(runs / "only1")])]:
        if name == "agg1":
            (runs / "only1").mkdir(); shutil.copy(runs / "ladder_ladder_patient_s42.csv", runs / "only1")
        out = work / name; out.mkdir()
        ns = run_agg06(dirs, str(out))
        n = 4 if name == "agg4" else 1
        assert len(ns["AGG"]) == 9 * n, len(ns["AGG"])
        assert (out / "agg_protocol_ladder.csv").exists() and (out / "agg_protocol_ladder.png").exists()
        first = ns["P"].iloc[0]
        assert first["split"] == "patient" and first["level"] == "L0"
        assert list(ns["P"]["headline"].iloc[1:]) == sorted(ns["P"]["headline"].iloc[1:])
    # 1 file without the patient split also works
    (runs / "only_leaky").mkdir(); shutil.copy(runs / "ladder_ladder_aug_before_split_s42.csv", runs / "only_leaky")
    out = work / "agg_leaky"; out.mkdir(); ns = run_agg06([str(runs / "only_leaky")], str(out))
    assert len(ns["AGG"]) == 9 and (out / "agg_protocol_ladder.png").exists()
    print("aggregate OK with 4 files, 1 file, and 1 leaky-only file")
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); sys.exit(1)
