#!/usr/bin/env python
"""CPU tests for the multi-model mode, divergence safeguard and publication section of 05_unified_experiments.ipynb.

Not part of the notebook. Usage (repo root):   python tests/test_05_multimodel_pub.py --jobs 4

Cases (each in its own process, 1-3 epochs, batch 4, mock data from tests/test_05_unified_experiments.py):
  multi5       MODELS = all 5 names: every per-run output, best_*.pt only for full, probs npz consistent, models_summary.csv
  single_unet  single-model unet run; must equal the unet run inside the multi-model commit (isolation / re-seeding)
  fail         one model raises inside build_model: errors_<RUN_NAME>.txt written, the loop continues
  budget       tiny TOTAL_BUDGET_MINUTES: training stops cleanly after epoch 1, the next model is skipped and logged
  nan_once     NaN injected into a BatchNorm running_var once: restore + LR halved, training finishes all epochs
  nan_always   NaN injected after every step from epoch 2: 3 restores, then clean stop and evaluation
  skip_frac    first 3 training losses non-finite (> 5% of the epoch skipped): restore to the initial state
  val_collapse val Dice 0.6 then 0.05: restore
Then the aggregate section and the publication section (all tables T1-T5 and figures F1-F13) run on multi5's outputs.
"""
import argparse, json, math, os, shutil, subprocess, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_05_unified_experiments as T05          # noqa: E402

FIVE = ["full", "mamba_only", "backbone_only", "unet", "unet3plus"]
BASE = dict(SUBSET="all", SPLIT="patient", SEED=42, EPOCHS=1, BATCH_SIZE=4, NUM_WORKERS=0, LAT_WARMUP=1, LAT_REPS=3)


def run_nb(overrides, patch=None):
    cells, i_cfg, i_agg = T05.notebook_code_cells()
    ns = {"__name__": "__main__"}
    exec(compile(cells[i_cfg], "<config>", "exec"), ns)
    ns.update(overrides)
    for i in range(i_cfg + 1, i_agg):
        if "RUN_CTX, MODEL_ROWS = {}, []" in cells[i] and patch is not None:
            patch(ns)                                   # every function is defined; the model loop has not started
        exec(compile(cells[i], f"<cell {i}>", "exec"), ns)
        if "from torchvision.models import efficientnet_b0" in cells[i]:
            T05._patch_effnet(ns)
    return ns


def run_section(first_marker, last_marker, overrides):
    cells, _, _ = T05.notebook_code_cells()
    a = next(i for i, c in enumerate(cells) if first_marker in c)
    b = next((i for i, c in enumerate(cells) if last_marker and last_marker in c), len(cells))
    ns = {"__name__": "__main__"}
    exec(compile(cells[a], "<section config>", "exec"), ns)
    ns.update(overrides)
    for i in range(a + 1, b):
        exec(compile(cells[i], f"<section cell {i}>", "exec"), ns)
    return ns


def summ(out, rn): return json.load(open(Path(out) / f"summary_{rn}.json"))


# ------------------------------------------------------------------------------------------------ cases
def case_multi5(data, out):
    ns = run_nb(dict(BASE, MODELS=FIVE, DATA_DIR=data, OUT_DIR=out))
    ms = pd.read_csv(Path(out) / "models_summary.csv")
    assert list(ms["model"]) == FIVE and (ms["status"] == "ok").all(), ms[["model", "status", "error"]]
    for c in ["params_M", "gflops", "latency_ms", "val_threshold", "test_dice_all", "test_dice_all_ci_lo", "test_dice_all_ci_hi",
              "test_dice_r3", "nodule_dice_all", "hd95_all", "assd_all", "runtime_min", "status"]:
        assert c in ms.columns and ms[c].notna().all(), c
    for m in FIVE:
        rn = f"{m}_all_patient_s42"
        for f in [f"summary_{rn}.json", f"per_sample_{rn}.csv", f"curves_{rn}.png", f"worst_cases_{rn}.png", f"probs_{rn}.npz"]:
            assert (Path(out) / f).exists(), f
        assert (Path(out) / f"best_{rn}.pt").exists() == (m == "full"), f"checkpoint policy wrong for {m}"
        ps = pd.read_csv(Path(out) / f"per_sample_{rn}.csv")
        for c in ["pred_area", "gt_area", "tp", "fp", "fn", "precision", "recall", "patient_id", "scan_id", "nodule_idx",
                  "slice_z", "n_readers", "mask_area", "dice", "iou", "hd95", "assd", "dice_bg_incl", "pix_acc"]:
            assert c in ps.columns, (m, c)
        tp, fp, fn = ps.tp.values, ps.fp.values, ps.fn.values
        assert np.allclose(ps.precision[tp + fp > 0], (tp / (tp + fp))[tp + fp > 0])
        assert np.allclose(ps.recall, tp / (tp + fn)) and (ps.gt_area == ps.mask_area).all()
        z = np.load(Path(out) / f"probs_{rn}.npz")
        S = summ(out, rn)
        assert z["probs"].dtype == np.float16 and z["probs"].shape == (len(ps), 64, 64) and z["gt"].shape == z["probs"].shape
        assert abs(float(z["threshold"]) - S["val"]["best_threshold"]) < 1e-6
        assert (z["gt"].reshape(len(ps), -1).sum(1) == ps.gt_area.values).all()
        assert list(z["patient_id"]) == list(ps.patient_id) and list(z["slice_z"]) == list(ps.slice_z)
        assert S["config"]["multi_model"] is True and S["config"]["models_in_commit"] == FIVE
        assert S["training"]["safeguard"]["restores"] == 0
    assert ns["RUN_NAME"] == "unet3plus_all_patient_s42"               # last run exposed in the namespace
    assert not list(Path(out).glob("errors_*.txt"))
    return {"unet": {k: summ(out, "unet_all_patient_s42")["training"]["history"][k] for k in ["train_loss", "val_dice"]},
            "unet_dice": summ(out, "unet_all_patient_s42")["test"]["all"]["dice"]["mean"]}


def case_single_unet(data, out):
    run_nb(dict(BASE, MODELS=None, MODEL="unet", DATA_DIR=data, OUT_DIR=out))
    S = summ(out, "unet_all_patient_s42")
    assert (Path(out) / "best_unet_all_patient_s42.pt").exists()      # single mode always keeps its checkpoint
    assert S["config"]["multi_model"] is False
    return {"unet": {k: S["training"]["history"][k] for k in ["train_loss", "val_dice"]}, "unet_dice": S["test"]["all"]["dice"]["mean"]}


def case_fail(data, out):
    def patch(ns):
        real = ns["build_model"]
        def build_model(cfg, verbose=True):
            if cfg["model_name"] == "backbone_only": raise RuntimeError("injected failure for testing")
            return real(cfg, verbose)
        ns["build_model"] = build_model
    ns = run_nb(dict(BASE, MODELS=["unet", "backbone_only", "unet3plus"], DATA_DIR=data, OUT_DIR=out), patch)
    ms = pd.read_csv(Path(out) / "models_summary.csv")
    assert list(ms["status"]) == ["ok", "failed", "ok"], ms
    err = (Path(out) / "errors_backbone_only_all_patient_s42.txt").read_text()
    assert "Traceback" in err and "injected failure for testing" in err
    assert not (Path(out) / "summary_backbone_only_all_patient_s42.json").exists()
    assert (Path(out) / "summary_unet3plus_all_patient_s42.json").exists()
    return {}


def case_budget(data, out):
    ns = run_nb(dict(BASE, MODELS=["unet", "unet3plus"], EPOCHS=3, TOTAL_BUDGET_MINUTES=0.05, EVAL_RESERVE_MINUTES=0,
                     DATA_DIR=data, OUT_DIR=out))
    ms = pd.read_csv(Path(out) / "models_summary.csv")
    assert list(ms["status"]) == ["ok", "skipped_budget"], ms
    sg = summ(out, "unet_all_patient_s42")["training"]["safeguard"]
    assert sg["stopped_early"] and sg["stop_reason"] == "time budget"
    assert summ(out, "unet_all_patient_s42")["training"]["history"]["epochs_completed"] == 1
    assert "budget" in ms.loc[1, "error"]
    return {}


def _bn_nan_hook(when):
    import torch
    state = {"n": 0}
    def hook(model, ep, step):
        if when(ep, step, state):
            bn = next(m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d))
            bn.running_var.fill_(float("nan")); state["n"] += 1
    return hook, state


def case_nan_once(data, out):
    hook, st = _bn_nan_hook(lambda ep, step, s: ep == 1 and step == 1 and s["n"] == 0)
    run_nb(dict(BASE, MODELS=None, MODEL="unet", EPOCHS=3, DATA_DIR=data, OUT_DIR=out), lambda ns: ns.update(TRAIN_STEP_HOOK=hook))
    S = summ(out, "unet_all_patient_s42"); H = S["training"]["history"]; sg = S["training"]["safeguard"]
    assert st["n"] == 1 and sg["restores"] == 1 and not sg["stopped_early"], sg
    ev = sg["events"][0]
    assert ev["action"] == "restore" and ev["epoch"] == 2 and ev["restored_to_epoch"] == 1 and "running_var" in ev["reason"], ev
    assert H["epochs_completed"] == 3 and abs(sg["lr_mult_final"] - 0.5) < 1e-12
    exp = [1e-3, 1e-3 * (1 + math.cos(math.pi / 3)) / 2 * 0.5, 1e-3 * (1 + math.cos(2 * math.pi / 3)) / 2 * 0.5]
    assert np.allclose(H["lr"], exp, rtol=1e-6), (H["lr"], exp)          # LR halved and the cosine follows it
    assert all(np.isfinite(H["val_dice"]))
    return {}


def case_nan_always(data, out):
    hook, st = _bn_nan_hook(lambda ep, step, s: ep >= 1)
    run_nb(dict(BASE, MODELS=None, MODEL="unet", EPOCHS=3, DATA_DIR=data, OUT_DIR=out), lambda ns: ns.update(TRAIN_STEP_HOOK=hook))
    S = summ(out, "unet_all_patient_s42"); sg = S["training"]["safeguard"]
    assert sg["restores"] == 3 and sg["stopped_early"] and sg["stop_reason"].startswith("divergence"), sg
    assert [e["action"] for e in sg["events"]] == ["restore"] * 3 + ["stop"]
    assert abs(sg["lr_mult_final"] - 0.125) < 1e-12
    assert S["training"]["history"]["epochs_completed"] == 1 and S["training"]["best_epoch"] == 1
    assert (Path(out) / "per_sample_unet_all_patient_s42.csv").exists()            # evaluation still ran
    return {}


def case_skip_frac(data, out):
    import torch
    def patch(ns):
        Loss = ns["CompositeLoss"]; real = Loss.forward; state = {"calls": 0}
        def forward(self, out_, mask):
            state["calls"] += 1
            return torch.tensor(float("nan")) if state["calls"] <= 3 else real(self, out_, mask)
        Loss.forward = forward
    run_nb(dict(BASE, MODELS=None, MODEL="unet", EPOCHS=2, DATA_DIR=data, OUT_DIR=out), patch)
    sg = summ(out, "unet_all_patient_s42")["training"]["safeguard"]
    assert sg["restores"] == 1 and "skipped" in sg["events"][0]["reason"] and sg["events"][0]["restored_to_epoch"] == 0, sg
    assert summ(out, "unet_all_patient_s42")["training"]["history"]["epochs_completed"] == 2
    return {}


def case_val_collapse(data, out):
    def patch(ns):
        real = ns["val_dice_05"]; seq = iter([0.6, 0.05, 0.7, 0.8])
        ns["val_dice_05"] = lambda model, loader: (real(model, loader), next(seq))[1]
    run_nb(dict(BASE, MODELS=None, MODEL="unet", EPOCHS=3, DATA_DIR=data, OUT_DIR=out), patch)
    S = summ(out, "unet_all_patient_s42"); sg = S["training"]["safeguard"]
    assert sg["restores"] == 1 and "collapsed" in sg["events"][0]["reason"] and sg["events"][0]["epoch"] == 2, sg
    assert S["training"]["history"]["val_dice"] == [0.6, 0.7, 0.8]
    return {}


CASES = {k[5:]: v for k, v in globals().items() if k.startswith("case_")}


# ------------------------------------------------------------------------------------------------ driver
def spawn(case, data, out):
    t0 = time.time()
    p = subprocess.run([sys.executable, __file__, "--case", case, "--data", data, "--out", out],
                       capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
    if p.returncode != 0:
        return case, None, time.time() - t0, p.stdout[-4000:] + "\n" + p.stderr[-6000:]
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")][-1]
    return case, json.loads(line[7:]), time.time() - t0, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case"); ap.add_argument("--data"); ap.add_argument("--out")
    ap.add_argument("--work", default=str(ROOT / "tests" / "_work05mm"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()
    if args.case:
        import torch; torch.set_num_threads(1)
        os.makedirs(args.out, exist_ok=True)
        print("RESULT " + json.dumps(CASES[args.case](args.data, args.out))); return

    work = Path(args.work)
    if work.exists(): shutil.rmtree(work)
    work.mkdir(parents=True)
    data = T05.make_mock_dataset(work / "mock")
    res, fails = {}, []
    with ThreadPoolExecutor(args.jobs) as ex:
        futs = [ex.submit(spawn, c, data, str(work / c)) for c in CASES]
        for f in futs:
            c, r, dt, err = f.result()
            if r is None: fails.append(c); print(f"FAIL {c} ({dt:.0f}s)\n{err}")
            else: res[c] = r; print(f"ok   {c:14s} {dt:5.0f}s")
    assert not fails, fails

    a, b = res["multi5"]["unet"], res["single_unet"]["unet"]
    assert a == b and res["multi5"]["unet_dice"] == res["single_unet"]["unet_dice"], (a, b)
    print("isolation OK: unet inside the 5-model commit == unet alone (identical loss, val Dice and test Dice)")

    ns = run_section("AGG_DIRS = [", "PUB_DIRS", dict(AGG_DIRS=[str(work / "multi5")], AGG_OUT=str(work / "agg"),
                                                      PAIR_A="full_all_patient_s42", PAIR_B="unet_all_patient_s42"))
    assert len(ns["AGG"]) == 5 and ns["PAIRED"]["n_matched"] > 0
    print("aggregate section OK on multi-model outputs")

    # publication section, in a fresh namespace (no training variables), strict mode
    pub = work / "pub"
    ns = run_section("PUB_DIRS", None, dict(PUB_DIRS=[str(work / "multi5")], PUB_OUT=str(pub), PUB_STRICT=True))
    assert ns["PM"] == FIVE, ns["PM"]
    assert not ns["FAILED"], ns["FAILED"]
    figs = [f"F{i}" for i in range(1, 14)]
    assert sorted(ns["DONE"]) == sorted(["T1", "T2", "T3", "T4", "T5"] + figs), ns["DONE"]
    for t in ["t1_main_results", "t2_ablation", "t3_stratified", "t4_statistical_tests", "t5_efficiency",
              "t_f8_area_agreement", "t_f13_calibration"]:
        for ext in ["csv", "tex"]:
            assert (pub / "tables" / f"{t}.{ext}").exists(), (t, ext)
        tex = (pub / "tables" / f"{t}.tex").read_text()
        assert "\\toprule" in tex and "\\bottomrule" in tex and "\\begin{tabular}" in tex
    for f in ["F1_training_curves", "F2_threshold_sweep", "F3_dice_distribution", "F4_dice_cdf", "F5_hd95_assd", "F6_strata",
              "F7_paired_forest", "F8_area_agreement", "F9_efficiency_tradeoff", "F10_qualitative", "F11_failure_analysis",
              "F12_pixel_confusion", "F13_calibration"]:
        for ext in ["pdf", "png"]:
            p = pub / "figures" / f"{f}.{ext}"
            assert p.exists() and p.stat().st_size > 1000, p
    cap = (pub / "figures" / "captions.md").read_text()
    assert all(f"({k})" in cap for k in figs)
    t1 = pd.read_csv(pub / "tables" / "t1_main_results.csv"); assert len(t1) == 10      # 5 models x 2 test sets
    t4 = pd.read_csv(pub / "tables" / "t4_statistical_tests.csv"); assert len(t4) == 8   # 4 models x 2 test sets
    t2 = pd.read_csv(pub / "tables" / "t2_ablation.csv"); assert len(t2) == 6
    assert max(ns["RECON"].values()) < 0.05, ns["RECON"]        # masks rebuilt from float16 probs match per_sample Dice
    # Holm / rank-biserial sanity
    h = ns["holm"]([0.01, 0.04, 0.03]); assert np.allclose(h, [0.03, 0.06, 0.06])
    assert ns["rank_biserial"]([1, 2, 3]) == 1.0 and ns["rank_biserial"]([-1, -2]) == -1.0
    print("publication section OK: 5 tables (+2 supplementary), 13 figures (PDF+PNG), captions.md")
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); sys.exit(1)
