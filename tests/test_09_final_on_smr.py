#!/usr/bin/env python
"""CPU end-to-end test for notebooks/08_smr_reproduction/09_final_model_on_smr_data.ipynb. Not part of the notebook.

    python tests/test_09_final_on_smr.py

Uses the fake data_lidc.pickle and fake samplers of tests/test_08_smr.py. Runs notebook 08 (A1, A2) and then notebook 09
(B1, B2) in the same output folder, 1 epoch each, CPU, every split truncated to 16 images, B = 200. ImageNet weights
cannot be downloaded offline, so efficientnet_b0 is built with weights=None (same architecture), as in the 05-07 tests.

Checks
  code     the shared cells (data, splits, compatibility fix, metrics/evaluation) are identical in 08 and 09; notebook
           05's model/loss/training cells appear verbatim in 09; 09's augmentation lines == 05's ROISet lines.
  data     union label == max of the 4 masks; scan-wise split disjoint; 09 found 08's split JSON and it is identical;
           a tampered split JSON is refused.
  model    backbone_only builds (no Mamba, no Transformer, EfficientNet-B0 requested with ImageNet weights) and runs at
           128x128; input channel 2 == 05's sobel_np of the image; pos_weight == neg/pos of the run's own train split.
  metrics  perfect -> 1, disjoint -> ~0 (shared functions).
  outputs  summary_final_B1/B2.json, per_image_final_B1/B2.csv (same columns as 08), checkpoints, logs,
           t_smr_2x2.csv (rows A1, A2, B1, B2) and FS2_2x2.png.
  skip     SKIP_TRAINING=True + CKPT_DIR gives identical per-image results.
"""
import json, os, shutil, sys, time, traceback
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_08_smr as T08                       # noqa: E402  (fake data, runner, shared checks)
import test_05_unified_experiments as T05       # noqa: E402  (offline efficientnet patch)

NB08, NB09 = T08.NB08, ROOT / "notebooks" / "08_smr_reproduction" / "09_final_model_on_smr_data.ipynb"
NB05 = ROOT / "notebooks" / "05_unified_ablation.ipynb"
WORK = ROOT / "tests" / "_work09"


def patch_effnet(ns, cell):
    if "from torchvision.models import efficientnet_b0" in cell:
        T05._patch_effnet(ns)


def check_code():
    c08, c09 = T08.code_cells(NB08), T08.code_cells(NB09)
    sh08 = [c for c in c08 if c.startswith("# ==== SHARED CELL")]
    sh09 = [c for c in c09 if c.startswith("# ==== SHARED CELL")]
    assert len(sh08) == 5 and sorted(sh08) == sorted(sh09), "shared cells differ between 08 and 09"
    c05 = T08.code_cells(NB05)
    for marker in ["class ResConv(nn.Module):", "class LightHybridUNet3p(nn.Module):", "def build_model(cfg, verbose=True):",
                   "class CompositeLoss(nn.Module):", "def train_run(cfg, loaders, save_ckpt=True):"]:
        src = next(c for c in c05 if marker in c)
        assert src in c09, f"05 cell '{marker}' is not copied verbatim into 09"
    roiset = next(c for c in c05 if "class ROISet(Dataset):" in c)
    aug = roiset[roiset.index("        if s.train:"):roiset.index("        return {")]
    assert aug in next(c for c in c09 if "class ArraySet(Dataset):" in c), "augmentation differs from 05's ROISet"
    for name in ["def sobel_np(img01):", "def coll(b):", "def seed_everything(seed):", "def worker_init_fn(worker_id):"]:
        a = next(c for c in c05 if name in c); b = next(c for c in c09 if name in c)
        fa = a[a.index(name):].split("\n\n")[0]; assert fa in b, name
    print(f"  code: {len(sh08)} shared cells identical in 08/09; 05 model, loss, training, augmentation verbatim - OK")


def check_model_and_input(ns, truth):
    import torch
    cfg = ns["make_cfg"]("B1")
    assert cfg["arch"] == "hybrid" and not cfg["use_mamba"] and not cfg["use_transformer"] and cfg["pretrained_backbone"]
    assert cfg["imagenet_weights"] and cfg["in_channels"] == 2 and cfg["epochs"] == 1
    m = ns["build_model"](cfg, verbose=False).eval()
    assert ns["_WEIGHTS_REQUESTED"] and all(ns["_WEIGHTS_REQUESTED"]), "ImageNet weights not requested"
    x = ns["final_input"]([0, 1, 2])
    assert x.shape == (3, 2, 128, 128)
    for k, j in enumerate([0, 1, 2]):
        assert np.array_equal(x[k, 0].numpy(), ns["IMAGES"][j])
        assert np.array_equal(x[k, 1].numpy(), ns["sobel_np"](ns["IMAGES"][j].astype(np.float32)))
    with torch.no_grad():
        o = m(x)
    assert o["out"].shape == (3, 1, 128, 128)
    n = sum(p.numel() for p in m.parameters())
    for run in ["B1", "B2"]:
        S = json.load(open(Path(ns["OUT_DIR"]) / f"summary_final_{run}.json"))
        tr = ns["get_split"](ns["PROTOCOL_OF"][run])["train"]
        pos = sum(int(ns["LABELS"][i].sum()) for i in tr); tot = len(tr) * 128 * 128
        assert abs(S["training"]["pos_weight"] - (tot - pos) / pos) < 1e-9, run
        assert S["params"] == n
    print(f"  model: backbone_only {n / 1e6:.2f}M params runs at 128x128; channel 2 == sobel_np; pos_weight from own "
          "train split - OK")


def main():
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    t_all = time.time()
    check_code()
    WORK.mkdir(parents=True, exist_ok=True)
    pkl, sdir, data, idx, truth = T08.prepare(WORK)
    out = WORK / "out"

    print("\n[08] A1 + A2, 1 epoch (inputs for the 2x2 table)")
    ns8 = T08.run_nb(NB08, T08.base_overrides(out, pkl, sdir, truth), quiet=True)
    T08.check_outputs(out, ["A1", "A2"], "smr", ns8)

    print("\n[09] B1 + B2, 1 epoch")
    t0 = time.time()
    ns = T08.run_nb(NB09, T08.base_overrides(out, pkl, sdir, truth), patch=patch_effnet)
    t09 = time.time() - t0
    T08.check_data(ns, data); T08.check_splits(ns, out, idx, truth)
    check_model_and_input(ns, truth)
    T08.check_outputs(out, ["B1", "B2"], "final", ns)
    for c in ["dice_soft_np", "dice_hard05_np", "fast_dice"]:
        assert ns[c] is not None
    yy, xx = np.mgrid[:128, :128]; a = (((yy - 40) ** 2 + (xx - 40) ** 2) <= 100)[None]
    b = (((yy - 90) ** 2 + (xx - 90) ** 2) <= 100)[None]
    assert abs(ns["dice_soft_np"](a.astype(np.float32), a)[0] - 1) < 1e-9 and ns["dice_soft_np"](a.astype(np.float32), b)[0] < 1e-6
    for f in ["best_final_B1.pt", "best_final_B2.pt", "log_final_B1.csv", "log_final_B2.csv", "t_smr_2x2.csv",
              "FS2_2x2.png", "curves_final_B1.png"]:
        assert (out / f).is_file(), f
    t = pd.read_csv(out / "t_smr_2x2.csv")
    assert t["run"].tolist() == ["A1", "A2", "B1", "B2"]
    for c in ["params", "protocol", "dice_soft", "dice_hard05", "strict_dice_ci", "readers_ge3_dice"]:
        assert c in t.columns and t[c].notna().all(), c
    assert t.loc[t.run == "A1", "params"].item() == ns8["SMR_PARAMS"]
    print(f"  outputs: B1/B2 summaries + per-image CSVs, checkpoints, logs, t_smr_2x2.csv (4 rows), FS2 - OK "
          f"(09 took {t09:.0f} s)")

    print("\n[split JSON] 09 re-run reads 08's JSON (identical); a tampered JSON is refused")
    ns_s = T08.run_nb(NB09, T08.base_overrides(out, pkl, sdir, truth), stop_after="# ==== SHARED CELL (identical in "
                      "notebooks 08 and 09): splits", patch=patch_effnet, quiet=True)
    assert "found and identical to the split rebuilt here" in ns_s["_stdout"]
    bad = WORK / "out_bad"; bad.mkdir(exist_ok=True)
    sp = json.load(open(out / "splits_scanwise_seed42.json"))
    sp["indices"]["train"], sp["indices"]["test"] = sp["indices"]["test"], sp["indices"]["train"]
    json.dump(sp, open(bad / "splits_scanwise_seed42.json", "w"))
    try:
        T08.run_nb(NB09, T08.base_overrides(bad, pkl, sdir, truth), stop_after="): splits", patch=patch_effnet, quiet=True)
        raise RuntimeError("tampered split JSON was accepted")
    except AssertionError as e:
        assert "differs from the split rebuilt here" in str(e)
    print("  OK")

    print("\n[skip] SKIP_TRAINING=True, CKPT_DIR = the run above")
    T08.run_nb(NB09, T08.base_overrides(WORK / "out_skip", pkl, sdir, truth, SKIP_TRAINING=True, CKPT_DIR=str(out)),
               patch=patch_effnet, quiet=True)
    for r in ["B1", "B2"]:
        pd.testing.assert_frame_equal(pd.read_csv(out / f"per_image_final_{r}.csv"),
                                      pd.read_csv(WORK / "out_skip" / f"per_image_final_{r}.csv"), check_exact=False, atol=1e-6)
    print("  identical per-image results - OK")
    print(f"\nALL 09 CHECKS PASSED in {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); sys.exit(1)
