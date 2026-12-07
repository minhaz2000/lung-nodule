#!/usr/bin/env python
"""CPU end-to-end test for notebooks/08_smr_reproduction/08_smr_unet_2x2.ipynb on a fake data_lidc.pickle.
Not part of the notebook. Usage (repo root):

    python tests/test_08_smr.py

The notebook's own code cells are executed (config overridden: CPU, 1 epoch, every split truncated to 16 images,
B = 200 bootstrap resamples) on a fake pickle with the structure of the real one (60 images of 128x128 in [0, 1],
4 masks each, 12 series_uid, `pixel_spacing`; dict insertion order != sorted key order) and fake released samplers
(pickled SubsetRandomSampler objects with train/test and train/val overlap). SMR-UNet's own code is needed: the notebook
clones it into tests/_work08/smr (network) unless SMR_CLONE points to an existing clone.

Checks
  data     keys in dict order; union label == max of the 4 masks == SMR-UNet's own bingji(); n_readers; check-against
           values (computed independently here) pass, and a wrong expected value raises.
  splits   scan-wise split: no series_uid / index / scan in two sets, every image used; split JSON written; released
           sampler overlap counts == counts computed independently here.
  metrics  dice_soft / dice_hard05 / iou_* / 05's fast_dice on hand-made masks: perfect -> 1, disjoint -> ~0.
  flips    TTA un-flipping on an asymmetric mask: every mapped-back view == input (identity model), a view that is not
           mapped back != input; a deliberately wrong un-flip is caught by the notebook's own check; the flip
           diagnostic's TTA row == the val_th+tta column and its plain view == the val_th column.
  run      A1 + A2 for 1 epoch: summaries, per-image CSVs (columns, flags), logs, checkpoints, FS1 written.
  skip     SKIP_TRAINING=True + CKPT_DIR: identical per-image results.
  reeval   REEVAL_A1=True: A1 re-evaluated from the saved checkpoint, compared with the previous per-image CSV (all same).
  resume   1 epoch + RESUME to 2 epochs == 2 epochs in one go (same losses), sessions == 2.
  budget   a tiny TIME_BUDGET_HOURS stops training cleanly after epoch 1 with a resume file and no summary.
  timing   CPU seconds per training epoch (tiny subset) and per batch of 16 (fwd + bwd) for the GPU estimate.
"""
import contextlib, io, json, os, pickle, shutil, sys, time, traceback
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NB08 = ROOT / "notebooks" / "08_smr_reproduction" / "08_smr_unet_2x2.ipynb"
WORK = ROOT / "tests" / "_work08"
N_IMG, N_SERIES, SIZE = 60, 12, 128
PER_IMAGE_COLS = ["run", "index", "key", "series_uid", "n_readers", "in_train_same_index", "in_train_same_scan",
                  "gt_px", "dice_soft", "dice_hard05", "iou_soft", "iou_hard05", "dice_strict_val_th",
                  "dice_strict_val_th_tta", "dice_strict_val_th_cc", "dice_strict_val_th_tta_cc"]


# ------------------------------------------------------------------------------------------------ fake data
def make_fake_data(base, n=N_IMG, n_series=N_SERIES, seed=0):
    """Fake data_lidc.pickle + fake released samplers. Returns (pickle path, sampler dir, data dict, sampler idx, truth)."""
    import torch
    from torch.utils.data import SubsetRandomSampler
    rng = np.random.default_rng(seed)
    base = Path(base); base.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    series = np.array([f"1.3.6.1.4.1.14519.5.2.1.fake.{i % n_series:04d}" for i in range(n)])
    rng.shuffle(series)
    readers = np.array([1 + (i % 4) for i in range(n)]); rng.shuffle(readers)
    data = {}
    order = rng.permutation(n)                      # insertion order != sorted key order
    for i in range(n):
        k = f"LIDC-fake-{order[i]:04d}_slice{int(rng.integers(0, 300))}"
        cy, cx, r = rng.integers(40, 88), rng.integers(40, 88), rng.integers(5, 15)
        disc = ((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r)
        img = np.clip(0.2 + 0.1 * rng.standard_normal((SIZE, SIZE)) + 0.5 * disc, 0, 1).astype(np.float64)
        masks = [np.zeros((SIZE, SIZE), np.uint8) for _ in range(4)]
        for slot in rng.choice(4, readers[i], replace=False):
            dy, dx, dr = rng.integers(-2, 3), rng.integers(-2, 3), rng.integers(-2, 3)
            masks[slot] = (((yy - cy - dy) ** 2 + (xx - cx - dx) ** 2) <= (r + dr) ** 2).astype(np.uint8)
        data[k] = {"image": img, "masks": masks, "series_uid": series[i], "pixel_spacing": 0.703125}
    pkl = base / "data_lidc.pickle"
    with open(pkl, "wb") as f:
        pickle.dump(data, f)
    perm = rng.permutation(n)
    idx = {"train": perm[:24].tolist(), "val": perm[24:30].tolist() + perm[:4].tolist(),   # val overlaps train
           "test": perm[30:36].tolist() + perm[4:8].tolist()}                               # test overlaps train
    sdir = base / "sampler"; sdir.mkdir(exist_ok=True)
    for s, ix in idx.items():
        torch.save(SubsetRandomSampler(ix), sdir / f"{s}_sampler.pth")
    truth = independent_truth(data, idx)
    return pkl, sdir, data, idx, truth


def independent_truth(data, idx):
    """Check-against values computed here, without the notebook's code."""
    vals = list(data.values()); n = len(vals)
    series = np.array([v["series_uid"] for v in vals])
    nr = np.array([sum(int(np.asarray(m).any()) for m in v["masks"]) for v in vals])
    tr, va, te = set(idx["train"]), set(idx["val"]), set(idx["test"])
    tr_scans = {series[i] for i in tr}
    return {"n_images": n, "image_size": [SIZE, SIZE], "n_series_uid": int(len(set(series))),
            "images_per_n_readers": {int(k): int((nr == k).sum()) for k in sorted(set(nr))}, "empty_union_masks": 0,
            "sizes": [len(idx["train"]), len(idx["val"]), len(idx["test"])],
            "test_in_train_same_index": len(te & tr), "test_in_train_same_scan": sum(series[i] in tr_scans for i in idx["test"]),
            "images_in_no_set": n - len(tr | va | te), "val_in_train_same_index": len(va & tr),
            "val_in_test_same_index": len(va & te)}


# ------------------------------------------------------------------------------------------------ runner
def code_cells(path):
    nb = json.load(open(path))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def run_nb(path, overrides, stop_after=None, patch=None, quiet=False):
    """Execute the config cell, apply overrides, then every other code cell (up to the one containing stop_after)."""
    cells = code_cells(path)
    i_cfg = next(i for i, c in enumerate(cells) if "CONFIG (edit per run)" in c)
    ns = {"__name__": "__main__"}
    exec(compile(cells[i_cfg], "<config>", "exec"), ns)
    ns.update(overrides)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext():
        for i in range(i_cfg + 1, len(cells)):
            exec(compile(cells[i], f"<{path.stem} cell {i}>", "exec"), ns)
            if patch is not None: patch(ns, cells[i])
            if stop_after and stop_after in cells[i]: break
    ns["_stdout"] = buf.getvalue()
    return ns


def smr_clone_dir():
    return Path(os.environ["SMR_CLONE"]) if os.environ.get("SMR_CLONE") else WORK / "smr"


def base_overrides(out, pkl, sdir, truth, **kw):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    o = dict(OUT_DIR=str(out), PICKLE_PATH=str(pkl), SAMPLER_DIR=str(sdir), SMR_DIR=str(smr_clone_dir()),
             EXPECTED=dict(truth), EPOCHS=1, NUM_WORKERS=0, N_BOOT=200, DEBUG_MAX_PER_SPLIT=16, RESUME=False)
    o.update(kw)
    return o


# ------------------------------------------------------------------------------------------------ checks
def check_data(ns, data):
    keys = list(data.keys())
    assert ns["KEYS"] == keys, "KEYS must follow the pickle's dict order"
    sys.path.insert(0, ns["SMR_CODE_DIR"])
    from load_LIDC_data import bingji                     # SMR-UNet's own (pixel-loop) union
    for i, k in enumerate(keys):
        m = np.asarray(data[k]["masks"])
        assert np.array_equal(ns["LABELS"][i], m.max(0)), f"union label != max of the 4 masks at {i}"
        if i < 5:
            assert np.array_equal(ns["LABELS"][i], bingji(*[x.astype(float) for x in m]).astype(np.uint8)), "!= bingji"
        assert ns["N_READERS"][i] == int((m.reshape(4, -1) > 0).any(1).sum())
        assert np.array_equal(ns["IMAGES"][i], data[k]["image"].astype(np.float32))
    try:
        ns["EXPECTED"]["n_images"] = N_IMG + 1
        ns["check_expected"]("n_images", N_IMG)
        raise RuntimeError("check_expected did not raise on a wrong expected value")
    except AssertionError:
        pass
    finally:
        ns["EXPECTED"]["n_images"] = N_IMG
    print("  data: dict order, union == max == bingji, n_readers, check_expected - OK")


def check_splits(ns, out, idx, truth):
    sp = json.load(open(Path(out) / "splits_scanwise_seed42.json"))
    series = ns["SERIES"]
    S = {k: set(v) for k, v in sp["series_uid"].items()}; I = {k: set(v) for k, v in sp["indices"].items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not S[a] & S[b] and not I[a] & I[b], (a, b)
        assert not {series[i] for i in I[a]} & {series[i] for i in I[b]}, (a, b)
    assert sorted(I["train"] | I["val"] | I["test"]) == list(range(N_IMG))
    assert len(S["train"]) + len(S["val"]) + len(S["test"]) == N_SERIES
    for k in I: assert {series[i] for i in I[k]} == S[k]
    st = json.load(open(Path(out) / "sampler_overlap_A1.json"))
    for k, v in truth.items():
        if k in st: assert st[k] == v, (k, st[k], v)
    assert ns["A1_IDX"] == {k: list(v) for k, v in idx.items()}
    print(f"  splits: scan-wise {[len(S[k]) for k in ['train', 'val', 'test']]} series, disjoint, all images used; "
          f"sampler overlaps == independent counts - OK")


def check_metrics(ns):
    yy, xx = np.mgrid[:SIZE, :SIZE]
    a = (((yy - 40) ** 2 + (xx - 40) ** 2) <= 100)[None]; b = (((yy - 90) ** 2 + (xx - 90) ** 2) <= 100)[None]
    af = a.astype(np.float32)
    for f in ["dice_soft_np", "dice_hard05_np", "iou_soft_np", "iou_hard05_np"]:
        assert abs(ns[f](af, a)[0] - 1) < 1e-9, f
        assert ns[f](af, b)[0] < 1e-6, f
    assert ns["fast_dice"](a, a)[0] == 1.0 and ns["fast_dice"](a, b)[0] < 0.01
    p = np.full((1, SIZE, SIZE), 0.6, np.float32)          # soft vs hard differ on a constant 0.6 map
    assert abs(ns["dice_hard05_np"](p, a)[0] - 2 * a.sum() / (SIZE * SIZE + a.sum())) < 1e-6
    assert ns["dice_soft_np"](p, a)[0] < ns["dice_hard05_np"](p, a)[0]
    import torch
    t = torch.from_numpy(a.astype(np.float32))
    bm = ns["batch_metrics"](torch.full_like(t, 20.0) * (2 * t - 1), t)   # logits +-20 -> perfect
    assert all(abs(v - 1) < 1e-6 for v in bm.values()), bm
    print("  metrics: perfect -> 1, disjoint -> ~0 (soft, hard05, IoU, fast_dice, batch metrics) - OK")


def check_flips(ns):
    import torch
    # asymmetric (L-shaped, off-centre) mask; an identity "model" must come back unchanged from every view and from TTA
    m = torch.zeros(3, 1, SIZE, SIZE); m[:, :, 20:70, 10:22] = 1; m[:, :, 58:70, 10:60] = 1; m[2, :, 100:110, 90:120] = 1
    assert not torch.equal(m, m.flip(-1)) and not torch.equal(m, m.flip(-2)) and not torch.equal(m, m.flip((-1, -2)))
    x = (2 * m - 1) * 10; ident = lambda z: z
    for v in ns["FLIPS"]:
        assert torch.equal(ns["view_probs"](ident, x, v), torch.sigmoid(x)), v
    assert torch.allclose(ns["tta_probs"](ident, x, True), torch.sigmoid(x), atol=1e-7)
    P = ns["predict_indices"](ident, lambda ix: x[ix], [0, 1, 2], tta=True, batch_size=2)
    assert np.allclose(P, torch.sigmoid(x).numpy()[:, 0], atol=1e-7)
    # a broken un-flip (output flipped back on the other axis) must be caught by the notebook's check
    good = ns["view_probs"]
    def bad(logits_fn, x, view, map_back=True):
        d = ns["FLIPS"][view]; p = torch.sigmoid(logits_fn(ns["_flip"](x, d)).float())
        wrong = {(): (), (-1,): (-2,), (-2,): (-1,), (-1, -2): (-1, -2)}[d]
        return ns["_flip"](p, wrong) if map_back else p
    ns["view_probs"] = bad
    try:
        ns["check_flip_roundtrip"](); raise RuntimeError("a wrong un-flip was not detected")
    except AssertionError:
        pass
    finally:
        ns["view_probs"] = good
    print("  flips: asymmetric-mask round trip exact for every view and TTA; broken un-flip detected - OK")


def check_diag(out, run, prefix):
    d = pd.read_csv(Path(out) / f"flip_diagnostic_{prefix}_{run}.csv")
    ps = pd.read_csv(Path(out) / f"per_image_{prefix}_{run}.csv")
    assert d["view"].tolist() == ["none", "hflip", "vflip", "hvflip", "hflip", "vflip", "hvflip", "TTA mean of 4 views"]
    assert d["mapped_back"].tolist() == [True] * 4 + [False] * 3 + [True]
    tta = d[d.view == "TTA mean of 4 views"].iloc[0]; none = d[(d.view == "none")].iloc[0]
    assert abs(tta["dice@val_th"] - ps["dice_strict_val_th_tta"].mean()) < 1e-6
    assert abs(none["dice@val_th"] - ps["dice_strict_val_th"].mean()) < 1e-3
    S = json.load(open(Path(out) / f"summary_{prefix}_{run}.json"))
    assert len(S["flip_diagnostic"]["rows"]) == 8 and S["flip_diagnostic"]["max_abs_diff_batch_vs_batch1"] < 1e-4


def check_outputs(out, runs, prefix, ns):
    out = Path(out)
    for r in runs:
        S = json.load(open(out / f"summary_{prefix}_{r}.json"))
        ps = pd.read_csv(out / f"per_image_{prefix}_{r}.csv")
        assert list(ps.columns) == PER_IMAGE_COLS, list(ps.columns)
        sp = ns["get_split"](ns["PROTOCOL_OF"][r])
        assert ps["index"].tolist() == list(sp["test"])
        assert ps["in_train_same_index"].tolist() == [i in set(sp["train"]) for i in sp["test"]]
        tr_scans = {ns["SERIES"][i] for i in sp["train"]}
        assert ps["in_train_same_scan"].tolist() == [ns["SERIES"][i] in tr_scans for i in sp["test"]]
        assert ps["n_readers"].tolist() == [int(ns["N_READERS"][i]) for i in sp["test"]]
        assert ps["key"].tolist() == [ns["KEYS"][i] for i in sp["test"]]
        assert abs(S["their_reporting"]["dice_soft"]["mean"] - ps["dice_soft"].mean()) < 1e-9
        assert abs(S["strict"]["rows"]["val_th+tta+cc"]["all"]["mean"] - ps["dice_strict_val_th_tta_cc"].mean()) < 1e-9
        assert S["strict"]["threshold"] in S["strict"]["threshold_grid"]
        assert set(S["strict"]["rows"]) == {"val_th", "val_th+tta", "val_th+cc", "val_th+tta+cc"}
        assert set(S["strict"]["rows"]["val_th"]["by_readers"]) == {"1", "2", "3", "4", ">=3"}
        assert S["metric_note"] and S["compat_fixes"] and S["smr_commit"]
        for c in ["dice_soft", "dice_hard05", "dice_strict_val_th_tta_cc"]:
            assert ps[c].between(0, 1).all(), c
        if S["protocol"] == "scanwise":
            assert S["same_index_split"] is None and not ps["in_train_same_index"].any() and not ps["in_train_same_scan"].any()
        else:
            L = S["same_index_split"]
            assert L["in_train_same_index"]["also_in_train"]["n"] == int(ps["in_train_same_index"].sum())
            assert L["strict_row_used"] == "val_th"
            sub = ps[ps["in_train_same_index"]]
            assert abs(L["in_train_same_index"]["also_in_train"]["dice_strict_val_th"]["mean"] - sub["dice_strict_val_th"].mean()) < 1e-9
            assert "dice_strict_val_th_tta_cc" not in L["in_train_same_index"]["also_in_train"]
        check_diag(out, r, prefix)
    print(f"  outputs {prefix} {runs}: summaries, per-image CSVs (columns, flags, keys), CI blocks - OK")


def benchmark_cpu(ns, reps=2):
    """Seconds per training step (fwd + bwd + Adam) of SMR-UNet on a batch of 16 at 128x128, on this CPU."""
    import torch
    torch.manual_seed(0)
    m = ns["SMRUNet"].Unet(1, 1); crit = ns["BCEDiceLoss"](); opt = torch.optim.Adam(m.parameters(), lr=1e-5)
    x = torch.rand(16, 1, SIZE, SIZE); y = (torch.rand(16, SIZE, SIZE) > 0.9).float()
    ts = []
    for _ in range(reps + 1):
        t0 = time.time(); loss = crit(torch.squeeze(m(x)), y); opt.zero_grad(); loss.backward(); opt.step()
        ts.append(time.time() - t0)
    return float(np.mean(ts[1:]))


# ------------------------------------------------------------------------------------------------ main
def prepare(work=WORK):
    if work.exists():
        for p in work.iterdir():
            if p.name != "smr": shutil.rmtree(p) if p.is_dir() else p.unlink()
    work.mkdir(parents=True, exist_ok=True)
    return make_fake_data(work / "data")


def run_08_main(work, pkl, sdir, truth, quiet=False):
    t0 = time.time()
    ns = run_nb(NB08, base_overrides(work / "out_main", pkl, sdir, truth), quiet=quiet)
    return ns, time.time() - t0


def main():
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    t_all = time.time()
    pkl, sdir, data, idx, truth = prepare()
    print(f"fake data: {N_IMG} images, {N_SERIES} series_uid, samplers {truth['sizes']}")

    print("\n[run] A1 + A2, 1 epoch, splits truncated to 16 images")
    ns, dt = run_08_main(WORK, pkl, sdir, truth)
    out = WORK / "out_main"
    check_data(ns, data); check_splits(ns, out, idx, truth); check_metrics(ns); check_flips(ns)
    check_outputs(out, ["A1", "A2"], "smr", ns)
    for f in ["log_smr_A1.csv", "log_smr_A2.csv", "best_smr_A1.pt", "best_smr_A2.pt", "resume_smr_A1.pt",
              "resume_smr_A2.pt", "FS1_smr_protocol.png", "smr_commit.txt", "splits_scanwise_seed42.json",
              "sampler_overlap_A1.json"]:
        assert (out / f).is_file(), f
    assert abs(ns["SMR_PARAMS"] / 1e6 - 126.1) < 0.05, ns["SMR_PARAMS"]
    log = pd.read_csv(out / "log_smr_A1.csv")
    n_tr = len(ns["get_split"]("their")["train"])
    ep_s = float(log["epoch_time_s"].iloc[0])
    print(f"  run A1+A2 (incl. evaluation) took {dt:.0f} s")

    print("\n[skip] SKIP_TRAINING=True, CKPT_DIR = the run above")
    run_nb(NB08, base_overrides(WORK / "out_skip", pkl, sdir, truth, SKIP_TRAINING=True, CKPT_DIR=str(out)), quiet=True)
    for r in ["A1", "A2"]:
        a = pd.read_csv(out / f"per_image_smr_{r}.csv"); b = pd.read_csv(WORK / "out_skip" / f"per_image_smr_{r}.csv")
        pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-6)
    print("  identical per-image results - OK")

    print("\n[reeval] REEVAL_A1=True, REEVAL_DIR = the run above")
    ns_e = run_nb(NB08, base_overrides(WORK / "out_reeval", pkl, sdir, truth, REEVAL_A1=True, REEVAL_DIR=str(out)), quiet=True)
    assert ns_e["RUNS"] == ["A1"] and ns_e["SKIP_TRAINING"] and list(ns_e["SUMMARIES"]) == ["A1"]
    cmp_ = pd.read_csv(WORK / "out_reeval" / "reeval_vs_previous_smr_A1.csv")
    assert len(cmp_) == 8 and (cmp_["status"] == "same").all(), cmp_
    assert not (WORK / "out_reeval" / "log_smr_A1.csv").exists()          # nothing was trained
    print("  A1 re-evaluated from the checkpoint; all 8 Dice/IoU columns equal the previous CSV - OK")

    print("\n[resume] 1 epoch, then RESUME=True to 2 epochs  vs  2 epochs in one go (A1)")
    r1 = WORK / "out_resume"; shutil.copytree(out, r1)
    ns_r = run_nb(NB08, base_overrides(r1, pkl, sdir, truth, RUNS=["A1"], EPOCHS=2, RESUME=True), quiet=True)
    assert "RESUMED from" in ns_r["_stdout"], "resume file not used"
    run_nb(NB08, base_overrides(WORK / "out_2ep", pkl, sdir, truth, RUNS=["A1"], EPOCHS=2), quiet=True)
    la, lb = pd.read_csv(r1 / "log_smr_A1.csv"), pd.read_csv(WORK / "out_2ep" / "log_smr_A1.csv")
    assert len(la) == len(lb) == 2
    cols = ["train_loss", "train_dice_soft", "val_loss", "val_dice_soft"]
    assert np.allclose(la[cols].values, lb[cols].values, rtol=1e-4, atol=1e-6), (la[cols], lb[cols])
    st = torch.load(r1 / "resume_smr_A1.pt", map_location="cpu", weights_only=False)["state"]
    assert st["sessions"] == 2 and st["epoch"] == 2 and st["finished"]
    print("  resumed run == uninterrupted run (losses and val Dice of both epochs), sessions == 2 - OK")

    print("\n[budget] TIME_BUDGET_HOURS tiny, EPOCHS=3 (A1)")
    ns_b = run_nb(NB08, base_overrides(WORK / "out_budget", pkl, sdir, truth, RUNS=["A1", "A2"], EPOCHS=3,
                                       TIME_BUDGET_HOURS=1e-6, EVAL_RESERVE_MIN=0), quiet=True)
    assert "WARNING: the estimate for all runs" in ns_b["_stdout"] and "will stop after epoch" in ns_b["_stdout"]
    assert "TIME_BUDGET_HOURS=1e-06 reached after epoch 1" in ns_b["_stdout"]
    assert (WORK / "out_budget" / "resume_smr_A1.pt").is_file()
    assert not (WORK / "out_budget" / "summary_smr_A1.json").exists() and "A2" not in ns_b["SUMMARIES"]
    print("  warning printed, clean stop after epoch 1, resume file kept, no summary - OK")

    print("\n[timing]")
    step = benchmark_cpu(ns)
    print(f"  CPU ({os.cpu_count()} cores): one training epoch on {n_tr} images = {ep_s:.1f} s "
          f"({ep_s / n_tr:.2f} s/image, incl. validation of {len(ns['get_split']('their')['val'])} images)")
    print(f"  CPU: one training step, batch 16 at 128x128 (fwd + bwd + Adam) = {step:.1f} s "
          f"-> a 9,057-image epoch would take ~{step * 9057 / 16 / 3600:.1f} h on this CPU")
    print(f"\nALL 08 CHECKS PASSED in {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); sys.exit(1)
