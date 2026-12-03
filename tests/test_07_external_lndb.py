#!/usr/bin/env python
"""CPU test for 07_external_lndb.ipynb with mock LIDC + mock LNDb served by a local mock Zenodo API. Not part of the notebook.

    python tests/test_07_external_lndb.py --jobs 2

Checks
  unit   crops from 07 == crops from 01's process_scan (01 code executed with a pylidc stub) on the same synthetic volume,
         including a nodule at the volume edge (zero padding) and a 2-reader (union) and 3-reader (2 of 3) consensus;
         07's CROP_CFG == 01's CONFIG; the merge fallback (official LNDb rule) reproduces the mock merged GT.
  A      full notebook, SKIP_TRAINING=False, 1 epoch, 4 models: every output; lndb64 crops == 01 crops for every nodule.
  D      same as A but the mock LNDb masks/CTs are scrambled: checkpoints (md5) and thresholds identical to A
         -> no LNDb data influences any threshold or checkpoint choice.
  B      SKIP_TRAINING=True with CKPT_DIR = A's outputs: same thresholds and identical LNDb per-slice results as A.
  C      B re-run in the same folders: resumes without downloading any CT archive again.
  nogt   the record without trainNodules_gt.csv: the merge fallback gives the same lndb64/meta.csv as with it.
"""
import argparse, ast, hashlib, http.server, io, json, math, os, shutil, socketserver, subprocess, sys, threading, time
import traceback, types, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_05_unified_experiments as T05          # noqa: E402

NB07 = ROOT / "notebooks" / "07_external_lndb" / "07b_external_lndb_final.ipynb"
NB01 = ROOT / "notebooks" / "01_roi_preprocessing.ipynb"
MODELS = ["backbone_only", "unet3plus", "unet", "full"]


# ================================================================================================ mock LNDb
def _ellipsoid(shape, c, r):
    zz, yy, xx = np.ogrid[:shape[0], :shape[1], :shape[2]]
    return ((zz - c[0]) / r[0]) ** 2 + ((yy - c[1]) / r[1]) ** 2 + ((xx - c[2]) / r[2]) ** 2 <= 1


ORIGIN = (-100.0, -120.0, -200.0)


def rot_z(deg):
    c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (c, -s_, 0.0, s_, c, 0.0, 0.0, 0.0, 1.0)


def _direction(flip_x=False, oblique_deg=0.0):
    if flip_x: return (-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    return rot_z(oblique_deg) if oblique_deg else (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


def _write_mhd(path, arr_canon, spacing, flip_x=False, dtype=np.int16, oblique_deg=0.0, origin=ORIGIN):
    """Write the canonical voxel array; with flip_x the stored x order is reversed and the direction says so."""
    import SimpleITK as sitk
    a = np.flip(arr_canon, axis=2) if flip_x else arr_canon
    im = sitk.GetImageFromArray(np.ascontiguousarray(a.astype(dtype)))
    im.SetSpacing(tuple(float(s) for s in spacing)); im.SetOrigin(tuple(float(o) for o in origin))
    im.SetDirection(_direction(flip_x, oblique_deg))
    sitk.WriteImage(im, str(path), False)


def _world(zyx_canon, shape, spacing, flip_x=False, oblique_deg=0.0):
    """Canonical voxel index -> world (x, y, z) through the image geometry (origin + D @ (spacing * stored index))."""
    z, y, x = zyx_canon
    if flip_x: x = shape[2] - 1 - x
    D = np.array(_direction(flip_x, oblique_deg)).reshape(3, 3)
    return tuple(np.array(ORIGIN) + D @ (np.array(spacing) * np.array([x, y, z])))


def make_mock_lndb(root, seed=0, scramble=False, with_gt=True):
    """Synthetic LNDb record: data0.zip/data1.zip (CTs), testdata0.zip (no masks), masks.zip, trainset_csv.zip, allNods.csv,
    LNDbAcqParams.csv, help.txt. Returns (files dir, truth) where truth holds canonical volumes/masks for checks."""
    rng = np.random.default_rng(seed)
    root = Path(root); raw = root / "raw"; files = root / "files"
    for d in [raw / "ct", raw / "ct_test", raw / "masks", files]: d.mkdir(parents=True, exist_ok=True)
    per_rad, gt, alln, acq, cts, truth, chars = [], [], [], [], [], {}, []
    for lnd in range(1, 9):
        Z, Y, X = 26, 96, 96
        sp = (float(rng.choice([0.62, 0.7, 0.78])), 0.0, float(rng.choice([1.0, 1.25])))
        sp = (sp[0], sp[0], sp[2])                                     # (x, y, z) spacing, isotropic in-plane
        flip = lnd == 3
        obl = 3.0 if lnd == 6 else 0.0                                 # oblique direction matrix (3 degrees)
        ct = np.full((Z, Y, X), -1024, np.int16)
        body = _ellipsoid((Z, Y, X), (Z / 2, Y / 2, X / 2), (100, 44, 44))
        ct[body] = (-850 + rng.normal(0, 40, body.sum())).astype(np.int16)
        n_rads = int(rng.integers(1, 4)); rad_ids = list(range(1, n_rads + 1))
        masks = {r: np.zeros((Z, Y, X), np.uint8) for r in rad_ids}; next_f = {r: 1 for r in rad_ids}
        nods = []
        specs = [("big", 7.0), ("mid", 5.0), ("small", 0.8)]
        if lnd == 5: specs.append(("edge", 6.0))
        for k, (kind, r) in enumerate(specs):
            yx = {"big": (29, 29), "mid": (29, 67), "small": (67, 29), "edge": (4, 50)}[kind]   # well separated
            c = (int(rng.integers(6, Z - 6)), yx[0] + int(rng.integers(-3, 4)), yx[1] + int(rng.integers(-3, 4)))
            if kind == "edge": c = (Z // 2, 4, 50)                     # nodule touching the volume border -> padded crop
            readers = rad_ids if kind != "small" else rad_ids[:1]
            if kind == "mid" and len(rad_ids) == 3: readers = rad_ids[:2]
            rad_f = []
            for rr in readers:
                jit = rng.integers(-1, 2, 3) if kind != "small" else np.zeros(3, int)
                rad_r = (max(1.0, r / 2 + rng.uniform(-0.6, 0.6)), r + rng.uniform(-1, 1), r + rng.uniform(-1, 1))
                m = _ellipsoid((Z, Y, X), tuple(np.add(c, jit)), rad_r if kind != "small" else (0.6, 0.8, 0.8))
                fid = next_f[rr]; next_f[rr] += 1
                masks[rr][m & (masks[rr] == 0)] = fid
                # LNDb: centroid-only (< 3 mm) findings carry the volume of a 3-mm sphere and a tiny mask
                vol_mm3 = 4 * math.pi * 1.5 ** 3 / 3 if kind == "small" else float(m.sum() * sp[0] * sp[1] * sp[2])
                chars.append({"LNDbID": float(lnd), "RadID": float(rr), "FindingID": float(fid), "malignancy": float(rng.integers(1, 6)),
                              "sphericity": 3.0})
                wx, wy, wz = _world(np.argwhere(m).mean(0), (Z, Y, X), sp, flip, obl)
                per_rad.append({"LNDbID": lnd, "RadID": rr, "FindingID": fid, "x": wx, "y": wy, "z": wz,
                                "Nodule": 1, "Volume": vol_mm3, "Text": 4})
                rad_f.append((rr, fid, vol_mm3, (wx, wy, wz)))
                ct[m] = np.clip(ct[m] + 880, -1024, 3071)
            nods.append((kind, rad_f))
        # one non-nodule finding by radiologist 1 (no mask)
        fid = next_f[1]; next_f[1] += 1
        per_rad.append({"LNDbID": lnd, "RadID": 1, "FindingID": fid, "x": 30.0, "y": -60.0, "z": -180.0, "Nodule": 0,
                        "Volume": 14.137, "Text": 0})
        nods.append(("non", [(1, fid, 14.137, (30.0, -60.0, -180.0))]))
        for gi, (kind, rf) in enumerate(nods, 1):
            isnod = kind != "non"
            gt.append({"LNDbID": lnd, "RadID": ",".join(str(r) for r, *_ in rf), "RadFindingID": ",".join(str(f) for _, f, *_ in rf),
                       "FindingID": gi, "x": np.mean([p[3][0] for p in rf]), "y": np.mean([p[3][1] for p in rf]),
                       "z": np.mean([p[3][2] for p in rf]), "AgrLevel": len(rf) if isnod else 0, "Nodule": int(isnod),
                       "Volume": float(np.mean([p[2] for p in rf])) if isnod else 4 * math.pi * 1.5 ** 3 / 3, "Text": 4.0})
            alln.append({"LNDbID": lnd, "RadID": gt[-1]["RadID"], "RadFinding": gt[-1]["RadFindingID"], "FindingID": gi,
                         "Nodule": ",".join(["1" if isnod else "0"] * len(rf)), "x": gt[-1]["x"], "y": gt[-1]["y"], "z": gt[-1]["z"],
                         "Malignancy": float(rng.integers(1, 6)) if isnod else np.nan, "Where": "RadAnnotation"})
        if scramble:                                                   # different LNDb content, same file layout
            ct = np.flip(ct, axis=1).copy(); masks = {r: np.flip(m, axis=1).copy() for r, m in masks.items()}
        _write_mhd(raw / "ct" / f"LNDb-{lnd:04d}.mhd", ct, sp, flip, oblique_deg=obl)
        for r, m in masks.items():
            # scan 7: radiologist 1's mask is on a different grid (origin shifted 5 mm) -> whole scan must be rejected
            org = (ORIGIN[0] + 5.0, ORIGIN[1], ORIGIN[2]) if (lnd == 7 and r == 1) else ORIGIN
            _write_mhd(raw / "masks" / f"LNDb-{lnd:04d}_rad{r}.mhd", m, sp, flip, dtype=np.uint8, oblique_deg=obl, origin=org)
        acq.append({"LNDbID": lnd, "SliceThickness": sp[2], "PixelSpacing": f"['{sp[0]}', '{sp[1]}']"})
        cts.append({"LNDbID": lnd, "RadN": n_rads})
        truth[lnd] = {"ct": ct, "masks": masks, "spacing": sp}
    _write_mhd(raw / "ct_test" / "LNDb-0100.mhd", np.full((8, 32, 32), -1000, np.int16), (0.7, 0.7, 1.0))

    def zipdir(name, src, arc_prefix=""):
        with zipfile.ZipFile(files / name, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(src):
                z.write(p, arc_prefix + p.name)
    ctf = sorted((raw / "ct").iterdir())
    zipdir("data0.zip", [p for p in ctf if int(p.stem.split("-")[1]) <= 4])
    zipdir("data1.zip", [p for p in ctf if int(p.stem.split("-")[1]) > 4])
    zipdir("testdata0.zip", sorted((raw / "ct_test").iterdir()))
    zipdir("masks.zip", sorted((raw / "masks").iterdir()), "masks/")
    with zipfile.ZipFile(files / "trainset_csv.zip", "w") as z:
        z.writestr("trainNodules.csv", pd.DataFrame(per_rad).to_csv(index=False))
        if with_gt: z.writestr("trainNodules_gt.csv", pd.DataFrame(gt).to_csv(index=False))
        z.writestr("trainCTs.csv", pd.DataFrame(cts).to_csv(index=False))
    pd.DataFrame(alln).to_csv(files / "allNods.csv", index=False)
    pd.DataFrame(chars).to_csv(files / "chars_trainNodules.csv", index=False)
    pd.DataFrame(acq).to_csv(files / "LNDbAcqParams.csv", index=False)
    (files / "help.txt").write_text("mock LNDb record for tests\n")
    return files, truth, pd.DataFrame(gt), pd.DataFrame(per_rad), pd.DataFrame(chars)


# ================================================================================================ mock Zenodo
def serve_zenodo(files_dir):
    files_dir = Path(files_dir); log = []
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _redirect(self, loc):
            self.send_response(302); self.send_header("Location", loc); self.end_headers()
        def do_GET(self):
            log.append(self.path); base = f"http://127.0.0.1:{self.server.server_address[1]}"
            if self.path == "/api/records/6613713": return self._redirect("/api/records/4242")
            if self.path == "/api/records/4242/versions/latest": return self._redirect("/api/records/4242")
            if self.path == "/api/records/4242":
                fl = [{"key": p.name, "size": p.stat().st_size, "checksum": "md5:" + hashlib.md5(p.read_bytes()).hexdigest(),
                       "links": {"self": f"{base}/api/records/4242/files/{p.name}/content"}} for p in sorted(files_dir.iterdir())]
                body = json.dumps({"id": 4242, "doi": "10.0000/mock.4242", "metadata": {"title": "LNDb Dataset (mock)",
                                   "version": "mock", "license": {"id": "cc-by-4.0"}}, "files": fl,
                                   "links": {"self": f"{base}/api/records/4242", "latest": f"{base}/api/records/4242/versions/latest"}}).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
            if self.path.startswith("/api/records/4242/files/") and self.path.endswith("/content"):
                p = files_dir / self.path.split("/")[-2]; data = p.read_bytes(); rng = self.headers.get("Range")
                if rng:
                    start = int(rng.split("=")[1].split("-")[0]); data = data[start:]
                    self.send_response(206); self.send_header("Content-Range", f"bytes {start}-{start+len(data)-1}/{p.stat().st_size}")
                else:
                    self.send_response(200)
                self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data); return
            self.send_response(404); self.end_headers()
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), H); srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/api/records/6613713", log


# ================================================================================================ notebook helpers
def code_cells(nb):
    return ["".join(c["source"]) for c in json.load(open(nb))["cells"] if c["cell_type"] == "code"]


def run07(overrides):
    cells = code_cells(NB07)
    i_cfg = next(i for i, c in enumerate(cells) if "CONFIG (edit per run)" in c)
    ns = {"__name__": "__main__"}
    exec(compile(cells[i_cfg], "<config>", "exec"), ns); ns.update(overrides)
    for i in range(i_cfg + 1, len(cells)):
        exec(compile(cells[i], f"<07 cell {i}>", "exec"), ns)
        if "from torchvision.models import efficientnet_b0" in cells[i]:
            T05._patch_effnet(ns)
    return ns


def ns_with_07_crop_functions():
    """Execute only 07's crop/consensus cell (plus the globals it reads)."""
    import SimpleITK as sitk
    from scipy import ndimage
    cell = next(c for c in code_cells(NB07) if "def crops_from_consensus" in c)
    ns = {"np": np, "pd": pd, "os": os, "re": __import__("re"), "math": math, "sitk": sitk, "ndimage": ndimage,
          "MALIG": {}, "RAD_MALIG": {}, "THICK": {}, "PLACEHOLDER_VOL": 4 * math.pi * 1.5 ** 3 / 3, "__name__": "x"}
    exec(cell, ns); return ns


class _Ann:
    def __init__(self, mask_hwz, mal=3): self.mask = mask_hwz; self.malignancy = mal


def pylidc_stub():
    """Minimal pylidc.utils.consensus with pylidc's semantics: union bbox, mean over annotations >= clevel."""
    def consensus(cluster, clevel=0.5, pad=None):
        union = np.zeros_like(cluster[0].mask, bool)
        for a in cluster: union |= a.mask
        idx = np.where(union); bb = tuple(slice(int(i.min()), int(i.max()) + 1) for i in idx)
        return np.stack([a.mask[bb] for a in cluster], -1).mean(-1) >= clevel, bb, None
    pl = types.ModuleType("pylidc"); ut = types.ModuleType("pylidc.utils"); ut.consensus = consensus; pl.utils = ut
    sys.modules["pylidc"] = pl; sys.modules["pylidc.utils"] = ut


def ns_with_01_process_scan():
    from scipy import ndimage
    pylidc_stub()
    cell = next(c for c in code_cells(NB01) if "def process_scan" in c)
    ns = {"np": np, "ndimage": ndimage, "__name__": "x"}; exec(cell, ns); return ns


class _Scan:
    def __init__(self, vol_hwz, clusters): self.v, self.c = vol_hwz, clusters
    def to_volume(self, verbose=False): return self.v
    def cluster_annotations(self): return self.c


def config_01():
    cell = next(c for c in code_cells(NB01) if "CONFIG = {" in c)
    node = next(n for n in ast.parse(cell).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "CONFIG")
    return eval(compile(ast.Expression(node.value), "<cfg>", "eval"), {"SEED": 42})


# ================================================================================================ checks
def unit_checks():
    n07, n01 = ns_with_07_crop_functions(), ns_with_01_process_scan()
    c01 = config_01()
    for k in ["crop_size", "hu_min", "hu_max", "consensus_level", "min_mask_area"]:
        assert n07["CROP_CFG"][k] == c01[k], (k, n07["CROP_CFG"][k], c01[k])
    rng = np.random.default_rng(3)
    H, W, Z = 120, 110, 18
    vol = (rng.normal(-700, 200, (H, W, Z))).astype(np.int16)
    hwz = lambda c, r: _ellipsoid((H, W, Z), c, r)
    cases = {"3 readers (2 of 3)": [hwz((60, 50, 9), (7, 8, 4)), hwz((61, 51, 9), (8, 7, 4)), hwz((59, 49, 10), (6, 9, 3))],
             "2 readers (union)": [hwz((30, 80, 6), (6, 6, 3)), hwz((32, 82, 7), (7, 5, 3))],
             "1 reader at the border (padding)": [hwz((3, 106, 12), (8, 9, 3))]}
    for name, anns in cases.items():
        ref = n01["process_scan"](_Scan(vol, [[_Ann(m) for m in anns]]), dict(c01))[0]
        cm, bb = n07["lndb_consensus"](anns, 0.5)
        got = n07["crops_from_consensus"](vol, cm, bb, n07["CROP_CFG"])
        assert len(ref) == len(got) > 0, (name, len(ref), len(got))
        for a, b in zip(ref, got):
            assert a["slice_z"] == b["slice_z"] and a["mask_area"] == b["mask_area"]
            assert np.array_equal(a["img"], b["img"]) and np.array_equal(a["mask"], b["mask"]), name
            assert a["img"].dtype == b["img"].dtype == np.float32 and a["mask"].dtype == b["mask"].dtype == np.uint8
    # orientation: a flipped direction matrix is read back in canonical orientation
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        canon = rng.integers(-1000, 400, (6, 20, 24)).astype(np.int16)
        _write_mhd(Path(d) / "a.mhd", canon, (0.7, 0.7, 1.0), flip_x=True)
        v, sp, geo, _ = n07["read_volume"](str(Path(d) / "a.mhd"))
        assert np.array_equal(v, np.transpose(canon, (1, 2, 0))) and sp == (0.7, 0.7, 1.0) and geo["flipped_axes"] == [0]
    oblique_unit(n07)
    print("unit OK: 07 crops == 01 process_scan crops (2-of-3, union, border padding); CROP_CFG == 01 CONFIG; orientation")


def oblique_unit(n07):
    """Same voxel arrays written with an identity and a 3-degree oblique direction matrix -> identical crops/rows;
    a mask on a different grid -> the whole scan is rejected."""
    import tempfile
    rng = np.random.default_rng(5); Z, Y, X = 14, 80, 80; sp = (0.7, 0.7, 1.25)
    ct = (rng.normal(-800, 60, (Z, Y, X))).astype(np.int16); m1 = _ellipsoid((Z, Y, X), (7, 40, 38), (3, 8, 7))
    m2 = _ellipsoid((Z, Y, X), (7, 41, 39), (3, 7, 8)); ct[m1 | m2] = 40
    per_rad = pd.DataFrame([{"LNDbID": 9, "RadID": r, "FindingID": 1, "Nodule": 1, "Volume": 300.0} for r in (1, 2)])
    res = {}
    for name, deg, morg in [("identity", 0.0, ORIGIN), ("oblique3", 3.0, ORIGIN), ("mismatch", 0.0, (ORIGIN[0], ORIGIN[1] + 2.0, ORIGIN[2]))]:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); (d / "images").mkdir(); (d / "masks").mkdir()
            _write_mhd(d / "ct.mhd", ct, sp, oblique_deg=deg)
            _write_mhd(d / "r1.mhd", m1.astype(np.uint8), sp, dtype=np.uint8, oblique_deg=deg)
            _write_mhd(d / "r2.mhd", m2.astype(np.uint8), sp, dtype=np.uint8, oblique_deg=deg, origin=morg)
            wx, wy, wz = _world(np.argwhere(m1 | m2).mean(0), (Z, Y, X), sp, False, deg)
            nod = pd.DataFrame([{"FindingID": 1, "RadID": "1,2", "RadFindingID": "1,1", "AgrLevel": 2, "diam_eq_mm": 8.3,
                                 "x": wx, "y": wy, "z": wz}])
            rows, notes, info = n07["process_lndb_scan"](9, str(d / "ct.mhd"), nod, {1: str(d / "r1.mhd"), 2: str(d / "r2.mhd")},
                                                         per_rad, str(d))
            crops = [(np.load(d / r["image_path"])["img"], np.load(d / r["mask_path"])["mask"]) for r in rows]
            res[name] = (rows, notes, info, crops)
    (ri, _, ii, ci), (ro, _, io, co) = res["identity"][:4], res["oblique3"][:4]
    assert len(ri) == len(ro) > 0 and not ii["oblique"] and io["oblique"] and abs(io["max_angle_deg"] - 3.0) < 1e-6
    for a, b in zip(ci, co): assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    strip = lambda rows: [{k: v for k, v in r.items() if k not in ("oblique", "max_dir_angle_deg", "gt_centroid_offset_vox")} for r in rows]
    assert strip(ri) == strip(ro)
    assert max(r["gt_centroid_offset_vox"] for r in ri + ro) < 1.0, [r["gt_centroid_offset_vox"] for r in ri + ro]
    rm, nm, im_, _ = res["mismatch"]
    assert rm == [] and im_["rejected"] and nm[0].startswith("REJECTED")
    print(f"oblique unit OK: identity vs 3-degree direction -> {len(ri)} identical crops; GT centroid via "
          "TransformPhysicalPointToIndex within 1 voxel; mask-grid mismatch -> scan rejected")


def merge_check(per_rad, gt):
    cell = next(c for c in code_cells(NB07) if "def merge_findings" in c)
    tree = ast.parse(cell); ns = {"np": np, "pd": pd, "math": math}
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in ("nod_eq_diam", "merge_findings"):
            exec(compile(ast.Module([n], []), "<f>", "exec"), ns)
    m = ns["merge_findings"](per_rad)
    a = gt.sort_values(["LNDbID", "FindingID"]).reset_index(drop=True); b = m.sort_values(["LNDbID", "FindingID"]).reset_index(drop=True)
    assert len(a) == len(b) and (a.RadID == b.RadID).all() and (a.RadFindingID == b.RadFindingID).all() and (a.AgrLevel == b.AgrLevel).all()
    print("merge OK: official LNDb merge rule reproduces the merged GT of the mock")


def expected_crops(truth, gt, per_rad, chars):
    """Reference: 01's process_scan on the canonical volume with the segmenting readers' masks
    (readers with LNDb's < 3 mm placeholder volume do not count as segmentations)."""
    n01 = ns_with_01_process_scan(); cfg = config_01(); out = {}
    vol = {(r.LNDbID, r.RadID, r.FindingID): r.Volume for r in per_rad.itertuples()}
    mal = {(int(r.LNDbID), int(r.RadID), int(r.FindingID)): r.malignancy for r in chars.itertuples()}
    ph = 4 * math.pi * 1.5 ** 3 / 3
    for lnd, t in truth.items():
        if lnd == 7: continue                                          # rejected: mask grid differs from CT grid
        v = np.transpose(t["ct"], (1, 2, 0)); g = gt[(gt.LNDbID == lnd) & (gt.Nodule == 1)]
        for r in g.itertuples():
            if 2 * (r.Volume * 3 / (4 * math.pi)) ** (1 / 3) < 3: continue
            anns = []
            for rad, rf in zip(map(int, r.RadID.split(",")), map(int, r.RadFindingID.split(","))):
                if np.isclose(vol[(lnd, rad, rf)], ph, rtol=1e-4): continue
                m = np.transpose(t["masks"][rad] == rf, (1, 2, 0))
                if m.any(): anns.append(_Ann(m, mal[(lnd, rad, rf)]))
            if anns:
                out[(lnd, r.FindingID)] = (len(anns), n01["process_scan"](_Scan(v, [anns]), dict(cfg))[0])
    return out


def check_A(out, truth, gt, per_rad, chars):
    out = Path(out)
    for m in MODELS:
        rn = f"{m}_all_patient_s42"
        for f in [f"best_{rn}.pt", f"summary_{rn}.json", f"per_sample_{rn}.csv", f"per_sample_lndb_{rn}.csv"]:
            assert (out / f).exists(), f
    for f in ["frozen_models.json", "external_summary.json", "models_summary.csv", "lndb64/meta.csv", "lndb64/qa_counts.csv",
              "figures/captions_external.md"] + [f"figures/{n}.{e}" for n in ["FX1_dice_lidc_vs_lndb", "FX2_lndb_dice_by_readers",
              "FX3_lndb_qualitative", "FX4_lndb_failures", "QA_lndb_random_crops", "QA_lidc_vs_lndb_histograms"] for e in ["pdf", "png"]] \
            + [f"tables/{n}.{e}" for n in ["t_ext1_lidc_vs_lndb", "t_ext2_lndb_strata", "t_ext3_lndb_paired", "t_ext4_oracle_NOT_VALID"] for e in ["csv", "tex"]]:
        assert (out / f).exists(), f
    meta = pd.read_csv(out / "lndb64/meta.csv")
    lidc_cols = list(pd.read_csv(T05_DATA / "splits" / "test.csv").columns)
    assert list(meta.columns[:len(lidc_cols)]) == lidc_cols, meta.columns
    for c in ["spacing_x", "spacing_y", "spacing_z", "slice_thickness"]: assert c in meta.columns and meta[c].notna().all(), c
    assert set(meta.patient_id) <= {f"LNDb-{i:04d}" for i in range(1, 9)} and 100 not in set(meta.scan_id)   # testdata ignored
    exp = expected_crops(truth, gt, per_rad, chars)
    got_keys = set(zip(meta.scan_id, meta.nodule_idx))
    exp_keys = {k for k, (_, crops) in exp.items() if crops}
    assert got_keys == exp_keys, (sorted(got_keys ^ exp_keys))
    n_cmp = 0
    for (lnd, fid), (nr, crops) in exp.items():
        rows = meta[(meta.scan_id == lnd) & (meta.nodule_idx == fid)].sort_values("slice_z")
        assert len(rows) == len(crops), (lnd, fid, len(rows), len(crops))
        for r, c in zip(rows.itertuples(), crops):
            assert r.slice_z == c["slice_z"] and r.n_readers == nr and r.mask_area == c["mask_area"]
            assert r.malignancy == c["malignancy"], (lnd, fid, r.malignancy, c["malignancy"])   # 01: int(median) of readers
            with np.load(out / "lndb64" / r.image_path) as z: img = z[z.files[0]]
            with np.load(out / "lndb64" / r.mask_path) as z: msk = z[z.files[0]]
            assert np.array_equal(img, c["img"]) and np.array_equal(msk, c["mask"]); n_cmp += 1
    assert set(meta.n_readers) <= {1, 2, 3} and len(set(meta.n_readers)) >= 2
    fr = json.load(open(out / "frozen_models.json"))["models"]
    ex = json.load(open(out / "external_summary.json"))
    for m in MODELS:
        rn = f"{m}_all_patient_s42"; S = json.load(open(out / f"summary_{rn}.json"))
        assert fr[m]["threshold"] == S["val"]["best_threshold"] == ex["results"][m]["threshold"]
        ps = pd.read_csv(out / f"per_sample_lndb_{rn}.csv")
        assert len(ps) == len(meta) and {"hd95_mm", "assd_mm", "dice", "iou", "hd95", "assd"} <= set(ps.columns)
        assert "NOT VALID" in ex["oracle_NOT_VALID"][m]["label"]
    qa = ex["qa"]
    assert qa["scans_rejected_grid_mismatch"] == 1 and list(qa["rejected_scans"]) == ["7"], qa["rejected_scans"]
    assert qa["scans_oblique"] == 1 and abs(qa["oblique_max_angle_deg"]["6"] - 3.0) < 1e-6
    assert set(meta.loc[meta.oblique, "scan_id"]) == {6} and 7 not in set(meta.scan_id)
    assert meta.gt_centroid_offset_vox.max() < 2.0, meta.gt_centroid_offset_vox.describe()
    assert "oblique" in ex["results"]["full"]["lndb_by_direction"] and ex["results"]["full"]["lndb_by_direction"]["oblique"]["n_slices"] > 0
    st = pd.read_csv(out / "tables" / "t_ext2_lndb_strata.csv"); assert {"axis-aligned", "oblique"} <= set(st.Level)
    # mm metrics consistent with pixels for isotropic spacing
    ps = pd.read_csv(out / f"per_sample_lndb_full_all_patient_s42.csv")
    fin = ps.hd95 < 90
    assert np.allclose(ps.hd95_mm[fin], ps.hd95[fin] * ps.spacing_x[fin], rtol=1e-6, atol=1e-6)
    return n_cmp


def md5(p): return hashlib.md5(Path(p).read_bytes()).hexdigest()


# ================================================================================================ driver
T05_DATA = None


def run_case(case, lidc, url, out, work, ckpt_dir=None):
    import torch; torch.set_num_threads(2)
    skip = case in ("B", "C", "nogt", "tamper")
    ns = run07(dict(MODELS=MODELS, DATA_DIR=lidc, OUT_DIR=out, EPOCHS=1, BATCH_SIZE=4, NUM_WORKERS=0, LAT_WARMUP=1, LAT_REPS=2,
                    N_BOOT=1000, SKIP_TRAINING=skip, CKPT_DIR=ckpt_dir, LNDB_API_URL=url, LNDB_WORK=work))
    def weights_hash(path):      # hash of the tensors only (the file also stores cfg, which contains OUT_DIR)
        sd = torch.load(path, map_location="cpu", weights_only=False)["model"]; h = hashlib.md5()
        for k in sorted(sd): h.update(k.encode()); h.update(sd[k].cpu().numpy().tobytes())
        return h.hexdigest()
    return {"frozen": {m: {"md5": weights_hash(F["ckpt"]), "th": F["threshold"]} for m, F in ns["FROZEN"].items()},
            "md5_check": {m: F["md5_check"] for m, F in ns["FROZEN"].items()},
            "lndb_dice": {m: list(map(float, ns["EXT"][m]["per_sample"]["dice"])) for m in ns["EXT"]},
            "n_lndb": len(ns["LNDB_META"])}


def main():
    global T05_DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--case"); ap.add_argument("--lidc"); ap.add_argument("--url"); ap.add_argument("--out")
    ap.add_argument("--work"); ap.add_argument("--ckpt"); ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--root", default=str(ROOT / "tests" / "_work07"))
    a = ap.parse_args()
    if a.case:
        print("RESULT " + json.dumps(run_case(a.case, a.lidc, a.url, a.out, a.work, a.ckpt or None))); return

    root = Path(a.root)
    if root.exists(): shutil.rmtree(root)
    root.mkdir(parents=True)
    unit_checks()
    lidc = T05.make_mock_dataset(root / "mock_lidc"); T05_DATA = Path(lidc)
    files, truth, gt, per_rad, chars = make_mock_lndb(root / "lndb_normal")
    files_s, *_ = make_mock_lndb(root / "lndb_scrambled", scramble=True)
    files_ng, *_ = make_mock_lndb(root / "lndb_nogt", with_gt=False)
    merge_check(per_rad, gt)
    srv, url, log = serve_zenodo(files); srv_s, url_s, _ = serve_zenodo(files_s); srv_ng, url_ng, _ = serve_zenodo(files_ng)
    env = dict(os.environ, MPLBACKEND="Agg", NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")

    def spawn(case, url_, out, work, ckpt=""):
        t0 = time.time()
        p = subprocess.run([sys.executable, __file__, "--case", case, "--lidc", lidc, "--url", url_, "--out", str(out),
                            "--work", str(work), "--ckpt", str(ckpt)], capture_output=True, text=True, env=env)
        (Path(str(out) + ".log")).write_text(p.stdout + "\n" + p.stderr)
        if p.returncode != 0:
            raise RuntimeError(f"case {case} failed ({time.time()-t0:.0f}s):\n{p.stdout[-3000:]}\n{p.stderr[-5000:]}")
        print(f"ok   case {case:5s} {time.time()-t0:5.0f}s"); return json.loads([l for l in p.stdout.splitlines() if l.startswith("RESULT ")][-1][7:])

    with ThreadPoolExecutor(a.jobs) as ex:
        fA = ex.submit(spawn, "A", url, root / "A", root / "workA")
        fD = ex.submit(spawn, "D", url_s, root / "D", root / "workD")
        rA, rD = fA.result(), fD.result()
    n_cmp = check_A(root / "A", truth, gt, per_rad, chars)
    print(f"A OK: all outputs written; {n_cmp} LNDb crops identical to 01's process_scan; thresholds = LIDC-val thresholds")
    assert rD["frozen"] == rA["frozen"], (rA["frozen"], rD["frozen"])
    assert rD["lndb_dice"] != rA["lndb_dice"]                                    # the LNDb data really differed
    print("D OK: different LNDb content -> identical checkpoint weights and thresholds: no LNDb data in any model/threshold choice")

    n_before = len(log)
    with ThreadPoolExecutor(2) as ex:
        fB = ex.submit(spawn, "B", url, root / "B", root / "workB", root / "A")
        fN = ex.submit(spawn, "nogt", url_ng, root / "N", root / "workN", root / "A")
        rB, _ = fB.result(), fN.result()
    assert {m: v["th"] for m, v in rB["frozen"].items()} == {m: v["th"] for m, v in rA["frozen"].items()}
    assert {m: v["md5"] for m, v in rB["frozen"].items()} == {m: v["md5"] for m, v in rA["frozen"].items()}
    assert all(v.startswith("matches") for v in rB["md5_check"].values()), rB["md5_check"]
    # tampered checkpoint in CKPT_DIR -> md5 differs from the previous frozen_models.json -> the run must refuse
    T = root / "tamper_ckpt"; shutil.copytree(root / "A", T, ignore=shutil.ignore_patterns("lndb64", "figures", "tables"))
    import torch
    ck = torch.load(T / "best_unet_all_patient_s42.pt", weights_only=False); k0 = next(iter(ck["model"]))
    ck["model"][k0] = ck["model"][k0] + 1e-3; torch.save(ck, T / "best_unet_all_patient_s42.pt")
    try:
        spawn("tamper", url, root / "T", root / "workT", T); raise AssertionError("tampered checkpoint was accepted")
    except RuntimeError as e:
        assert "md5" in str(e) and "refusing to evaluate" in str(e), str(e)[-800:]
    print("tamper OK: a checkpoint whose md5 differs from the previous frozen_models.json is refused")
    for m in MODELS: assert np.allclose(rB["lndb_dice"][m], rA["lndb_dice"][m], atol=1e-12), m
    print("B OK: SKIP_TRAINING with CKPT_DIR reproduces A's thresholds and LNDb per-slice Dice exactly")
    mA = pd.read_csv(root / "A" / "lndb64" / "meta.csv"); mN = pd.read_csv(root / "N" / "lndb64" / "meta.csv")
    pd.testing.assert_frame_equal(mA, mN, check_exact=False, rtol=1e-9)
    print("nogt OK: without trainNodules_gt.csv the official merge rule gives the same lndb64/meta.csv")

    mark = len(log)
    rC = spawn("C", url, root / "B", root / "workB", root / "A")
    data_gets = [p for p in log[mark:] if "/files/data" in p]
    assert not data_gets, f"resume re-downloaded CT archives: {data_gets}"
    for m in MODELS: assert np.allclose(rC["lndb_dice"][m], rB["lndb_dice"][m], atol=1e-12)
    print("C OK: re-run resumes (no CT archive downloaded again), same results")
    for s in (srv, srv_s, srv_ng): s.shutdown()
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); sys.exit(1)
