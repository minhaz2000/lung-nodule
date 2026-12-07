# Reproducing the results on Kaggle

All experiments ran as Kaggle notebooks on a single **Tesla T4** GPU. Each notebook in
[`../notebooks/`](../notebooks/) is stored with its outputs; to reproduce a run, upload the notebook to
Kaggle, attach the inputs listed below, and choose *Run All* (or *Save Version → Save & Run All*).
Edit only the **CONFIG** cell at the top of each notebook.

GPU training is not bit-wise deterministic (cuDNN kernels, AMP). Re-runs with the same seed agree within
about **±0.002 Dice**, not exactly. The three runs of the Hybrid model with seed 42 in this repository
(notebooks 02, 05 and 07a) illustrate this: 0.8753, 0.8754 and 0.8757.

## 0. Kaggle settings

| Setting | Value |
|---|---|
| Accelerator | GPU T4 (×1 is enough) |
| Internet | **On** for notebooks 01 (pip install of pylidc) and 07 (LNDb download from Zenodo, ImageNet weights); on is also simplest for 02–06 (EfficientNet-B0 ImageNet weights are downloaded from download.pytorch.org) |
| Persistence | not needed |
| Session limit | 12 h per commit; every notebook stops training on a time budget and still evaluates |

## 1. Order of the notebooks

```
01 → (02, 03, 05, 06) → 07
```

| Step | Notebook | Inputs to attach | Config | Approx. runtime (T4) |
|---|---|---|---|---|
| 1 | [`01_roi_preprocessing.ipynb`](../notebooks/01_roi_preprocessing.ipynb) | LIDC-IDRI DICOM data set with the LIDC XML annotations | none (`CONFIG['mode'] = 'full'`) | not recorded in the outputs (1,018 scans → 7,809 crops, 711 patients) |
| 2 | [`02_hybrid_three_seeds/02_hybrid_s4x.ipynb`](../notebooks/02_hybrid_three_seeds/) | output of 01 (`roi_dataset64/`) | `SEED = 42 / 43 / 44` | not printed; 37–39 s per epoch × 60 epochs ≈ 40 min each |
| 3 | [`03_readers3_training.ipynb`](../notebooks/03_readers3_training.ipynb) | output of 01 | `SUBSET = "readers3"` | not printed; 28 s per epoch × 60 epochs ≈ 30 min |
| 4 | [`05_unified_ablation.ipynb`](../notebooks/05_unified_ablation.ipynb) | output of 01 | `MODELS = ["full", "mamba_only", "backbone_only", "unet", "unet3plus"]` | ≈ 3 h (sum of `runtime_min` in `models_summary.csv`) |
| 5 | [`06_protocol_ladder/06_ladder_<split>.ipynb`](../notebooks/06_protocol_ladder/) | output of 01 | `SPLIT = "patient" / "nodule_random" / "slice_random"` | 49–52 min each (printed) |
| 6 | [`07_external_lndb/07b_external_lndb_final.ipynb`](../notebooks/07_external_lndb/07b_external_lndb_final.ipynb) | output of 01; with `SKIP_TRAINING = True` also the output of a training run (see below) | see below | see below |

The model notebooks locate the preprocessed data automatically: with `DATA_DIR = None` they search
`/kaggle/input/**/roi_dataset64` for a folder that contains `splits/`. Outputs are written to
`/kaggle/working`; after the run, *Save Version* makes them available as an input to later notebooks.

Notebooks 02 and 03 were run with an earlier, single-model revision of notebook 05 (repository commit
`0329e40`); the current notebook 05 gives the same single-model behaviour with `MODELS = None` and
`MODEL = "full"`, `SEED = 43` (etc.) or `SUBSET = "readers3"`.

## 2. Notebook 07: `SKIP_TRAINING` and `CKPT_DIR`

Notebook 07 has four parts: (A) train the four models on LIDC-IDRI and freeze each checkpoint's md5 and its
LIDC-validation threshold in `frozen_models.json`, (B) download LNDb from Zenodo (md5-verified, one CT
archive at a time), (C) preprocess LNDb exactly like LIDC, (D) evaluate the frozen models on LNDb with no
LNDb-based tuning.

| Setting | Meaning |
|---|---|
| `SKIP_TRAINING = False`, `CKPT_DIR = None` | full run: part A trains the four models (≈ 2.3 h), then parts B–D on LNDb (≈ 2.5 h). This is how [`07a`](../notebooks/07_external_lndb/07a_external_lndb_training.ipynb) was run. |
| `SKIP_TRAINING = True`, `CKPT_DIR = "<folder>"` | no training: loads `best_<RUN_NAME>.pt`, `summary_<RUN_NAME>.json` and `per_sample_<RUN_NAME>.csv` for each model from `CKPT_DIR` (searched recursively; attach the saved output of a full run as an input and point `CKPT_DIR` at it). If that folder holds a `frozen_models.json`, every checkpoint's md5 must match it and the frozen thresholds are re-used; otherwise the run refuses to evaluate. Runtime ≈ 2.3 h (137 min printed in `external_summary.json`; mostly LNDb download and preprocessing). This is how [`07b`](../notebooks/07_external_lndb/07b_external_lndb_final.ipynb) was run. |

The published LNDb numbers come from 07b, which loaded the four checkpoints trained by 07a. The LNDb section
of 07a is superseded: it ran before the fix that accepts oblique LNDb direction matrices.

The model checkpoints are not stored in git; they will be attached to a GitHub release of this repository.

## 3. Where the numbers end up

| Notebook | Files in this repository |
|---|---|
| 02, 03 | [`results/lidc/hybrid_three_seeds.csv`](../results/lidc/hybrid_three_seeds.csv) (extracted from the stored outputs) |
| 05 | [`results/lidc/`](../results/lidc/), [`figures/lidc/`](../figures/lidc/) |
| 06 | [`results/protocol_ladder/`](../results/protocol_ladder/) (extracted from the stored outputs) |
| 07b | [`results/external_lndb/`](../results/external_lndb/), [`figures/external_lndb/`](../figures/external_lndb/) |
| 08, 09 | not yet run; outputs `summary_smr_A*.json`, `summary_final_B*.json`, `per_image_*.csv`, `t_smr_2x2.csv`, `FS1`/`FS2` |

Regenerate the extracted tables and check the README against the result files with:

```bash
python tools/extract_notebook_results.py
```

```bash
python tools/check_readme_numbers.py
```

```bash
python tools/check_links.py
```

## CPU tests

The scripts in [`../tests/`](../tests/) run the notebooks' own code cells end-to-end on CPU with small
synthetic data (one epoch, mock LIDC crops, a mock LNDb record served by a local mock Zenodo API). They
check the outputs and invariants (for example: no patient overlap, LNDb crops identical to notebook 01's
crops, no LNDb data influences any threshold or checkpoint). Run all of them with pytest:

```bash
pip install -r requirements.txt
```

```bash
python -m pytest tests/ -q
```

or one script directly, for example:

```bash
python tests/test_07_external_lndb.py --jobs 2
```

## SMR-UNet 2×2 (notebooks 08 and 09)

1. Notebook [`08_smr_unet_2x2`](../notebooks/08_smr_reproduction/08_smr_unet_2x2.ipynb): GPU T4, Internet ON, the
   Kaggle dataset containing `data_lidc.pickle` as input. It clones SMR-UNet, trains A1 and A2 (up to 100 epochs each,
   early stopping 50) and writes a resumable checkpoint every epoch. If the printed ETA exceeds `TIME_BUDGET_HOURS`
   (11 h), training stops cleanly; commit again with `RESUME=True` and the previous version's output attached as input.
2. Notebook [`09_final_model_on_smr_data`](../notebooks/08_smr_reproduction/09_final_model_on_smr_data.ipynb): same
   inputs plus notebook 08's output (for `splits_scanwise_seed42.json` and the A summaries); trains B1 and B2 with
   notebook 05's recipe and writes `t_smr_2x2.csv` and `FS2_2x2.png` once all four summaries are found.

CPU tests: `python tests/test_08_smr.py` and `python tests/test_09_final_on_smr.py` (they clone SMR-UNet into
`tests/_work08/smr`, or use the clone given in `SMR_CLONE`).
