# Lightweight Lung Nodule Segmentation on LIDC-IDRI: Architecture, Annotation Agreement and Evaluation Protocol

This repository contains the complete, executed code behind the thesis of **Md. Minhazur Rahman Mim**
(Department of Computer Science and Engineering, Daffodil International University; supervisor
Prof. Dr. Sheak Rashed Haider Noori, co-supervisor Md. Assaduzzaman). The work segments lung nodules in
64×64 axial CT crops from LIDC-IDRI with a hybrid EfficientNet-B0 + Mamba + Transformer + UNet3+ model and
its ablations, and compares them with U-Net and UNet3+ under a strict patient-wise protocol with
patient-cluster bootstrap confidence intervals. It then measures how much two other factors move the
headline number: inter-reader annotation agreement and common evaluation-protocol choices (a "protocol
ladder"). Finally, the frozen models are validated without any re-tuning on the independent LNDb dataset.
Every notebook is stored **with its outputs**, exactly as it ran on Kaggle, so each number below can be
traced to a printed cell output or a result file in [`results/`](results/).

Paper: <link will be added after publication>
Thesis report: available after the final defence (Daffodil International University, 2026).

---

## Key results

Strict patient-wise protocol on LIDC-IDRI (test: 1,169 slices, 108 patients; patient-cluster 95% CI):

| Model | Params | Slice Dice (all) | Slice Dice (readers3) |
|---|---|---|---|
| Hybrid (EffNet-B0 + Mamba + Transformer + UNet3+) | 5.04M | 0.875 [0.850, 0.894] | 0.903 [0.888, 0.915] |
| w/o Transformer | 2.94M | 0.877 [0.854, 0.895] | 0.903 [0.890, 0.914] |
| **Final (w/o Mamba + Transformer)** | **1.91M** | **0.882 [0.863, 0.897]** | **0.906 [0.894, 0.917]** |
| U-Net | 7.76M | 0.880 [0.861, 0.895] | 0.905 [0.891, 0.917] |
| UNet3+ | 6.75M | 0.885 [0.869, 0.898] | 0.907 [0.894, 0.918] |

Source: [`results/lidc/models_summary.csv`](results/lidc/models_summary.csv) and
[`results/lidc/summary_*_all_patient_s42.json`](results/lidc/) (notebook 05). "readers3" is the test subset
of nodules outlined by 3–4 radiologists (768 slices, 90 patients).

Hybrid model over three seeds: 0.874 ± 0.002 (all), 0.902 ± 0.001 (readers3)
(mean ± sample SD of seeds 42, 43, 44; [`results/lidc/hybrid_three_seeds.csv`](results/lidc/hybrid_three_seeds.csv), notebooks 02).

External validation on LNDb (frozen checkpoints and LIDC-validation thresholds, no tuning on LNDb;
1,933 slices, 371 nodules, 158 patients):

| Model | LIDC-IDRI Dice | LNDb Dice | Change |
|---|---|---|---|
| Hybrid | 0.876 | 0.815 [0.797, 0.831] | −0.061 |
| **Final** | 0.882 | **0.825 [0.810, 0.839]** | **−0.057** |
| UNet3+ | 0.883 | 0.814 [0.801, 0.827] | −0.069 |
| U-Net | 0.880 | 0.819 [0.807, 0.832] | −0.060 |

Source: [`results/external_lndb/t_ext1_lidc_vs_lndb.csv`](results/external_lndb/t_ext1_lidc_vs_lndb.csv)
(notebook 07b). The LIDC-IDRI column is the test Dice of the four checkpoints trained in notebook 07a; it
differs from the table above by up to 0.002 because these are separate training runs (GPU non-determinism).

On LNDb nodules outlined by three radiologists every model reached 0.897–0.901
([`results/external_lndb/t_ext2_lndb_strata.csv`](results/external_lndb/t_ext2_lndb_strata.csv)).

Protocol ladder: common reporting choices raise the same predictions from 0.877 to 0.993; a
slice-random split adds +0.021, a nodule-random split adds nothing
([`results/protocol_ladder/`](results/protocol_ladder/), notebooks 06). The value 0.993 is the pixel accuracy
of the most inflated level (best-on-test checkpoint and test-tuned threshold, evaluated on the readers3,
largest-slice-per-nodule subset); the honest reference is the patient-split foreground Dice of 0.877. The
nodule-random split gave 0.869 and the slice-random split 0.899.

![Protocol ladder](figures/thesis/F4_ladder.png)
*Figure: Protocol ladder — how each evaluation choice inflates the reported score of the same model.*

In short: architecture changed Dice by less than 1 point, annotation agreement by about 9–10 points, and
the evaluation protocol by more than 11 points.

![Effect sizes](figures/thesis/F4_effects.png)
*Figure: Range of the test score across architectures (5 models), annotation agreement (2 vs 4 readers) and evaluation protocol (ladder, same model).*

---

## Pipeline

![Pipeline](figures/thesis/F31_pipeline.png)
*Figure: End-to-end pipeline, from LIDC-IDRI CT scans to internal evaluation and external validation on LNDb.*

1. **Preprocessing** — [`notebooks/01_roi_preprocessing.ipynb`](notebooks/01_roi_preprocessing.ipynb):
   reads LIDC-IDRI with pylidc, builds 50% consensus masks, extracts 64×64 nodule crops and writes the
   patient-wise train/validation/test split.
2. **Training (Hybrid, three seeds; readers3-only training)** —
   [`02_hybrid_s42`](notebooks/02_hybrid_three_seeds/02_hybrid_s42.ipynb),
   [`02_hybrid_s43`](notebooks/02_hybrid_three_seeds/02_hybrid_s43.ipynb),
   [`02_hybrid_s44`](notebooks/02_hybrid_three_seeds/02_hybrid_s44.ipynb),
   [`03_readers3_training`](notebooks/03_readers3_training.ipynb).
3. **Ablation and baselines** — [`notebooks/05_unified_ablation.ipynb`](notebooks/05_unified_ablation.ipynb):
   Hybrid, w/o Transformer, w/o Mamba + Transformer (final), U-Net and UNet3+ in one Kaggle commit, with
   paired statistics, publication tables and figures.
4. **Protocol ladder** — [`06_ladder_patient`](notebooks/06_protocol_ladder/06_ladder_patient.ipynb),
   [`06_ladder_nodule_random`](notebooks/06_protocol_ladder/06_ladder_nodule_random.ipynb),
   [`06_ladder_slice_random`](notebooks/06_protocol_ladder/06_ladder_slice_random.ipynb).
5. **External validation on LNDb** —
   [`07a_external_lndb_training`](notebooks/07_external_lndb/07a_external_lndb_training.ipynb) trained the
   four checkpoints; its LNDb section is **superseded** (it ran before the fix that accepts oblique LNDb
   scans). [`07b_external_lndb_final`](notebooks/07_external_lndb/07b_external_lndb_final.ipynb) loaded
   those exact checkpoints (md5-verified against 07a's `frozen_models.json`, see
   [`results/external_lndb/frozen_models.json`](results/external_lndb/frozen_models.json)) and produced
   all LNDb numbers.

Notebooks 02 and 03 are runs of an earlier, single-model revision of notebook 05 (commit `0329e40` of this
repository); their code cells are identical to that revision except for the configuration cell (seed or
training subset). Notebooks 06 differ from one another only in `SPLIT`.

---

## SMR-UNet reproduction (2×2)

A published method, SMR-UNet (J. Hou et al., "Lung Nodule Segmentation Algorithm With SMR-UNet", *IEEE Access* 11,
2023, doi:10.1109/ACCESS.2023.3264789; reported Dice 0.9187), released its code and its train/validation/test samplers
([Yancccccc/SMR-UNet](https://github.com/Yancccccc/SMR-UNet)). The 2×2 experiment trains {SMR-UNet, our final model}
on its data under {its released split, a strict scan-wise split} and reports each run both their way and our way:

| Run | Model | Split | Notebook |
|---|---|---|---|
| A1 | SMR-UNet (their code, unchanged) | their released samplers | [`08_smr_unet_2x2`](notebooks/08_smr_reproduction/08_smr_unet_2x2.ipynb) |
| A2 | SMR-UNet | scan-wise 70/15/15 of the 875 `series_uid`, seed 42 | [`08_smr_unet_2x2`](notebooks/08_smr_reproduction/08_smr_unet_2x2.ipynb) |
| B1 | final model (w/o Mamba + Transformer) | their released samplers | [`09_final_model_on_smr_data`](notebooks/08_smr_reproduction/09_final_model_on_smr_data.ipynb) |
| B2 | final model | scan-wise 70/15/15, seed 42 | [`09_final_model_on_smr_data`](notebooks/08_smr_reproduction/09_final_model_on_smr_data.ipynb) |

Data: the Probabilistic-U-Net LIDC pickle `data_lidc.pickle` used by SMR-UNet (15,096 images of 128×128, 4 reader
masks each, label = union of the 4 masks). Verified overlaps of the released samplers (asserted by the notebooks):
sizes 9,057 / 3,019 / 3,020; 1,817 of the 3,020 test indices are also train indices; 3,018 test images come from
scans that also appear in train; 3,608 images are in no set (computed from the sampler files alone: 1,791 validation
indices are also train indices, none are test indices). SMR-UNet's `metrics.py` is missing from its repository, so
its Dice is reconstructed (`dice_soft` on probabilities, `dice_hard05` at 0.5); the only training deviation is mixed
precision. A `series_uid` is a scan, not a patient (LIDC-IDRI has 1,018 scans from 1,010 patients).

Results: **pending** (the notebooks have not been run on Kaggle yet).

---

## Notebook ↔ thesis map

| Notebook | What it does | Thesis tables / figures |
|---|---|---|
| [`01_roi_preprocessing`](notebooks/01_roi_preprocessing.ipynb) | LIDC-IDRI → 64×64 consensus crops, patient-wise split | Table 3.1, Figure 3.2 |
| [`02_hybrid_three_seeds/`](notebooks/02_hybrid_three_seeds/) | Hybrid model, seeds 42/43/44, all + readers3 test sets ([`hybrid_three_seeds.csv`](results/lidc/hybrid_three_seeds.csv)) | Table 4.3 |
| [`02_hybrid_s42`](notebooks/02_hybrid_three_seeds/02_hybrid_s42.ipynb) | Effect of each inference step (threshold, TTA, largest component), seed 42 | Table 4.4 |
| [`03_readers3_training`](notebooks/03_readers3_training.ipynb) | Hybrid trained only on nodules with 3–4 readers | Table 4.8 |
| [`05_unified_ablation`](notebooks/05_unified_ablation.ipynb) | Main results and ablation ([`t1_main_results`](results/lidc/tables/t1_main_results.csv) + [`t2_ablation`](results/lidc/tables/t2_ablation.csv)) | Table 4.5 |
| | Statistical tests ([`t4_statistical_tests`](results/lidc/tables/t4_statistical_tests.csv)) | Table 4.6 |
| | Stratified results ([`t3_stratified`](results/lidc/tables/t3_stratified.csv)) | Table 4.7 |
| | Calibration and area agreement ([`t_f13_calibration`](results/lidc/tables/t_f13_calibration.csv) + [`t_f8_area_agreement`](results/lidc/tables/t_f8_area_agreement.csv)) | Table 4.11 |
| | Efficiency ([`t5_efficiency`](results/lidc/tables/t5_efficiency.csv)) | Table 4.12 |
| [`06_protocol_ladder/`](notebooks/06_protocol_ladder/) | Ladder levels L0–L8 under patient, nodule-random and slice-random splits | Tables 4.9–4.10 |
| [`07a_external_lndb_training`](notebooks/07_external_lndb/07a_external_lndb_training.ipynb) | Trains the four checkpoints used on LNDb (LNDb section superseded) | — (checkpoints only) |
| [`07b_external_lndb_final`](notebooks/07_external_lndb/07b_external_lndb_final.ipynb) | Frozen evaluation on LNDb, strata, paired tests ([`t_ext1`](results/external_lndb/t_ext1_lidc_vs_lndb.csv)–[`t_ext3`](results/external_lndb/t_ext3_lndb_paired.csv)) | Tables 4.13–4.15 |
| | [`FX1`](figures/external_lndb/FX1_dice_lidc_vs_lndb.png) Dice on LIDC-IDRI vs LNDb; [`FX2`](figures/external_lndb/FX2_lndb_dice_by_readers.png) LNDb Dice by number of readers | Figure 4.17; Figure 4.18 |
| | [`FX3`](figures/external_lndb/FX3_lndb_qualitative.png) qualitative examples; [`FX4`](figures/external_lndb/FX4_lndb_failures.png) failure cases | supplementary (not in the thesis) |

The content of each row was confirmed against the stored notebook outputs (run names, test-set sizes,
printed result tables); the thesis numbering follows the thesis draft.

---

## Data

The data sets are **not redistributed** in this repository; obtain them from their original sources.

- **LIDC-IDRI** — The Cancer Imaging Archive (TCIA), read with [pylidc](https://pylidc.github.io/).
  Cite: S. G. Armato III et al., "The Lung Image Database Consortium (LIDC) and Image Database Resource
  Initiative (IDRI): a completed reference database of lung nodules on CT scans", *Medical Physics*
  38(2):915–931, 2011.
- **LNDb** — Zenodo record 8348419, version 4 (concept record 6613713) ([doi:10.5281/zenodo.8348419](https://doi.org/10.5281/zenodo.8348419)),
  licence CC BY 4.0. Cite: J. Pedrosa et al., "LNDb: A Lung Nodule Database on Computed Tomography",
  arXiv:1911.08434, 2019. Notebook 07 downloads it automatically from the Zenodo API and verifies each
  file's md5.

---

## Preprocessing details

- 50% consensus masks (pylidc `consensus`, `clevel = 0.5`).
- Axial slices whose consensus mask has ≥ 50 foreground pixels.
- 64×64 crops centred on the ground-truth centroid, at native in-plane spacing.
- HU window [−1000, 400] mapped to [0, 1].
- Patient-wise 70/15/15 split (seed 42): 497/106/108 patients; 5,656/984/1,169 slices. Patient overlap
  between splits is asserted in code (printed as `Patient overlap check: PASSED`).

LNDb is processed with the same crop function (notebook 07 re-uses notebook 01's per-slice loop; the CPU
test checks that both give identical crops).

---

## Model and training details

![Architecture](figures/thesis/F33_arch.png)
*Figure: Hybrid architecture — ResConv + EfficientNet-B0 encoder (Mamba blocks on encoder levels e4 and e5, a compact Transformer on e5), UNet3+ full-scale decoder, main, deep-supervision and boundary heads; the final 1.91M model removes the bracketed Mamba and Transformer blocks.*

- AdamW, learning rate 1e-3 (backbone 0.1×), cosine schedule, 60 epochs, batch size 16, mixed precision (AMP).
- Loss: Focal-Tversky (α 0.3, β 0.7, γ 0.75) + BCE (pos_weight 16.25) + 0.5 × boundary (Sobel edge) term
  + 0.4 × deep supervision.
- The probability threshold is chosen on the validation set only (grid 0.20–0.95, step 0.025); inference
  uses 4-way flip test-time augmentation and keeps the largest connected component; the test set is
  evaluated once.
- Statistics: patient-cluster bootstrap (B = 5,000); Wilcoxon signed-rank tests with Holm correction;
  rank-biserial r as effect size.

---

## Reproduce

Step-by-step Kaggle instructions are in [`docs/reproduce.md`](docs/reproduce.md): Kaggle with a GPU T4,
Internet on for notebook 07, notebook order 01 → 05 → 06 → 07, the meaning of `SKIP_TRAINING` and
`CKPT_DIR`, and expected runtimes (07: about 2.3 h training + about 2.5 h on LNDb; with
`SKIP_TRAINING=True` about 2.3 h).

GPU training is not bit-wise deterministic: re-runs agree within about ±0.002 Dice, not exactly.

The configuration cells contain the Kaggle input paths of the original runs (for example `CKPT_DIR` in
notebook 07b); change them to your own Kaggle input paths before running.

The CPU tests in [`tests/`](tests/) run every notebook end-to-end on small synthetic data
(see [`docs/reproduce.md`](docs/reproduce.md#cpu-tests)).

Package versions: [`requirements.txt`](requirements.txt) pins the versions printed in the notebook
outputs (PyTorch 2.11.0, CUDA 13.0 build, Python 3.13 on Kaggle); other packages are those of the Kaggle
image at the time of the runs.

---

## Honest notes and limitations

- **One seed per model in the ablation.** Only the Hybrid model was trained with three seeds; the
  ablation and baselines use seed 42 only.
- **Model selection after seeing test results.** The final model (w/o Mamba + Transformer) was chosen
  after the test results were known; the stated selection rule is based on validation performance.
- **2D, ground-truth-centred crops.** Every crop is centred on the ground-truth nodule, so the nodule
  location is assumed known; this is a segmentation, not a detection, result.
- **One external dataset.** External validation uses LNDb only.
- **Thresholds transfer imperfectly.** The LIDC-validation thresholds are too high for LNDb (recall
  0.74–0.77 on LNDb); a threshold tuned on LNDb itself is reported only as a non-valid oracle
  ([`t_ext4_oracle_NOT_VALID.csv`](results/external_lndb/t_ext4_oracle_NOT_VALID.csv)).
- **Excluded ladder level.** The augment-before-split level of the protocol ladder diverged during
  training and is excluded.
- **Efficiency in parameters only.** Efficiency is claimed in parameter count only; GFLOPs and T4 latency
  are reported in [`t5_efficiency.csv`](results/lidc/tables/t5_efficiency.csv) but the lightest model is
  not the fastest.
- **Result files not exported.** Notebooks 02, 03 and 06 wrote their summary files to the Kaggle working
  directory only; the CSVs in [`results/lidc/hybrid_three_seeds.csv`](results/lidc/hybrid_three_seeds.csv)
  and [`results/protocol_ladder/`](results/protocol_ladder/) were extracted from their stored cell outputs
  with [`tools/extract_notebook_results.py`](tools/extract_notebook_results.py).
- **Model checkpoints** (`.pt`) are not stored in the repository; they will be attached to a GitHub
  release.

---

## Repository layout

```
notebooks/          executed Kaggle notebooks (01–07); 08_smr_reproduction/ (08, 09: not yet run)
results/lidc/       notebook 05 summaries, per-slice CSVs, tables; three-seed table (02/03)
results/protocol_ladder/   ladder tables extracted from notebooks 06
results/external_lndb/     notebook 07b summary, frozen-model record, tables, per-slice CSVs
figures/lidc/       figures F1–F13 of notebook 05 (captions.md)
figures/external_lndb/     figures FX1–FX4 and QA figures of notebook 07b
figures/thesis/     diagrams drawn for the thesis
tests/              CPU end-to-end tests on synthetic data
tools/              result extraction and README checks
docs/reproduce.md   step-by-step Kaggle instructions
```

---

## Citation

If you use this code, please cite the thesis:

```bibtex
@thesis{mim2026lungnodule,
  author      = {Mim, Md. Minhazur Rahman},
  title       = {Lightweight Lung Nodule Segmentation on {LIDC-IDRI}: Architecture, Annotation Agreement and Evaluation Protocol},
  institution = {Department of Computer Science and Engineering, Daffodil International University},
  school      = {Daffodil International University},
  year        = {2026},
  url         = {https://github.com/minhaz2000/lung-nodule}
}
```

Paper: <link will be added after publication>

See also [`CITATION.cff`](CITATION.cff).

---

## Licence and acknowledgements

The code in this repository is released under the [MIT Licence](LICENSE). The LIDC-IDRI and LNDb data
are subject to their own licences and terms of use and are not included.

I thank my supervisor, Prof. Dr. Sheak Rashed Haider Noori, and my co-supervisor, Md. Assaduzzaman, for
their guidance; the LIDC-IDRI consortium and TCIA, and the LNDb authors, for making their data public;
and Kaggle for the GPU resources used for all experiments.
