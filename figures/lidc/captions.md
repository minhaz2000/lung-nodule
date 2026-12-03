# Draft figure captions

Runs: SUBSET=all, SPLIT=patient, seed=42; models: Full (ours), w/o Transformer, w/o Mamba+Transf., U-Net, UNet3+. CI = patient-cluster bootstrap 95% percentile interval (B=5000).

**Figure 1 (F1).** Training curves. (a) Training loss and (b) per-slice validation Dice at threshold 0.5 per epoch for each model (val n = 984 slices); dots mark the epoch selected as checkpoint.

**Figure 2 (F2).** Mean per-slice validation Dice versus binarisation threshold (no TTA). Triangles mark the threshold chosen on validation and frozen for testing; the test set was not used.

**Figure 3 (F3).** Distribution of per-slice Dice on (a) the full patient-wise test set (n = 1169 slices, 230 nodules, 108 patients) and (b) its readers3 subset (n = 768 slices, 155 nodules, 90 patients). Violins: kernel density; boxes: median and interquartile range, whiskers 1.5×IQR; dots: individual slices.

**Figure 4 (F4).** Empirical cumulative distribution of per-slice Dice (curves further right are better); (a) full test set (n = 1169 slices, 230 nodules, 108 patients), (b) readers3 subset.

**Figure 5 (F5).** Boundary errors per model on the full test set (n = 1169 slices, 230 nodules, 108 patients): (a) 95th-percentile Hausdorff distance and (b) average symmetric surface distance, in pixels. Boxes: median and IQR, whiskers 1.5×IQR; an empty prediction is assigned the crop diagonal (90.5 px).

**Figure 6 (F6).** Mean per-slice Dice on the full test set by (a) ground-truth area bucket and (b) number of radiologists who annotated the nodule; n = slices per group. Error bars: patient-cluster bootstrap 95% CI.

**Figure 7 (F7).** Paired difference in per-slice Dice of each model minus the full model on matched test slices (filled: full test set, n = 1169 slices, 230 nodules, 108 patients; open: readers3 subset). Error bars: paired patient-cluster bootstrap 95% CI; intervals not crossing 0 indicate a difference.

**Figure 8 (F8).** Area agreement for Full (ours) on the full test set (n = 1169 slices, 230 nodules, 108 patients). (a) Predicted versus ground-truth area with identity line; (b) Bland–Altman plot with bias (solid) and 95% limits of agreement (dashed, ±1.96 SD). Other models: tables/t_f8_area_agreement.

**Figure 9 (F9).** Per-slice test Dice versus number of parameters for the models trained in this study (no literature values). Marker area is proportional to GFLOPs per 64×64 input; error bars: patient-cluster bootstrap 95% CI.

**Figure 10 (F10).** The same eight test slices for every model (columns: two best, three median, three worst by full-model Dice). CT crop (64×64 px) with ground truth (green, solid) and prediction (purple, dashed); numbers are per-slice Dice.

**Figure 11 (F11).** Failure analysis: the 12 lowest-Dice test slices of Full (ours). Left of each pair: CT with ground truth (green) and prediction (purple, dashed); right: error map (false positive vermillion, false negative blue, true positive grey). Title: patient, nodule, slice, number of annotating radiologists, Dice.

**Figure 12 (F12).** Pixel-level confusion matrices on the full test set, normalised per ground-truth class (rows); P and R are pooled pixel precision and recall. Background is 93.4% of all test pixels, so background-dominated scores (pixel accuracy, background-inclusive Dice) are high for any model and are not reported as main results.

**Figure 13 (F13).** Pixel-level calibration on the full test set (1169 slices × 64×64 pixels). (a) Reliability diagram of the TTA-averaged probabilities (10 equal-width bins) with expected calibration error; (b) pixel precision–recall curve with average precision (computed on a 1000-bin histogram of probabilities).

