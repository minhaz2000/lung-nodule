# Pre-registered model selection rule (written before seeds 43 and 44 are run)

1. All five models (hybrid, w/o Transformer, w/o Mamba + Transformer, U-Net, UNet3+)
   are trained with seeds 43 and 44, using the same code and settings as seed 42.
2. For each model, the selection score is the mean tuned validation Dice over seeds 42, 43 and 44.
3. The selected model is the one with the fewest parameters whose selection score is
   within 0.002 of the highest selection score.
4. The selection uses validation data only. Test results of seeds 43 and 44 are
   computed only after the selection is recorded in SELECTION.md.
5. Whatever model this rule selects is reported as the final model, even if it is not
   the one selected in the original thesis.
