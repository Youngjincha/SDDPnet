# 07 — Cross-dataset evaluation

- `per_dataset_training/` — SDDPNet trained & tested on each dataset independently.
  Expected mIoU: DeepCrack 87.36 | CrackForest 76.30 | GAPs384 71.91 | ConcreteCrack 68.56.
- `zero_shot_transfer/` — the Crack500-trained model applied with NO fine-tuning.
  Expected mIoU: DeepCrack 80.70 | CrackForest 70.53 | ConcreteCrack 63.86.
  (GAPs384 zero-shot, 65.56, uses the same zero-shot notebook pointed at GAPs384.)

Same config as Crack500 (k=5, alpha=0.5, no TTA); no per-dataset hyperparameter tuning.
