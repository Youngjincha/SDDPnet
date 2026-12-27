# 01 — Headline Crack500 evaluation

- `crack500_eval_no_tta.ipynb` — evaluates the released SDDPNet checkpoint on the
  Crack500 test set without TTA (two-pass headline).
- `sam2_empty_prompt_single_pass.ipynb` — fine-tuned SAM2 with the self-derived
  dense prompt, evaluated single-pass with an empty (all-zero) mask.

Run: open in Kaggle (GPU on), set the dataset + checkpoint paths, Run All.

Expected (Crack500 test, no TTA):
- Two-pass: mIoU 79.03, CrackIoU 61.73, Dice 74.76, Acc 96.63
- Single-pass (empty prompt): mIoU ~79.00, CrackIoU ~61.70, Dice ~74.74, Acc ~96.59
