# 03 — Loss-weight (alpha) ablation

Loss = alpha*BCE + (1-alpha)*Dice. One notebook per alpha in {0.00, 0.25, 0.50,
0.75, 1.00}. `exp2_single_alpha.py` is the standalone single-alpha script.

Expected test mIoU: 0.00 78.89 | 0.25 78.85 | 0.50 78.99 (selected) |
0.75 78.76 | 1.00 78.71 — spread 0.28 pp.
