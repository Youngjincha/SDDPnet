# 02 — Erosion kernel-size ablation

One notebook per kernel k ∈ {3, 5, 20}; the paper's k = 10 row uses the same
notebook with EROSION_KERNEL = 10. Two-pass inference, single refinement, no TTA.

Expected test mIoU: k3 78.77 | k5 78.85 (selected) | k20 78.74 — spread 0.13 pp
(robust to kernel size).
