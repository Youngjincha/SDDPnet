# 08 — Structural & stratified analysis

Evaluates the released checkpoint on all 1,119 Crack500 test images (NO training).
Computes clDice, connected-component counts, skeleton-length & branch-point ratios,
ASSD; then stratifies CrackIoU/clDice by crack width, contrast, and boundary distance.

Expected: clDice 0.744 | CC pred/GT 4.00/85.59 | skeleton ratio 0.199 |
branch ratio 0.029 | ASSD 11.45. Thinnest width quartile CrackIoU 54.37 vs
thickest 68.40. Needs scikit-image + scipy.
