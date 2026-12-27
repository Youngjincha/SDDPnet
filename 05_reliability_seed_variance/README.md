# 05 — Seed-variance reliability of refinement

Trains 5 seeds (42–46; seed 42 reuses the released checkpoint) and evaluates
iter 0 / 1 / 2, with a Wilcoxon signed-rank test on the paired refinement gain.

Expected: iter0 mean 78.74, iter1 78.76 (+0.024 pp, SD 0.074), iter2 78.68;
Wilcoxon p = 0.875 (no significant refinement gain). Five-seed mean (two-pass)
78.76 +/- 0.16. Resume-safe across sessions.
