# 09 — Prompt-quality correlation & train/inference prompt stats

Uses the released checkpoint (NO training). Per test image, correlates prompt/coarse
quality with final CrackIoU (Spearman), and compares training-pipeline prompts with
inference prompts.

Expected: prompt IoU -> final CrackIoU rho 0.912; prompt recall 0.620; coarse recall
0.616 (all p < 1e-10). Training prompt prec/rec/IoU 0.875/0.503/0.474 vs inference
0.832/0.646/0.568.
