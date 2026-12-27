# 10 — Processing-time (latency)

Uses the released checkpoint (NO training). Measures latency on an NVIDIA T4,
batch size 1, 100 warm-up + 500 timed images, device-synchronized.

Expected: single-pass 301.5 ms (3.32 FPS) | two-pass 621.6 ms (1.61 FPS) |
two-pass + flip-TTA 928.9 ms (1.08 FPS). CrackIoU 61.70 / 61.73 / 61.85.
