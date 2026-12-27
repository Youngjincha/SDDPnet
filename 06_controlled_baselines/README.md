# 06 — Controlled baseline reimplementations

Same SAM2 backbone + SDDPNet protocol (identical splits/loss/schedule/seed), so the
rows differ only by adaptation strategy.

- `promptlesssam_reimpl.py` — prompt-free via decoder replacement (SAM2 vision
  encoder + lightweight conv decoder, no prompt). Expected: mIoU 72.90, CrackIoU 56.19.
- `cracksam_reimpl.py` — Faster R-CNN box detector -> SAM2 box-prompted segmentation
  (3 stages). Expected: mIoU 71.79, CrackIoU 53.17.

Note: the detector here is torchvision Faster R-CNN R50-FPN-v2 (robust to install),
standing in for the original Detectron2 R101-FPN; state this if the table labels it
"Detectron2 box".
