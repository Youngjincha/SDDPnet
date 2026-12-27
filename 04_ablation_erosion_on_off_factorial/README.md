# 04 — Erosion on/off 2x2 factorial

Independently varies the TRAINING prompt (eroded vs raw GT) and the INFERENCE
prompt (eroded vs raw coarse). Trains all four conditions under the common protocol.

Expected test mIoU / CrackIoU:
- T0_I0 (eroded train, eroded infer; SDDPNet): 78.91 / 61.51
- T0_I1 (eroded train, raw infer):             78.99 / 61.73
- T1_I0 (raw train,    eroded infer):          77.35 / 58.41
- T1_I1 (raw train,    raw infer):             78.27 / 60.23
Conclusion: training-time erosion helps (largest in CrackIoU); inference-time erosion is not needed.
