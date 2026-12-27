# SDDPNet — Code Release

**Paper:** *SDDPNet: Automated Self-Derived Dense Prompting Network for Crack Segmentation*
Ihsan Ullah Khan, Ikram Ullah, YoungJin Cha.

This repository reproduces the experiments in the paper. SDDPNet adapts **SAM2**
(`facebook/sam2.1-hiera-base-plus`) **without changing its architecture**: during
training, morphologically eroded ground-truth masks act as self-derived dense
prompts; at inference the model runs prompt-free in a single pass (empty prompt),
with an optional second refinement pass. Only the Mask Decoder and the last three
Vision-Encoder blocks are fine-tuned (32.35M / 73.33M params, 44.11%).

---

## Environment

- GPU: NVIDIA T4 (16 GB), Kaggle. Any CUDA GPU with ≥12 GB works.
- Python 3.10+, PyTorch with CUDA, HuggingFace `transformers` (SAM2 integration).
- Install: `pip install -r requirements.txt`
- Backbone weights download automatically from the HuggingFace Hub
  (`facebook/sam2.1-hiera-base-plus`) on first run.

## Datasets

All experiments expect each split as a folder of images and a parallel folder of
binary masks (filenames matched by basename):

```
<dataset>/train/images   <dataset>/train/masks
<dataset>/val/images     <dataset>/val/masks
<dataset>/test/images    <dataset>/test/masks
```

Datasets used: **Crack500** (primary), **Crack2000**, **DeepCrack**,
**CrackForest (CFD)**, **GAPs384**, **ConcreteCrack**. All are publicly available.
Crack500 split: 1,896 / 348 / 1,119 (train/val/test). Crack2000 split:
1,275 / 225 / 500 (official test; 85/15 train/val).

> **Before running:** edit the `*_DIR` dataset paths and the checkpoint path at the
> top of each notebook/script to match your environment (they are currently set to
> the Kaggle paths used for the paper).

## Released checkpoint

The headline Crack500 model is `best_alpha_0p50.pth` (seed 42, α = 0.5). Put it in
`checkpoints/` (see `checkpoints/README.md`); every evaluation script/notebook loads
it from there. Training scripts regenerate it.

## Master evaluation script — `evaluation.py`

`evaluation.py` (repo root) is the main evaluation driver. From one checkpoint it
produces: the headline Crack500 result, the three ground-truth-free coarse-prompt
sources (self empty-prompt / classical / full-image box → SOTA + prompt-source
ablation), the refinement-iteration sweep, two-pass latency, and qualitative panels.
GT is used only to score and draw — never to build a prompt.

Before running, set these at the top to match the table you are reproducing:
- `CHECKPOINT = "checkpoints/best_alpha_0p50.pth"`
- For the paper's **headline** (two-pass, no TTA): `USE_TTA = False`, `EROSION_KERNEL = 5`.
- `USE_TTA = True` reproduces the two-pass **+TTA** row only.
- `RUN_ITERATION = True` adds the iteration sweep (slow, ~2–3 h).

## Conventions (same across all experiments)

- Fine-tune: Mask Decoder + last 3 Vision-Encoder blocks; Adam (decoder 1e-4,
  vision 1e-5), cosine schedule, batch 6, early stopping (patience 25), mixed precision.
- Loss: BCE + Dice (α = 0.5) unless the experiment varies it.
- Metrics (mIoU, CrackIoU, Dice, pixel accuracy) are computed **per image and then
  averaged over the test set** (macro-averaging), with a 1e-6 stability constant.
- The binarization threshold is selected on the **validation** set by maximizing
  CrackIoU, then applied unchanged to the test set.
- All headline results are reported **without TTA**.
- Run-to-run variation across independently trained checkpoints is ~0.1–0.3 pp mIoU;
  small differences should be read with that in mind.

---

## Folder map (which code produces which result)

| Folder | Experiment | Paper table(s) |
|---|---|---|
| `01_headline_crack500_eval/` | Crack500 headline evaluation (no TTA) + fine-tuned SAM2 single-pass (empty-prompt) | Headline Crack500 numbers; single-pass row of the controlled table |
| `02_ablation_erosion_kernel_size/` | Erosion kernel size k ∈ {3, 5, 20} | Erosion-kernel ablation |
| `03_ablation_loss_weight_alpha/` | Loss weight α ∈ {0.00, 0.25, 0.50, 0.75, 1.00} | Loss-weight ablation |
| `04_ablation_erosion_on_off_factorial/` | 2×2 factorial: training-erosion × inference-erosion | Erosion on/off factorial |
| `05_reliability_seed_variance/` | 5-seed reliability of refinement (iter 0 / 1 / 2) + Wilcoxon | Seed-variance reliability |
| `06_controlled_baselines/` | Same-protocol reimplementations of PromptLessSAM and Crack-SAM | Controlled baseline comparison |
| `07_cross_dataset_evaluation/` | Per-dataset training and zero-shot transfer from Crack500 | Cross-dataset tables |
| `08_structural_and_stratified_analysis/` | clDice, connected components, skeleton/branch ratios, ASSD + width/contrast/boundary stratification | Structural + stratified tables |
| `09_prompt_quality_correlation/` | Prompt-quality ↔ final-CrackIoU correlation; train-vs-inference prompt stats | Prompt-quality tables |
| `10_processing_time/` | Latency: single-pass, two-pass, two-pass+TTA | Processing-time tables |

Each folder has its own `README.md` with the exact run command and expected numbers.

## Notes on missing variants

- Erosion-kernel k = 10 is reported in the paper but not included here (only
  k ∈ {3, 5, 20} notebooks were available); it uses the same notebook with
  `EROSION_KERNEL = 10`.
- The controlled-baseline table also includes a prompt-free FT-SAM2 baseline,
  classical (morphological / full-image-box) prompts, and a learned U-Net prompt
  source; add those notebooks here if releasing the full controlled table.
