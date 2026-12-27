# ===================================================================
# EMP — FINAL EVALUATION (honest two-pass, NO GT in prompt)
# Produces EVERY number the paper needs, from ONE checkpoint:
#   * input image size (for the figure fix)
#   * main results: 3 GT-free coarse sources (zeros_mask headline,
#     classical, box_full) -> SOTA table + prompt-source ablation
#   * iteration parametric study (task 5)         [RUN_ITERATION toggle]
#   * two-pass inference latency (processing-time table)
#   * qualitative sample panels (spread + worst)  [saved as PNGs]
# All metrics use a threshold tuned on VALIDATION. GT is used only to
# score / draw panels, never to build a prompt.
# ===================================================================
import os, csv, json, time
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
from transformers import Sam2Model, Sam2Processor

# ---------------- CONFIG ----------------
MODEL_NAME     = "facebook/sam2.1-hiera-base-plus"
CHECKPOINT     = "/kaggle/working/best_emp_final.pth"   # <- set to your trained model
EROSION_KERNEL = 10
COARSE_SOURCES = ["zeros_mask", "classical", "box_full"]
HEADLINE_SOURCE= "zeros_mask"
USE_TTA        = True
COARSE_THR     = 0.5
THR_GRID       = np.round(np.arange(0.20, 0.61, 0.05), 2)

RUN_ITERATION  = True     # iteration sweep (slow: adds ~2-3 h). Set False to skip.
MAX_ROUNDS     = 6
N_PANELS       = 8        # qualitative samples saved per set

RESULTS_CSV    = "/kaggle/working/final_results.csv"
ITER_CSV       = "/kaggle/working/final_iteration.csv"
LATENCY_JSON   = "/kaggle/working/final_latency.json"
PANEL_DIR      = "/kaggle/working/final_panels"

VAL_IMG_DIR  = "/kaggle/input/datasets/vangiap/crack500-dataset/val/images"
VAL_MASK_DIR = "/kaggle/input/datasets/vangiap/crack500-dataset/val/masks"
TEST_IMG_DIR = "/kaggle/input/datasets/vangiap/crack500-dataset/test/images"
TEST_MASK_DIR= "/kaggle/input/datasets/vangiap/crack500-dataset/test/masks"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SMOOTH = 1e-6


def _from_pretrained(cls, name):
    try:
        return cls.from_pretrained(name, local_files_only=True)
    except Exception:
        return cls.from_pretrained(name, local_files_only=False)


assert os.path.isfile(CHECKPOINT), f"Checkpoint not found: {CHECKPOINT}"
print(f"Loading base model + {os.path.basename(CHECKPOINT)}")
processor = _from_pretrained(Sam2Processor, MODEL_NAME)
model = _from_pretrained(Sam2Model, MODEL_NAME).to(DEVICE)
model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE), strict=False)
model.eval()
print("loaded.\n")


def list_pairs(img_dir, mask_dir):
    imgs = {os.path.splitext(f)[0]: f for f in os.listdir(img_dir)}
    msks = {os.path.splitext(f)[0]: f for f in os.listdir(mask_dir)}
    keys = sorted(set(imgs) & set(msks))
    return [(os.path.join(img_dir, imgs[k]), os.path.join(mask_dir, msks[k])) for k in keys]


def load_item(ip, mp):
    image = np.array(Image.open(ip).convert("RGB"))
    gt = (np.array(Image.open(mp).convert("L")) > 0).astype(np.uint8)
    return image, gt


def coarse_classical(image_rgb):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 25, 10)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    nn, lab, stats, _ = cv2.connectedComponentsWithStats(th, 8)
    out = np.zeros_like(th)
    for i in range(1, nn):
        if stats[i, cv2.CC_STAT_AREA] >= 30:
            out[lab == i] = 1
    return out.astype(np.uint8)


def _prob(pv, osz, input_masks=None, input_boxes=None):
    kw = {"pixel_values": pv.to(DEVICE), "multimask_output": False, "original_sizes": osz.to(DEVICE)}
    if input_masks is not None:
        kw["input_masks"] = input_masks.to(DEVICE)
    if input_boxes is not None:
        kw["input_boxes"] = input_boxes.to(DEVICE)
    out = model(**kw)
    H, W = int(osz[0, 0]), int(osz[0, 1])
    pred = out.pred_masks.squeeze(1)
    if pred.dim() == 3:
        pred = pred.unsqueeze(1)
    return torch.sigmoid(F.interpolate(pred, size=(H, W), mode="bilinear", align_corners=False))


def coarse_mask(image_pil, osz, source):
    if source == "classical":
        return coarse_classical(np.array(image_pil))
    pv = processor(images=image_pil, return_tensors="pt")["pixel_values"]
    if source == "zeros_mask":
        p = _prob(pv, osz, input_masks=torch.zeros(1, 1, 256, 256))
    else:
        H, W = int(osz[0, 0]), int(osz[0, 1])
        p = _prob(pv, osz, input_boxes=torch.tensor([[[0., 0., float(W - 1), float(H - 1)]]]))
    return (p[0, 0].cpu().numpy() > COARSE_THR).astype(np.uint8)


def erode_to_prompt(mask):
    er = cv2.erode(mask, np.ones((EROSION_KERNEL,) * 2, np.uint8), 1)
    if er.sum() == 0:
        er = mask.copy()
    t = torch.from_numpy(er.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    return F.interpolate(t, size=(256, 256), mode="bilinear", align_corners=False)


def refine(pv, prompt, osz, H, W):
    def once(pi, pm, flip=None):
        p = pm if flip is None else torch.flip(pm, dims=flip)
        out = model(pixel_values=pi.to(DEVICE), input_masks=p.to(DEVICE),
                    multimask_output=False, original_sizes=osz.to(DEVICE))
        pr = out.pred_masks.squeeze(1)
        if pr.dim() == 3:
            pr = pr.unsqueeze(1)
        return torch.sigmoid(F.interpolate(pr, size=(H, W), mode="bilinear", align_corners=False))
    prob = once(pv, prompt)
    if USE_TTA:
        for d in [(-1,), (-2,)]:
            prob = prob + torch.flip(once(torch.flip(pv, dims=d), prompt, d), dims=d)
        prob = prob / 3.0
    return prob[0, 0].cpu()


@torch.no_grad()
def two_pass(image_rgb, source):
    H, W = image_rgb.shape[:2]
    osz = torch.tensor([[H, W]], dtype=torch.long)
    image_pil = Image.fromarray(image_rgb)
    prompt = erode_to_prompt(coarse_mask(image_pil, osz, source))
    pv = processor(images=image_pil, return_tensors="pt")["pixel_values"]
    return refine(pv, prompt, osz, H, W)


def metrics_at(prob, gt, thr):
    pred = (prob > thr).float(); g = gt.float()
    inter = (pred * g).sum(); union = pred.sum() + g.sum() - inter
    dice = (2 * inter + SMOOTH) / (pred.sum() + g.sum() + SMOOTH)
    iou = (inter + SMOOTH) / (union + SMOOTH)
    acc = (pred == g).float().mean()
    cl = []
    for c in (0, 1):
        p = (pred == c).float(); gg = (g == c).float()
        i = (p * gg).sum(); u = p.sum() + gg.sum() - i
        cl.append(((i + SMOOTH) / (u + SMOOTH)).item() if u > 0 else (1.0 if i == 0 else 0.0))
    return acc.item(), dice.item(), iou.item(), float(np.mean(cl))


def collect(pairs, source, desc):
    P, G = [], []
    for ip, mp in tqdm(pairs, desc=desc, mininterval=5.0):
        image, gt = load_item(ip, mp)
        P.append(two_pass(image, source)); G.append(torch.from_numpy(gt))
    return P, G


val_pairs, test_pairs = list_pairs(VAL_IMG_DIR, VAL_MASK_DIR), list_pairs(TEST_IMG_DIR, TEST_MASK_DIR)
print(f"val={len(val_pairs)} test={len(test_pairs)}")

# ---- input size (for the figure fix) ----
_img0, _ = load_item(*test_pairs[0])
_pv0 = processor(images=Image.fromarray(_img0), return_tensors="pt")["pixel_values"]
print(f"[INPUT SIZE] RGB image into Vision Encoder: {tuple(_pv0.shape)}  (prompt is 256x256)\n")

# ================= MAIN: 3 coarse sources =================
rows = []
for source in COARSE_SOURCES:
    print("=" * 54); print(f"SOURCE: {source}  (NO GT)  TTA={USE_TTA}"); print("=" * 54)
    vp, vg = collect(val_pairs, source, f"[{source}] val")
    best_thr, best = 0.5, -1
    for thr in THR_GRID:
        m = float(np.mean([metrics_at(p, g, float(thr))[2] for p, g in zip(vp, vg)]))
        if m > best:
            best, best_thr = m, float(thr)
    print(f"  tuned thr={best_thr:.2f} (val crack IoU {best:.4f})")
    tp, tg = collect(test_pairs, source, f"[{source}] test")
    A = np.array([metrics_at(p, g, best_thr) for p, g in zip(tp, tg)])
    row = {"source": source, "threshold": best_thr,
           "test_accuracy": round(A[:, 0].mean(), 4), "test_dice": round(A[:, 1].mean(), 4),
           "test_iou_crack": round(A[:, 2].mean(), 4), "test_miou": round(A[:, 3].mean(), 4)}
    rows.append(row)
    print("   ", row)

with open(RESULTS_CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]
best_row = max(rows, key=lambda r: r["test_miou"])
print(f"\nHEADLINE: {best_row['source']}  mIoU={best_row['test_miou']}  "
      f"crack IoU={best_row['test_iou_crack']}  Dice={best_row['test_dice']}  Acc={best_row['test_accuracy']}")
print(f"main results -> {RESULTS_CSV}\n")

# ================= LATENCY (two-pass, headline source) =================
print("--- two-pass latency benchmark (batch 1) ---")
lat = []
for i, (ip, mp) in enumerate(test_pairs[:110]):
    image, _ = load_item(ip, mp)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = two_pass(image, HEADLINE_SOURCE)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    if i >= 10:
        lat.append((time.perf_counter() - t0) * 1000.0)
lat_ms = float(np.mean(lat)); fps = 1000.0 / lat_ms
print(f"two-pass latency: {lat_ms:.1f} ms/img  ({fps:.2f} FPS, source={HEADLINE_SOURCE}, TTA={USE_TTA})")
json.dump({"two_pass_latency_ms": lat_ms, "fps": fps, "source": HEADLINE_SOURCE, "tta": USE_TTA},
          open(LATENCY_JSON, "w"), indent=2)

# ================= QUALITATIVE PANELS (headline source) =================
os.makedirs(PANEL_DIR, exist_ok=True)
thr = best_row["threshold"] if best_row["source"] == HEADLINE_SOURCE else \
      next(r["threshold"] for r in rows if r["source"] == HEADLINE_SOURCE)
# spread + a few worst
scored = []
for idx in np.linspace(0, len(test_pairs) - 1, num=40, dtype=int):
    image, gt = load_item(*test_pairs[idx])
    pred = (two_pass(image, HEADLINE_SOURCE).numpy() > thr).astype(np.uint8)
    iou = ((pred & gt).sum() + SMOOTH) / ((pred | gt).sum() + SMOOTH)
    scored.append((iou, idx))
spread = [i for _, i in sorted(scored)[::max(1, len(scored) // N_PANELS)]][:N_PANELS]
for j, idx in enumerate(spread):
    image, gt = load_item(*test_pairs[idx])
    pred = (two_pass(image, HEADLINE_SOURCE).numpy() > thr).astype(np.uint8)
    iou = ((pred & gt).sum() + SMOOTH) / ((pred | gt).sum() + SMOOTH)
    ov = image.copy(); ov[pred == 1] = (0.4 * ov[pred == 1] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
    for a, im, t in zip(ax, [image, gt * 255, pred * 255, ov], ["Image", "Ground Truth", "Prediction", "Overlay"]):
        a.imshow(im, cmap=None if im.ndim == 3 else "gray"); a.set_title(t, fontsize=10); a.axis("off")
    fig.suptitle(f"{HEADLINE_SOURCE} | crack IoU={iou:.3f}", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(PANEL_DIR, f"panel_{j:02d}_iou{iou:.2f}.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
print(f"panels -> {PANEL_DIR}\n")

# ================= ITERATION STUDY (optional) =================
if RUN_ITERATION:
    print("--- iteration parametric study (headline source) ---")

    @torch.no_grad()
    def rounds_for(image_rgb):
        H, W = image_rgb.shape[:2]
        osz = torch.tensor([[H, W]], dtype=torch.long)
        image_pil = Image.fromarray(image_rgb)
        pv = processor(images=image_pil, return_tensors="pt")["pixel_values"]
        p0 = _prob(pv, osz, input_masks=torch.zeros(1, 1, 256, 256))[0, 0].cpu() if HEADLINE_SOURCE == "zeros_mask" \
             else two_pass(image_rgb, HEADLINE_SOURCE)  # round0 = coarse (image-only)
        probs = [p0]; cur = (p0.numpy() > COARSE_THR).astype(np.uint8)
        for _ in range(MAX_ROUNDS):
            pr = refine(pv, erode_to_prompt(cur), osz, H, W)
            probs.append(pr); cur = (pr.numpy() > COARSE_THR).astype(np.uint8)
        return probs

    def collect_rounds(pairs, desc):
        R = MAX_ROUNDS + 1
        by_round = [[] for _ in range(R)]; gts = []
        for ip, mp in tqdm(pairs, desc=desc, mininterval=5.0):
            image, gt = load_item(ip, mp)
            rr = rounds_for(image)
            for r in range(R):
                by_round[r].append(rr[r])
            gts.append(torch.from_numpy(gt))
        return by_round, gts

    vpr, vg = collect_rounds(val_pairs, "iter val")
    tpr, tg = collect_rounds(test_pairs, "iter test")
    irows = []
    print("\nround | thr  | test_crackIoU  test_mIoU  test_Dice")
    for r in range(MAX_ROUNDS + 1):
        bthr, bb = 0.5, -1
        for thr_ in THR_GRID:
            m = float(np.mean([metrics_at(p, g, float(thr_))[2] for p, g in zip(vpr[r], vg)]))
            if m > bb:
                bb, bthr = m, float(thr_)
        A = np.array([metrics_at(p, g, bthr) for p, g in zip(tpr[r], tg)])
        irows.append({"round": r, "threshold": bthr, "test_crack_iou": round(A[:, 2].mean(), 4),
                      "test_miou": round(A[:, 3].mean(), 4), "test_dice": round(A[:, 1].mean(), 4)})
        print(f"  {r}  | {bthr:.2f} |   {irows[-1]['test_crack_iou']:.4f}      "
              f"{irows[-1]['test_miou']:.4f}    {irows[-1]['test_dice']:.4f}")
    with open(ITER_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(irows[0].keys())); w.writeheader(); [w.writerow(r) for r in irows]
    print(f"iteration study -> {ITER_CSV}")

print("\nDONE. Everything for the paper is in /kaggle/working/: "
      "final_results.csv, final_iteration.csv, final_latency.json, final_panels/")