# ===================================================================
# EXPERIMENT 2 (SINGLE-ALPHA)  —  L = ALPHA*BCE + (1-ALPHA)*Dice
# Run this 5 times, changing ONLY  ALPHA  each run:
#     0.00, 0.25, 0.50, 0.75, 1.00
# Each run: trains one model, evaluates NO-TTA two-pass (zeros source),
# and APPENDS one row to alpha_ablation.csv. After 5 runs you have the
# full table. Everything except ALPHA is identical across runs.
# ===================================================================
import os, re, csv, json, time, random
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
from transformers import Sam2Model, Sam2Processor

torch.backends.cudnn.benchmark = True

# ============ CHANGE ONLY THIS EACH RUN ============
ALPHA          = 0.50        # <<< set to 0.00 / 0.25 / 0.50 / 0.75 / 1.00, one per run
# ===================================================

# ---- everything below is identical across all alpha runs ----
MODEL_NAME     = "facebook/sam2.1-hiera-base-plus"
EROSION_KERNEL = 5
EPOCHS         = 100
PATIENCE       = 25
BATCH_SIZE     = 6
LR_DECODER     = 1e-4
LR_VISION      = 1e-5
UNFREEZE_LAST_VISION_BLOCKS = 3
VAL_FROM_EPOCH = 5
NUM_WORKERS    = 4
USE_AMP        = True
SEED           = 42
WEIGHT_DECAY   = 0.0

USE_TTA        = False
COARSE_THR     = 0.5
THR_GRID       = np.round(np.arange(0.20, 0.61, 0.05), 2)
EMPTY_FALLBACK = True

TRAIN_IMG_DIR = "/kaggle/input/datasets/vangiap/crack500-dataset/train/images"
TRAIN_MASK_DIR= "/kaggle/input/datasets/vangiap/crack500-dataset/train/masks"
VAL_IMG_DIR   = "/kaggle/input/datasets/vangiap/crack500-dataset/val/images"
VAL_MASK_DIR  = "/kaggle/input/datasets/vangiap/crack500-dataset/val/masks"
TEST_IMG_DIR  = "/kaggle/input/datasets/vangiap/crack500-dataset/test/images"
TEST_MASK_DIR = "/kaggle/input/datasets/vangiap/crack500-dataset/test/masks"

TAG       = f"{ALPHA:.2f}".replace(".", "p")
OUT_CKPT  = f"/kaggle/working/best_alpha_{TAG}.pth"
OUT_CSV   = "/kaggle/working/alpha_ablation.csv"   # shared across runs (appended)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SMOOTH = 1e-6
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
print(f"===== ALPHA = {ALPHA:.2f}  (loss = {ALPHA:.2f}*BCE + {1-ALPHA:.2f}*Dice) | TTA={USE_TTA} =====")


def _from_pretrained(cls, name):
    try:    return cls.from_pretrained(name, local_files_only=True)
    except Exception: return cls.from_pretrained(name, local_files_only=False)

def list_pairs(img_dir, mask_dir):
    imgs = {os.path.splitext(f)[0]: f for f in os.listdir(img_dir)}
    msks = {os.path.splitext(f)[0]: f for f in os.listdir(mask_dir)}
    keys = sorted(set(imgs) & set(msks))
    return [(os.path.join(img_dir, imgs[k]), os.path.join(mask_dir, msks[k])) for k in keys]

def load_item(ip, mp):
    image = np.array(Image.open(ip).convert("RGB"))
    gt = (np.array(Image.open(mp).convert("L")) > 0).astype(np.uint8)
    return image, gt

def erode_k(mask, k):
    return cv2.erode(mask, np.ones((k, k), np.uint8), iterations=1)

def degrade_prompt(gt, k_base=EROSION_KERNEL, rng=None):
    if rng is None: rng = np.random.default_rng()
    g = gt.astype(np.uint8).copy()
    if g.sum() == 0: return g
    r = rng.random()
    if r < 0.15:
        er = erode_k(g, k_base); return er if er.sum() > 0 else g
    if r < 0.27:
        n, lab = cv2.connectedComponents(g)
        keep = [c for c in range(1, n) if rng.random() < 0.25]
        return np.isin(lab, keep).astype(np.uint8) if keep else np.zeros_like(g)
    out = g.copy(); ksz = int(rng.integers(1, 8))
    out = (cv2.erode if rng.random() < 0.6 else cv2.dilate)(out, np.ones((ksz, ksz), np.uint8), 1)
    if rng.random() < 0.6:
        H, W = out.shape
        M = np.float32([[1, 0, int(rng.integers(-6, 7))], [0, 1, int(rng.integers(-6, 7))]])
        out = cv2.warpAffine(out, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
    if rng.random() < 0.5:
        n, lab = cv2.connectedComponents(out)
        for c in range(1, n):
            if rng.random() < 0.3: out[lab == c] = 0
    if rng.random() < 0.5:
        H, W = out.shape
        for _ in range(int(rng.integers(1, 5))):
            cv2.ellipse(out, (int(rng.integers(0, W)), int(rng.integers(0, H))),
                        (int(rng.integers(3, 15)), int(rng.integers(3, 15))),
                        int(rng.integers(0, 180)), 0, 360, 1, -1)
    if rng.random() < 0.4:
        e = erode_k(out, k_base)
        if e.sum() > 0: out = e
    return out.astype(np.uint8)

def to_prompt(mask):
    er = erode_k(mask, EROSION_KERNEL)
    if er.sum() == 0: er = mask.copy()
    t = torch.from_numpy(er.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    return F.interpolate(t, size=(256, 256), mode="bilinear", align_corners=False).squeeze(0)

processor = _from_pretrained(Sam2Processor, MODEL_NAME)

class EMPDataset(Dataset):
    def __init__(self, pairs, train=True): self.pairs, self.train = pairs, train
    def __len__(self): return len(self.pairs)
    def __getitem__(self, idx):
        ip, mp = self.pairs[idx]
        image = np.array(Image.open(ip).convert("RGB"))
        gt = (np.array(Image.open(mp).convert("L")) > 0).astype(np.uint8)
        if self.train:
            if random.random() < 0.5: image, gt = image[:, ::-1].copy(), gt[:, ::-1].copy()
            if random.random() < 0.5: image, gt = image[::-1].copy(), gt[::-1].copy()
            coarse = degrade_prompt(gt, rng=np.random.default_rng())
        else:
            coarse = degrade_prompt(gt, rng=np.random.default_rng(SEED + idx))
        px = processor(images=Image.fromarray(image), return_tensors="pt")["pixel_values"][0]
        return {"pixel_values": px, "input_masks": to_prompt(coarse),
                "gt": torch.from_numpy(gt.astype(np.float32)),
                "original_sizes": torch.tensor(gt.shape, dtype=torch.long)}

# -------- model + freezing --------
print(f"Loading {MODEL_NAME}")
model = _from_pretrained(Sam2Model, MODEL_NAME).to(DEVICE)
block_ids = {int(m.group(1)) for n, _ in model.named_parameters()
             if "vision_encoder" in n and (m := re.search(r"blocks\.(\d+)\.", n))}
last_blocks = ({max(block_ids) - i for i in range(UNFREEZE_LAST_VISION_BLOCKS)}
               if (block_ids and UNFREEZE_LAST_VISION_BLOCKS) else set())
for p in model.parameters(): p.requires_grad = False
dec, vis = [], []
for n, p in model.named_parameters():
    if n.startswith("mask_decoder"): p.requires_grad = True; dec.append(p)
    elif "vision_encoder" in n and (m := re.search(r"blocks\.(\d+)\.", n)) and int(m.group(1)) in last_blocks:
        p.requires_grad = True; vis.append(p)
groups = [{"params": dec, "lr": LR_DECODER}] + ([{"params": vis, "lr": LR_VISION}] if vis else [])
optimizer = torch.optim.Adam(groups, weight_decay=WEIGHT_DECAY)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"trainable = {trainable:,} / {total:,} ({100*trainable/total:.2f}%) | unfrozen blocks {sorted(last_blocks)}")

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
bce = nn.BCEWithLogitsLoss()
scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

def dice_loss(logits, gt):
    p = torch.sigmoid(logits); inter = (p * gt).sum()
    return 1 - (2 * inter + SMOOTH) / (p.sum() + gt.sum() + SMOOTH)

def forward_logits(batch):
    pv = batch["pixel_values"].to(DEVICE, non_blocking=True)
    out = model(pixel_values=pv, input_masks=batch["input_masks"].to(DEVICE, non_blocking=True),
                multimask_output=False, original_sizes=batch["original_sizes"].to(DEVICE, non_blocking=True))
    pred = out.pred_masks.squeeze(1)
    if pred.dim() == 3: pred = pred.unsqueeze(1)
    gt = batch["gt"].to(DEVICE, non_blocking=True).unsqueeze(1)
    return F.interpolate(pred, size=gt.shape[-2:], mode="bilinear", align_corners=False), gt

@torch.no_grad()
def val_miou(loader):
    model.eval(); mious = []
    for batch in loader:
        with torch.cuda.amp.autocast(enabled=USE_AMP):
            logits, gt = forward_logits(batch)
        pred = (torch.sigmoid(logits.float()) > 0.5).float()
        for b in range(pred.shape[0]):
            p, g = pred[b, 0], gt[b, 0]; cl = []
            for c in (0, 1):
                pc, gc = (p == c).float(), (g == c).float()
                i = (pc * gc).sum(); u = pc.sum() + gc.sum() - i
                cl.append(((i + SMOOTH) / (u + SMOOTH)).item() if u > 0 else (1.0 if i == 0 else 0.0))
            mious.append(float(np.mean(cl)))
    return float(np.mean(mious))

# -------- train --------
train_pairs = list_pairs(TRAIN_IMG_DIR, TRAIN_MASK_DIR)
val_pairs   = list_pairs(VAL_IMG_DIR, VAL_MASK_DIR)
test_pairs  = list_pairs(TEST_IMG_DIR, TEST_MASK_DIR)
print(f"train={len(train_pairs)} val={len(val_pairs)} test={len(test_pairs)}")
tr = DataLoader(EMPDataset(train_pairs, True), batch_size=BATCH_SIZE, shuffle=True,
                num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=(NUM_WORKERS > 0))
va = DataLoader(EMPDataset(val_pairs, False), batch_size=BATCH_SIZE, shuffle=False,
                num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=(NUM_WORKERS > 0))

best, since = -1.0, 0
for epoch in range(1, EPOCHS + 1):
    model.train(); run = 0.0; t0 = time.perf_counter()
    for batch in tqdm(tr, desc=f"[a={ALPHA:.2f}] ep {epoch}/{EPOCHS}", leave=False, mininterval=15):
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=USE_AMP):
            logits, gt = forward_logits(batch)
            loss = ALPHA * bce(logits, gt) + (1.0 - ALPHA) * dice_loss(logits, gt)
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        run += loss.item()
    scheduler.step()
    vm = val_miou(va) if epoch >= VAL_FROM_EPOCH else 0.0
    tag = ""
    if vm > best:
        best, since = vm, 0; torch.save(model.state_dict(), OUT_CKPT); tag = "  <- best, saved"
    elif epoch >= VAL_FROM_EPOCH:
        since += 1
    print(f"[a={ALPHA:.2f}] ep {epoch}: train_loss={run/len(tr):.4f} val_miou={vm:.4f} "
          f"({time.perf_counter()-t0:.0f}s){tag}")
    if since >= PATIENCE:
        print(f"[a={ALPHA:.2f}] early stop (no val gain in {PATIENCE})"); break
print(f"[a={ALPHA:.2f}] best val mIoU = {best:.4f} | saved -> {OUT_CKPT}")

# -------- NO-TTA two-pass evaluation (zeros source) --------
model.load_state_dict(torch.load(OUT_CKPT, map_location=DEVICE), strict=False); model.eval()

def _prob(pv, osz, input_masks):
    out = model(pixel_values=pv.to(DEVICE), input_masks=input_masks.to(DEVICE),
                multimask_output=False, original_sizes=osz.to(DEVICE))
    H, W = int(osz[0, 0]), int(osz[0, 1])
    pred = out.pred_masks.squeeze(1)
    if pred.dim() == 3: pred = pred.unsqueeze(1)
    return torch.sigmoid(F.interpolate(pred, size=(H, W), mode="bilinear", align_corners=False))

def erode_to_prompt(mask):
    er = cv2.erode(mask, np.ones((EROSION_KERNEL,) * 2, np.uint8), 1)
    if er.sum() == 0 and EMPTY_FALLBACK: er = mask.copy()
    t = torch.from_numpy(er.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    return F.interpolate(t, size=(256, 256), mode="bilinear", align_corners=False)

@torch.no_grad()
def two_pass_zeros(image_rgb):
    H, W = image_rgb.shape[:2]
    osz = torch.tensor([[H, W]], dtype=torch.long)
    pil = Image.fromarray(image_rgb)
    pv = processor(images=pil, return_tensors="pt")["pixel_values"]
    coarse = (_prob(pv, osz, torch.zeros(1, 1, 256, 256))[0, 0].cpu().numpy() > COARSE_THR).astype(np.uint8)
    return _prob(pv, osz, erode_to_prompt(coarse))[0, 0].cpu()   # single refinement, NO TTA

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

print("evaluating (no TTA)...")
vp = [(two_pass_zeros(load_item(ip, mp)[0]), torch.from_numpy(load_item(ip, mp)[1]))
      for ip, mp in tqdm(val_pairs, desc="val", mininterval=5)]
best_thr, bb = 0.5, -1
for thr in THR_GRID:
    m = float(np.mean([metrics_at(p, g, float(thr))[2] for p, g in vp]))
    if m > bb: bb, best_thr = m, float(thr)
A = np.array([metrics_at(two_pass_zeros(load_item(ip, mp)[0]), torch.from_numpy(load_item(ip, mp)[1]), best_thr)
              for ip, mp in tqdm(test_pairs, desc="test", mininterval=5)])
res = {"alpha": ALPHA, "best_val_miou": round(best, 4), "threshold": best_thr,
       "test_accuracy": round(A[:, 0].mean(), 4), "test_dice": round(A[:, 1].mean(), 4),
       "test_crack_iou": round(A[:, 2].mean(), 4), "test_miou": round(A[:, 3].mean(), 4),
       "checkpoint": os.path.basename(OUT_CKPT)}

# -------- APPEND row to shared CSV (creates header once) --------
fields = ["alpha", "best_val_miou", "threshold", "test_accuracy", "test_dice",
          "test_crack_iou", "test_miou", "checkpoint"]
newfile = not os.path.isfile(OUT_CSV)
with open(OUT_CSV, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    if newfile: w.writeheader()
    w.writerow(res)

print("\n=== RESULT (alpha = %.2f, NO TTA) ===" % ALPHA)
print(res)
print(f"\nappended to {OUT_CSV}")
print("LaTeX row:  %.2f & %.2f & %.2f & %.2f & %.2f \\\\" %
      (ALPHA, res['test_miou']*100, res['test_crack_iou']*100, res['test_dice']*100, res['test_accuracy']*100))
print("Run again with the next ALPHA value. After all 5, the CSV has the full table.")
