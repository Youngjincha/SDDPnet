# ===================================================================
# PromptLessSAM (reimplementation) — same-protocol baseline for R2.5
# -------------------------------------------------------------------
# PromptLessSAM [Hendo et al., 2026] removes explicit prompting by
# REPLACING SAM's mask decoder with a lightweight task-specific decoder.
# This script reimplements that idea under SDDPNet's IDENTICAL protocol:
#   - SAM2 Hiera image (vision) encoder, last 3 blocks fine-tuned
#   - SAM2 prompt encoder + mask decoder DISCARDED (not used)
#   - a lightweight conv decoder predicts the mask directly from the
#     image embedding (no prompt at all, single forward pass)
#   - same splits, augmentation, BCE+Dice (alpha=0.5), Adam, cosine LR,
#     patience, and validation-selected CrackIoU threshold grid.
# Output: /kaggle/working/promptlesssam_reimpl.csv
#
# >>> ONE API-DEPENDENT SPOT: the image_embed() helper below. If your
#     transformers version exposes the SAM2 image embedding differently,
#     adjust ONLY that function (it must return a [B, C, h, w] tensor).
# ===================================================================
import os, re, csv, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
from transformers import Sam2Model, Sam2Processor

torch.backends.cudnn.benchmark = True

MODEL_NAME     = "facebook/sam2.1-hiera-base-plus"
EPOCHS         = 40
PATIENCE       = 25
BATCH_SIZE     = 6
LR_DECODER     = 1e-4          # new lightweight decoder
LR_VISION      = 1e-5          # last 3 vision-encoder blocks
UNFREEZE_LAST_VISION_BLOCKS = 3
VAL_FROM_EPOCH = 5
NUM_WORKERS    = 4
USE_AMP        = True
WEIGHT_DECAY   = 0.0
SEED           = 42
ALPHA          = 0.5
THR_GRID       = np.round(np.arange(0.20, 0.61, 0.05), 2)
SMOOTH         = 1e-6

TRAIN_IMG_DIR = "/kaggle/input/datasets/vangiap/crack500-dataset/train/images"
TRAIN_MASK_DIR= "/kaggle/input/datasets/vangiap/crack500-dataset/train/masks"
VAL_IMG_DIR   = "/kaggle/input/datasets/vangiap/crack500-dataset/val/images"
VAL_MASK_DIR  = "/kaggle/input/datasets/vangiap/crack500-dataset/val/masks"
TEST_IMG_DIR  = "/kaggle/input/datasets/vangiap/crack500-dataset/test/images"
TEST_MASK_DIR = "/kaggle/input/datasets/vangiap/crack500-dataset/test/masks"

OUT_CSV = "/kaggle/working/promptlesssam_reimpl.csv"
CKPT    = "/kaggle/working/promptlesssam_reimpl.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
print("===== PromptLessSAM reimplementation | decoder-replacement, prompt-free, single pass =====")


def _fp(cls, n):
    try:    return cls.from_pretrained(n, local_files_only=True)
    except: return cls.from_pretrained(n, local_files_only=False)

def lpair(a, b):
    ia = {os.path.splitext(f)[0]: f for f in os.listdir(a)}
    ib = {os.path.splitext(f)[0]: f for f in os.listdir(b)}
    return [(os.path.join(a, ia[k]), os.path.join(b, ib[k])) for k in sorted(set(ia) & set(ib))]

def load_it(ip, mp):
    return np.array(Image.open(ip).convert("RGB")), (np.array(Image.open(mp).convert("L")) > 0).astype(np.uint8)

processor = _fp(Sam2Processor, MODEL_NAME)


# -------------------------------------------------------------------
# >>> API-DEPENDENT: return the SAM2 dense image embedding [B, C, h, w]
# -------------------------------------------------------------------
def image_embed(sam2, pv):
    pv = pv.to(DEVICE)
    # Preferred HF path
    if hasattr(sam2, "get_image_embeddings"):
        emb = sam2.get_image_embeddings(pixel_values=pv)
        if isinstance(emb, (list, tuple)): emb = emb[-1]
        if hasattr(emb, "last_hidden_state"): emb = emb.last_hidden_state
        if torch.is_tensor(emb):
            if emb.dim() == 4: return emb
            if emb.dim() == 3:  # [B, N, C] -> [B, C, h, w]
                b, n, c = emb.shape; s = int(round(n ** 0.5)); return emb.transpose(1, 2).reshape(b, c, s, s)
    # Fallback: run the vision encoder directly
    out = sam2.vision_encoder(pixel_values=pv)
    emb = getattr(out, "last_hidden_state", out)
    if isinstance(emb, (list, tuple)): emb = emb[-1]
    if emb.dim() == 3:
        b, n, c = emb.shape; s = int(round(n ** 0.5)); emb = emb.transpose(1, 2).reshape(b, c, s, s)
    return emb


class LiteDecoder(nn.Module):
    """Lightweight replacement decoder: image embedding -> mask logits (4x upsample)."""
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 128, 3, padding=1), nn.GroupNorm(16, 128), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 1, 1))
    def forward(self, x): return self.net(x)


class PromptLessSAM(nn.Module):
    def __init__(self, sam2, in_ch):
        super().__init__()
        self.sam2 = sam2          # used ONLY for the image embedding
        self.decoder = LiteDecoder(in_ch)
    def forward(self, pixel_values):
        emb = image_embed(self.sam2, pixel_values)      # [B, C, h, w]
        return self.decoder(emb)                         # [B, 1, H', W']


class DS(Dataset):
    def __init__(self, p, train): self.p, self.train = p, train
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        ip, mp = self.p[i]; img, gt = load_it(ip, mp)
        if self.train:
            if random.random() < 0.5: img, gt = img[:, ::-1].copy(), gt[:, ::-1].copy()
            if random.random() < 0.5: img, gt = img[::-1].copy(), gt[::-1].copy()
        px = processor(images=Image.fromarray(img), return_tensors="pt")["pixel_values"][0]
        return {"pixel_values": px,
                "gt": torch.from_numpy(gt.astype(np.float32)),
                "original_sizes": torch.tensor(gt.shape, dtype=torch.long)}


def build(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    sam2 = _fp(Sam2Model, MODEL_NAME).to(DEVICE)
    # infer embedding channels with a dummy forward
    with torch.no_grad():
        dummy = processor(images=Image.fromarray(np.zeros((64, 64, 3), np.uint8)), return_tensors="pt")["pixel_values"]
        in_ch = image_embed(sam2, dummy).shape[1]
    print(f"image-embedding channels = {in_ch}")
    model = PromptLessSAM(sam2, in_ch).to(DEVICE)

    # freeze all of SAM2, then unfreeze the last N vision-encoder blocks
    bids = {int(x.group(1)) for n, _ in sam2.named_parameters()
            if "vision_encoder" in n and (x := re.search(r"blocks\.(\d+)\.", n))}
    lb = {max(bids) - i for i in range(UNFREEZE_LAST_VISION_BLOCKS)} if bids else set()
    for p in sam2.parameters(): p.requires_grad = False
    vis = []
    for n, p in sam2.named_parameters():
        if "vision_encoder" in n and (x := re.search(r"blocks\.(\d+)\.", n)) and int(x.group(1)) in lb:
            p.requires_grad = True; vis.append(p)
    dec = list(model.decoder.parameters())
    for p in dec: p.requires_grad = True

    opt = torch.optim.Adam([{"params": dec, "lr": LR_DECODER}] + ([{"params": vis, "lr": LR_VISION}] if vis else []),
                           weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    trn = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in model.parameters())
    print(f"trainable = {trn:,} / {tot:,} ({100*trn/tot:.2f}%) | unfrozen vision blocks {sorted(lb)}")
    return model, opt, sch


bce = nn.BCEWithLogitsLoss(); scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

def dl(lo, gt):
    p = torch.sigmoid(lo); i = (p * gt).sum()
    return 1 - (2 * i + SMOOTH) / (p.sum() + gt.sum() + SMOOTH)

def fwd(model, b):
    lo = model(b["pixel_values"].to(DEVICE))
    if lo.dim() == 3: lo = lo.unsqueeze(1)
    gt = b["gt"].to(DEVICE).unsqueeze(1)
    return F.interpolate(lo, size=gt.shape[-2:], mode="bilinear", align_corners=False), gt

@torch.no_grad()
def vmiou(model, ld):
    model.eval(); ms = []
    for b in ld:
        with torch.cuda.amp.autocast(enabled=USE_AMP):
            lo, gt = fwd(model, b)
        pr = (torch.sigmoid(lo.float()) > 0.5).float()
        for k in range(pr.shape[0]):
            p, g = pr[k, 0], gt[k, 0]; cl = []
            for c in (0, 1):
                pc, gc = (p == c).float(), (g == c).float()
                i = (pc * gc).sum(); u = pc.sum() + gc.sum() - i
                cl.append(((i + SMOOTH) / (u + SMOOTH)).item() if u > 0 else (1.0 if i == 0 else 0.0))
            ms.append(float(np.mean(cl)))
    return float(np.mean(ms))

def train():
    model, opt, sch = build(SEED)
    tr = DataLoader(DS(lpair(TRAIN_IMG_DIR, TRAIN_MASK_DIR), True), batch_size=BATCH_SIZE, shuffle=True,
                    num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=(NUM_WORKERS > 0))
    va = DataLoader(DS(lpair(VAL_IMG_DIR, VAL_MASK_DIR), False), batch_size=BATCH_SIZE, shuffle=False,
                    num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=(NUM_WORKERS > 0))
    best, since = -1, 0
    for ep in range(1, EPOCHS + 1):
        model.train(); run = 0
        for b in tqdm(tr, desc=f"[PLS] {ep}/{EPOCHS}", leave=False, mininterval=15):
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=USE_AMP):
                lo, gt = fwd(model, b); loss = ALPHA * bce(lo, gt) + (1 - ALPHA) * dl(lo, gt)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); run += loss.item()
        sch.step(); vm = vmiou(model, va) if ep >= VAL_FROM_EPOCH else 0.0
        if vm > best: best, since = vm, 0; torch.save(model.state_dict(), CKPT); mark = " <- best"
        else: since += (ep >= VAL_FROM_EPOCH); mark = ""
        print(f"[PLS] ep {ep}: loss={run/len(tr):.4f} val={vm:.4f}{mark}")
        if since >= PATIENCE: print("early stop"); break
    print(f"[PLS] best={best:.4f} -> {CKPT}")
    return model, best

@torch.no_grad()
def prob(model, pv, osz):
    lo = model(pv.to(DEVICE))
    if lo.dim() == 3: lo = lo.unsqueeze(1)
    H, W = int(osz[0, 0]), int(osz[0, 1])
    return torch.sigmoid(F.interpolate(lo, size=(H, W), mode="bilinear", align_corners=False)).cpu()

def met(p, gt, t):
    pr = (p > t).float(); g = gt.float()
    i = (pr * g).sum(); u = pr.sum() + g.sum() - i; cl = []
    for c in (0, 1):
        pc, gc = (pr == c).float(), (g == c).float()
        ii = (pc * gc).sum(); uu = pc.sum() + gc.sum() - ii
        cl.append(((ii + SMOOTH) / (uu + SMOOTH)).item() if uu > 0 else (1.0 if ii == 0 else 0.0))
    return dict(acc=(pr == g).float().mean().item(),
                dice=((2 * i + SMOOTH) / (pr.sum() + g.sum() + SMOOTH)).item(),
                crack_iou=((i + SMOOTH) / (u + SMOOTH)).item(), miou=float(np.mean(cl)))

def acsv(path, row):
    new = not os.path.isfile(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new: w.writeheader()
        w.writerow(row)

model, best = train()
model.load_state_dict(torch.load(CKPT, map_location=DEVICE), strict=False); model.eval()

# threshold on val (CrackIoU), single pass, prompt-free
vp = []
for ip, mp in tqdm(lpair(VAL_IMG_DIR, VAL_MASK_DIR), desc="val", mininterval=5):
    img, gt = load_it(ip, mp); H, W = img.shape[:2]
    pv = processor(images=Image.fromarray(img), return_tensors="pt")["pixel_values"]
    vp.append((prob(model, pv, torch.tensor([[H, W]], dtype=torch.long)), torch.from_numpy(gt)))
bt, b = 0.5, -1
for t in THR_GRID:
    v = float(np.mean([met(p, g, float(t))["crack_iou"] for p, g in vp]))
    if v > b: b, bt = v, float(t)

res = []
for ip, mp in tqdm(lpair(TEST_IMG_DIR, TEST_MASK_DIR), desc="test", mininterval=5):
    img, gt = load_it(ip, mp); H, W = img.shape[:2]
    pv = processor(images=Image.fromarray(img), return_tensors="pt")["pixel_values"]
    res.append(met(prob(model, pv, torch.tensor([[H, W]], dtype=torch.long)), torch.from_numpy(gt), bt))
agg = {k: float(np.mean([r[k] for r in res])) for k in ["acc", "dice", "crack_iou", "miou"]}
row = dict(method="PromptLessSAM_reimpl", best_val_miou=round(best, 4), threshold=bt,
           test_miou=round(agg["miou"], 4), test_crack_iou=round(agg["crack_iou"], 4),
           test_dice=round(agg["dice"], 4), test_acc=round(agg["acc"], 4), checkpoint=os.path.basename(CKPT))
acsv(OUT_CSV, row); print("RESULT:", row); print("PromptLessSAM reimpl done ->", OUT_CSV)
