# ===================================================================
# Crack-SAM (reimplementation) — same-protocol baseline for R2.5
# -------------------------------------------------------------------
# Crack-SAM [Rakshitha et al., 2024, J. Infrastruct. Preserv. Resil.]:
# a two-stage pipeline where a Detectron2 detector (best config:
# faster_rcnn_R_101_FPN) produces bounding boxes that are used as BOX
# PROMPTS for SAM, which segments the crack; SAM is fine-tuned with a
# Dice-Focal loss. Reported Crack500 mIoU = 0.75.
#
# This script ports that STRATEGY onto the shared SAM2 backbone under
# SDDPNet's IDENTICAL protocol (Option A), so the controlled-table rows
# differ only in adaptation strategy:
#   Stage 1: train a Faster R-CNN crack-box detector on Crack500 train
#            (boxes = bounding boxes of GT connected components).
#            NOTE: torchvision Faster R-CNN R50-FPN-v2 is used in place
#            of Detectron2's Faster R-CNN (same architecture family;
#            far more robust to install on Kaggle). Swap to Detectron2
#            only if a reviewer insists on the exact framework.
#   Stage 2: fine-tune SAM2 (last 3 vision blocks + mask decoder, our
#            protocol) with BOX prompts (GT-component boxes), BCE+Dice.
#   Stage 3: inference = detector boxes -> SAM2 box-prompted masks ->
#            union -> validation-selected threshold -> test metrics.
# Output: /kaggle/working/cracksam_reimpl.csv
#
# >>> API-DEPENDENT SPOTS are marked "API:" — adjust only those lines if
#     your transformers / torchvision versions differ.
# ===================================================================
import os, re, csv, random
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from transformers import Sam2Model, Sam2Processor

torch.backends.cudnn.benchmark = True

MODEL_NAME     = "facebook/sam2.1-hiera-base-plus"
# detector
DET_EPOCHS     = 20
DET_LR         = 5e-3
DET_SCORE_THR  = 0.30          # keep predicted boxes above this score at inference
# SAM2 box-prompt fine-tuning (our protocol)
SAM_EPOCHS     = 40
PATIENCE       = 25
LR_DECODER     = 1e-4
LR_VISION      = 1e-5
UNFREEZE_LAST_VISION_BLOCKS = 3
VAL_FROM_EPOCH = 5
ALPHA          = 0.5
THR_GRID       = np.round(np.arange(0.20, 0.61, 0.05), 2)
SEED           = 42
SMOOTH         = 1e-6
MIN_COMP_AREA  = 20            # ignore tiny GT components when making boxes

TRAIN_IMG_DIR = "/kaggle/input/datasets/vangiap/crack500-dataset/train/images"
TRAIN_MASK_DIR= "/kaggle/input/datasets/vangiap/crack500-dataset/train/masks"
VAL_IMG_DIR   = "/kaggle/input/datasets/vangiap/crack500-dataset/val/images"
VAL_MASK_DIR  = "/kaggle/input/datasets/vangiap/crack500-dataset/val/masks"
TEST_IMG_DIR  = "/kaggle/input/datasets/vangiap/crack500-dataset/test/images"
TEST_MASK_DIR = "/kaggle/input/datasets/vangiap/crack500-dataset/test/masks"

OUT_CSV  = "/kaggle/working/cracksam_reimpl.csv"
DET_CKPT = "/kaggle/working/cracksam_detector.pth"
SAM_CKPT = "/kaggle/working/cracksam_sam2box.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
print("===== Crack-SAM reimplementation | Faster R-CNN boxes -> SAM2 box-prompted segmentation =====")


def _fp(cls, n):
    try:    return cls.from_pretrained(n, local_files_only=True)
    except: return cls.from_pretrained(n, local_files_only=False)

def lpair(a, b):
    ia = {os.path.splitext(f)[0]: f for f in os.listdir(a)}
    ib = {os.path.splitext(f)[0]: f for f in os.listdir(b)}
    return [(os.path.join(a, ia[k]), os.path.join(b, ib[k])) for k in sorted(set(ia) & set(ib))]

def load_it(ip, mp):
    return np.array(Image.open(ip).convert("RGB")), (np.array(Image.open(mp).convert("L")) > 0).astype(np.uint8)

def mask_to_boxes(gt):
    """Bounding boxes [x0,y0,x1,y1] of connected components of a binary mask."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < MIN_COMP_AREA: continue
        boxes.append([float(x), float(y), float(x + w), float(y + h)])
    return boxes

processor = _fp(Sam2Processor, MODEL_NAME)


# ===================================================================
# STAGE 1 — Faster R-CNN crack-box detector
# ===================================================================
class DetDS(Dataset):
    def __init__(self, pairs): self.pairs = pairs
    def __len__(self): return len(self.pairs)
    def __getitem__(self, i):
        ip, mp = self.pairs[i]; img, gt = load_it(ip, mp)
        boxes = mask_to_boxes(gt)
        if len(boxes) == 0:                      # keep a dummy tiny box to avoid empty targets
            boxes = [[0.0, 0.0, 1.0, 1.0]]
        boxes = torch.tensor(boxes, dtype=torch.float32)
        target = {"boxes": boxes,
                  "labels": torch.ones((boxes.shape[0],), dtype=torch.int64)}
        im = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return im, target

def det_collate(b): return tuple(zip(*b))

def build_detector():
    # API: torchvision detection model. fasterrcnn_resnet50_fpn_v2 is a strong, easy default.
    m = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")
    in_feat = m.roi_heads.box_predictor.cls_score.in_features
    m.roi_heads.box_predictor = FastRCNNPredictor(in_feat, num_classes=2)   # bg + crack
    return m.to(DEVICE)

def train_detector():
    m = build_detector()
    ld = DataLoader(DetDS(lpair(TRAIN_IMG_DIR, TRAIN_MASK_DIR)), batch_size=2, shuffle=True,
                    num_workers=4, collate_fn=det_collate, pin_memory=True)
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=DET_LR, momentum=0.9, weight_decay=5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=DET_EPOCHS)
    for ep in range(1, DET_EPOCHS + 1):
        m.train(); run = 0
        for ims, tgts in tqdm(ld, desc=f"[det] {ep}/{DET_EPOCHS}", leave=False, mininterval=15):
            ims = [i.to(DEVICE) for i in ims]
            tgts = [{k: v.to(DEVICE) for k, v in t.items()} for t in tgts]
            loss = sum(m(ims, tgts).values())
            opt.zero_grad(); loss.backward(); opt.step(); run += loss.item()
        sch.step(); print(f"[det] ep {ep}: loss={run/len(ld):.4f}")
    torch.save(m.state_dict(), DET_CKPT); print("detector ->", DET_CKPT)
    return m

@torch.no_grad()
def detect_boxes(m, img):
    m.eval()
    im = torch.from_numpy(img).permute(2, 0, 1).float().to(DEVICE) / 255.0
    out = m([im])[0]
    keep = out["scores"] >= DET_SCORE_THR
    return out["boxes"][keep].cpu().numpy().tolist()


# ===================================================================
# STAGE 2 — SAM2 box-prompted segmenter (our protocol)
# ===================================================================
def build_sam():
    m = _fp(Sam2Model, MODEL_NAME).to(DEVICE)
    bids = {int(x.group(1)) for n, _ in m.named_parameters()
            if "vision_encoder" in n and (x := re.search(r"blocks\.(\d+)\.", n))}
    lb = {max(bids) - i for i in range(UNFREEZE_LAST_VISION_BLOCKS)} if bids else set()
    for p in m.parameters(): p.requires_grad = False
    dec, vis = [], []
    for n, p in m.named_parameters():
        if n.startswith("mask_decoder"): p.requires_grad = True; dec.append(p)
        elif "vision_encoder" in n and (x := re.search(r"blocks\.(\d+)\.", n)) and int(x.group(1)) in lb:
            p.requires_grad = True; vis.append(p)
    opt = torch.optim.Adam([{"params": dec, "lr": LR_DECODER}] + ([{"params": vis, "lr": LR_VISION}] if vis else []))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=SAM_EPOCHS)
    trn = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"[sam] trainable = {trn:,} | unfrozen blocks {sorted(lb)}")
    return m, opt, sch

def sam_prob_from_boxes(m, img, boxes):
    """API: box-prompted SAM2 forward. Returns combined prob map [H,W] (CPU)."""
    H, W = img.shape[:2]
    if len(boxes) == 0:
        return torch.zeros(H, W)
    enc = processor(images=Image.fromarray(img), input_boxes=[boxes], return_tensors="pt")
    pv = enc["pixel_values"].to(DEVICE)
    ib = enc["input_boxes"].to(DEVICE)
    osz = torch.tensor([[H, W]], dtype=torch.long, device=DEVICE)
    out = m(pixel_values=pv, input_boxes=ib, multimask_output=False, original_sizes=osz)
    pm = out.pred_masks                      # [1, num_boxes, 1, h, w] (or [1, num_boxes, h, w])
    if pm.dim() == 5: pm = pm.squeeze(2)
    if pm.dim() == 3: pm = pm.unsqueeze(0)
    pm = torch.sigmoid(F.interpolate(pm, size=(H, W), mode="bilinear", align_corners=False))
    return pm.max(dim=1).values.squeeze(0).detach().cpu()   # union of per-box masks

bce = nn.BCEWithLogitsLoss()

def train_sam(detector_unused=None):
    m, opt, sch = build_sam()
    tr = lpair(TRAIN_IMG_DIR, TRAIN_MASK_DIR); va = lpair(VAL_IMG_DIR, VAL_MASK_DIR)
    best, since = -1, 0
    for ep in range(1, SAM_EPOCHS + 1):
        m.train(); run = 0; random.shuffle(tr)
        for ip, mp in tqdm(tr, desc=f"[sam] {ep}/{SAM_EPOCHS}", leave=False, mininterval=15):
            img, gt = load_it(ip, mp)
            boxes = mask_to_boxes(gt)                    # GT-component boxes as prompts during training
            if len(boxes) == 0: continue
            H, W = img.shape[:2]
            enc = processor(images=Image.fromarray(img), input_boxes=[boxes], return_tensors="pt")
            out = m(pixel_values=enc["pixel_values"].to(DEVICE), input_boxes=enc["input_boxes"].to(DEVICE),
                    multimask_output=False, original_sizes=torch.tensor([[H, W]], dtype=torch.long, device=DEVICE))
            pm = out.pred_masks
            if pm.dim() == 5: pm = pm.squeeze(2)
            if pm.dim() == 3: pm = pm.unsqueeze(0)
            logit = F.interpolate(pm, size=(H, W), mode="bilinear", align_corners=False).max(dim=1).values  # [1,H,W]
            g = torch.from_numpy(gt.astype(np.float32)).unsqueeze(0).to(DEVICE)
            p = torch.sigmoid(logit); inter = (p * g).sum()
            dice = 1 - (2 * inter + SMOOTH) / (p.sum() + g.sum() + SMOOTH)
            loss = ALPHA * bce(logit, g) + (1 - ALPHA) * dice
            opt.zero_grad(); loss.backward(); opt.step(); run += loss.item()
        sch.step()
        # validate with GT boxes (upper bound for the SAM stage; selection only)
        if ep >= VAL_FROM_EPOCH:
            m.eval(); ms = []
            for ip, mp in va:
                img, gt = load_it(ip, mp)
                pr = (sam_prob_from_boxes(m, img, mask_to_boxes(gt)) > 0.5).float()
                g = torch.from_numpy(gt.astype(np.float32)); cl = []
                for c in (0, 1):
                    pc, gc = (pr == c).float(), (g == c).float()
                    i = (pc * gc).sum(); u = pc.sum() + gc.sum() - i
                    cl.append(((i + SMOOTH) / (u + SMOOTH)).item() if u > 0 else (1.0 if i == 0 else 0.0))
                ms.append(float(np.mean(cl)))
            vm = float(np.mean(ms))
        else:
            vm = 0.0
        if vm > best: best, since = vm, 0; torch.save(m.state_dict(), SAM_CKPT); mark = " <- best"
        else: since += (ep >= VAL_FROM_EPOCH); mark = ""
        print(f"[sam] ep {ep}: loss={run/max(1,len(tr)):.4f} val={vm:.4f}{mark}")
        if since >= PATIENCE: print("early stop"); break
    print(f"[sam] best={best:.4f} -> {SAM_CKPT}")
    return m, best


# ===================================================================
# STAGE 3 — full pipeline inference (detector boxes -> SAM2)
# ===================================================================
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

# --- run ---
detector = train_detector()
sam, best = train_sam()
sam.load_state_dict(torch.load(SAM_CKPT, map_location=DEVICE), strict=False); sam.eval()

# threshold on val using the FULL pipeline (detector boxes -> SAM2)
vprobs = []
for ip, mp in tqdm(lpair(VAL_IMG_DIR, VAL_MASK_DIR), desc="val-pipe", mininterval=5):
    img, gt = load_it(ip, mp)
    vprobs.append((sam_prob_from_boxes(sam, img, detect_boxes(detector, img)), torch.from_numpy(gt)))
bt, b = 0.5, -1
for t in THR_GRID:
    v = float(np.mean([met(p, g, float(t))["crack_iou"] for p, g in vprobs]))
    if v > b: b, bt = v, float(t)

res = []
for ip, mp in tqdm(lpair(TEST_IMG_DIR, TEST_MASK_DIR), desc="test-pipe", mininterval=5):
    img, gt = load_it(ip, mp)
    prob = sam_prob_from_boxes(sam, img, detect_boxes(detector, img))
    res.append(met(prob, torch.from_numpy(gt), bt))
agg = {k: float(np.mean([r[k] for r in res])) for k in ["acc", "dice", "crack_iou", "miou"]}
row = dict(method="CrackSAM_reimpl", sam_best_val_miou=round(best, 4), threshold=bt,
           test_miou=round(agg["miou"], 4), test_crack_iou=round(agg["crack_iou"], 4),
           test_dice=round(agg["dice"], 4), test_acc=round(agg["acc"], 4))
acsv(OUT_CSV, row); print("RESULT:", row); print("Crack-SAM reimpl done ->", OUT_CSV)
