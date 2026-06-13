#!/usr/bin/env python3
"""Fair comparison: OUR fine-tuned SAM3 vs STOCK facebook/sam3, native-vs-native.
Same Sam3Processor, same thresholds, same images — only the weights differ. Measures crack &
scratch recall (% images with >=1 detection) + confidence. Loads models sequentially to fit VRAM."""
import os, sys, glob, warnings, gc
os.environ.setdefault("HF_HOME", "/mnt/c/Users/feras/.cache/huggingface")
warnings.filterwarnings("ignore")
import torch
from PIL import Image
sys.path.insert(0, "/mnt/d/Apps/ViewKeeper/synthetic-images/sam3")
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

FT_CKPT = "/mnt/d/Apps/ViewKeeper/synthetic-images/sam3/runs/crack_scratch_ft/checkpoints/checkpoint.pt"
DEV = "cuda"
LBL = "/home/feras/cs_dataset/labels/val"
IMGDIR = "/home/feras/cs_dataset/images/val"

def pos_images(cls_idx, n):
    out = []
    for f in sorted(glob.glob(f"{LBL}/*.txt")):
        b = os.path.basename(f)[:-4]
        if b.startswith("neg_"):
            continue
        try:
            if any(l.strip().startswith(f"{cls_idx} ") for l in open(f)):
                for e in ("jpg", "png", "jpeg"):
                    p = f"{IMGDIR}/{b}.{e}"
                    if os.path.exists(p):
                        out.append(p); break
        except: pass
        if len(out) >= n:
            break
    return out

CRACKS = pos_images(0, 25)
SCRATCHES = pos_images(1, 25)
print(f"test set: {len(CRACKS)} crack imgs, {len(SCRATCHES)} scratch imgs\n", flush=True)

def detect(proc, path, prompt, thr):
    im = Image.open(path).convert("RGB")
    proc.confidence_threshold = thr
    with torch.autocast(DEV, dtype=torch.bfloat16):
        st = proc.set_image(im); out = proc.set_text_prompt(prompt=prompt, state=st)
    sc = out.get("scores")
    if sc is None or len(sc) == 0:
        return 0, 0.0
    return int(len(sc)), float(sc.detach().float().max())

def eval_model(proc, label):
    res = {}
    for cls, imgs, prompt in [("crack", CRACKS, "crack"), ("scratch", SCRATCHES, "scratch")]:
        for thr in (0.35, 0.2):
            hits = 0; tops = []
            for p in imgs:
                c, top = detect(proc, p, prompt, thr)
                if c >= 1: hits += 1
                tops.append(top)
            rec = 100.0 * hits / max(1, len(imgs))
            mean_top = sum(tops) / max(1, len(tops))
            res[f"{cls}@{thr}"] = (round(rec, 1), round(mean_top, 3))
    print(f"[{label}]")
    for k, (rec, mt) in res.items():
        print(f"   {k:14s} recall={rec:5.1f}%   mean_top_conf={mt:.3f}")
    return res

# ---- OUR FT (native, manual load) ----
print("loading OUR fine-tuned SAM3 ...", flush=True)
m = build_sam3_image_model(checkpoint_path=None, load_from_HF=False, enable_segmentation=True, eval_mode=True, device=DEV)
sd = torch.load(FT_CKPT, map_location="cpu", weights_only=False)
sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
miss, _ = m.load_state_dict(sd, strict=False)
print(f"  FT loaded (missing={len(miss)})", flush=True)
proc = Sam3Processor(m, resolution=1008, device=DEV, confidence_threshold=0.35)
ft_res = eval_model(proc, "OUR FT SAM3")
del m, proc; gc.collect(); torch.cuda.empty_cache()

# ---- STOCK facebook/sam3 (native, official weights) ----
print("\nloading STOCK facebook/sam3 (native) ...", flush=True)
try:
    m = build_sam3_image_model(load_from_HF=True, enable_segmentation=True, eval_mode=True, device=DEV)
    proc = Sam3Processor(m, resolution=1008, device=DEV, confidence_threshold=0.35)
    stock_res = eval_model(proc, "STOCK facebook/sam3")
    del m, proc; gc.collect(); torch.cuda.empty_cache()
except Exception as e:
    print(f"STOCK load FAILED: {type(e).__name__}: {str(e)[:200]}")
    stock_res = None

print("\n===== SUMMARY: OUR FT vs STOCK =====")
if stock_res:
    for k in ft_res:
        fr, fm = ft_res[k]; sr, sm = stock_res[k]
        print(f"{k:14s}  FT recall {fr:5.1f}% (conf {fm:.2f})  |  STOCK recall {sr:5.1f}% (conf {sm:.2f})  |  Δrecall {fr-sr:+.1f}pp")
else:
    print("FT only:", ft_res)
