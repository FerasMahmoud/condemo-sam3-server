#!/usr/bin/env python3
"""Prompt sweep on STOCK facebook/sam3: try many crack/scratch phrasings, measure recall +
confidence per prompt, find the best single prompts, then test a top-3 ENSEMBLE (union of
detections). Goal: maximize stock-SAM3 accuracy on our domain WITHOUT fine-tuning."""
import os, sys, glob, warnings
os.environ.setdefault("HF_HOME", "/mnt/c/Users/feras/.cache/huggingface")
warnings.filterwarnings("ignore")
import torch
from PIL import Image
sys.path.insert(0, "/mnt/d/Apps/ViewKeeper/synthetic-images/sam3")
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

DEV = "cuda"
LBL = "/home/feras/cs_dataset/labels/val"; IMGDIR = "/home/feras/cs_dataset/images/val"

def pos(cls, n):
    out = []
    for f in sorted(glob.glob(f"{LBL}/*.txt")):
        b = os.path.basename(f)[:-4]
        if b.startswith("neg_"): continue
        try:
            if any(l.strip().startswith(f"{cls} ") for l in open(f)):
                for e in ("jpg","png","jpeg"):
                    p=f"{IMGDIR}/{b}.{e}"
                    if os.path.exists(p): out.append(p); break
        except: pass
        if len(out) >= n: break
    return out

CRACKS = pos(0, 20); SCRATCHES = pos(1, 20)
print(f"test: {len(CRACKS)} crack, {len(SCRATCHES)} scratch imgs\n", flush=True)

CRACK_PROMPTS = ["crack","cracks","a crack","crack on surface","crack in concrete","wall crack",
    "thin crack","hairline crack","fine crack","surface crack","fracture","fissure",
    "crack line","structural crack","cracked surface","damage crack"]
SCRATCH_PROMPTS = ["scratch","scratches","a scratch","scratch mark","surface scratch","scratch on floor",
    "thin scratch","fine scratch","linear scratch","scrape","scuff mark","abrasion",
    "scratched surface","scratch line","drag mark"]

print("loading STOCK facebook/sam3 ...", flush=True)
m = build_sam3_image_model(load_from_HF=True, enable_segmentation=True, eval_mode=True, device=DEV)
proc = Sam3Processor(m, resolution=1008, device=DEV, confidence_threshold=0.2)

def boxes_for(path, prompt, thr=0.2):
    """return list of (box xyxy, score) for one image+prompt"""
    im = Image.open(path).convert("RGB")
    proc.confidence_threshold = thr
    with torch.autocast(DEV, dtype=torch.bfloat16):
        st = proc.set_image(im); out = proc.set_text_prompt(prompt=prompt, state=st)
    bx = out.get("boxes"); sc = out.get("scores")
    if bx is None or len(bx) == 0: return []
    return list(zip(bx.detach().float().cpu().tolist(), sc.detach().float().cpu().tolist()))

def sweep(prompts, imgs, label):
    print(f"=== {label} prompt sweep (recall@0.2, {len(imgs)} imgs) ===")
    rows = []
    for pr in prompts:
        hits = 0; tops = []
        for p in imgs:
            b = boxes_for(p, pr)
            if b: hits += 1; tops.append(max(s for _, s in b))
            else: tops.append(0.0)
        rec = 100.0*hits/len(imgs); mt = sum(tops)/len(tops)
        rows.append((pr, rec, mt))
    rows.sort(key=lambda r: (-r[1], -r[2]))
    for pr, rec, mt in rows:
        print(f"   {pr:22s} recall={rec:5.1f}%  mean_top={mt:.3f}")
    return rows

cr = sweep(CRACK_PROMPTS, CRACKS, "CRACK")
print()
scr = sweep(SCRATCH_PROMPTS, SCRATCHES, "SCRATCH")

def ensemble(top_prompts, imgs, label):
    """union recall: detected if ANY of the top prompts fires"""
    hits = 0
    for p in imgs:
        if any(boxes_for(p, pr) for pr in top_prompts): hits += 1
    print(f"{label} ENSEMBLE {top_prompts} -> union recall@0.2 = {100.0*hits/len(imgs):.1f}%")

print()
ensemble([r[0] for r in cr[:3]], CRACKS, "CRACK")
ensemble([r[0] for r in scr[:3]], SCRATCHES, "SCRATCH")
