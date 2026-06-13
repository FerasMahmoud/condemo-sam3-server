#!/usr/bin/env python3
"""Test the FAST EfficientSAM3 (TinyViT-11M + MobileCLIP-S1) for text-prompted crack/scratch.
Standalone: uses ONLY the efficientsam3 repo's sam3 package (separate from the accurate repo).
Measures recall + latency + VRAM vs the accurate SAM3 numbers."""
import os, sys, glob, time, statistics, warnings
os.environ.setdefault("HF_HOME", "/mnt/c/Users/feras/.cache/huggingface")
warnings.filterwarnings("ignore")
import torch
from PIL import Image

REPO = "/mnt/d/Apps/ViewKeeper/synthetic-images/efficientsam3"
# the package lives at efficientsam3/sam3/sam3 → put efficientsam3/sam3 on the path
sys.path.insert(0, f"{REPO}/sam3")
CKPT = f"{REPO}/checkpoints/efficient_sam3_tinyvit_11m_mobileclip_s1.pth"
BPE = f"{REPO}/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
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

print("building EfficientSAM3 (fast) ...", flush=True)
from sam3.model_builder import build_efficientsam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
bpe = BPE if os.path.exists(BPE) else None
model = build_efficientsam3_image_model(
    checkpoint_path=CKPT, backbone_type="tinyvit", model_name="11m",
    text_encoder_type="MobileCLIP-S1", bpe_path=bpe,
)
model.to(DEV).eval()
proc = Sam3Processor(model, device=DEV) if "confidence_threshold" not in build_efficientsam3_image_model.__doc__ else Sam3Processor(model, device=DEV, confidence_threshold=0.2)
try: proc.confidence_threshold = 0.2
except: pass
print("loaded.", flush=True)

def detect(path, prompt, thr=0.2):
    im = Image.open(path).convert("RGB")
    try: proc.confidence_threshold = thr
    except: pass
    t0 = time.time()
    with torch.autocast(DEV, dtype=torch.bfloat16):
        st = proc.set_image(im); out = proc.set_text_prompt(prompt=prompt, state=st)
    dt = (time.time()-t0)*1000
    sc = out.get("scores")
    n = 0 if sc is None or len(sc)==0 else int(len(sc))
    top = 0.0 if n==0 else float(sc.detach().float().max())
    return n, top, dt

for cls, imgs, prompt in [("crack", CRACKS, "crack"), ("scratch", SCRATCHES, "scratch")]:
    hits=0; tops=[]; times=[]
    for p in imgs:
        n, top, dt = detect(p, prompt); times.append(dt)
        if n>=1: hits+=1
        tops.append(top)
    print(f"[FAST] {cls:8s} recall@0.2={100.0*hits/len(imgs):5.1f}%  mean_top={sum(tops)/len(tops):.3f}  median_ms={statistics.median(times):.0f}")
print(f"peak VRAM: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")
