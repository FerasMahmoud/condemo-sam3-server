#!/usr/bin/env python3
"""Bench v2: test the WORKING config (fp32 weights + bf16 autocast — the only one that ran).
Measure torch.compile (speed) and SAHI tiling (recall on the miss-image crack_0001)."""
import os, sys, time, statistics, warnings, gc
os.environ.setdefault("HF_HOME", "/mnt/c/Users/feras/.cache/huggingface")
warnings.filterwarnings("ignore")
import numpy as np, torch
from PIL import Image
sys.path.insert(0, "/mnt/d/Apps/ViewKeeper/synthetic-images/sam3")
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

CKPT = "/mnt/d/Apps/ViewKeeper/synthetic-images/sam3/runs/crack_scratch_ft/checkpoints/checkpoint.pt"
DEV = "cuda"
IMG_DET = "/home/feras/cs_dataset/images/val/crack_0006.jpg"
IMG_MISS = "/home/feras/cs_dataset/images/val/crack_0001.jpg"
N = 12

def load_model():
    m = build_sam3_image_model(checkpoint_path=None, load_from_HF=False,
                               enable_segmentation=True, eval_mode=True, device=DEV)
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
    m.load_state_dict(sd, strict=False)
    return m

def detect(proc, img_path, prompt="crack", thr=0.35):
    im = Image.open(img_path).convert("RGB")
    proc.confidence_threshold = thr
    with torch.autocast(DEV, dtype=torch.bfloat16):
        st = proc.set_image(im); out = proc.set_text_prompt(prompt=prompt, state=st)
    m = out.get("masks")
    return 0 if m is None else int(m.shape[0])

def bench_latency(proc, img_path, prompt="crack", n=N):
    im = Image.open(img_path).convert("RGB")
    def one():
        with torch.autocast(DEV, dtype=torch.bfloat16):
            st = proc.set_image(im); proc.set_text_prompt(prompt=prompt, state=st)
    for _ in range(3): one()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.time(); one(); torch.cuda.synchronize(); ts.append((time.time()-t0)*1000)
    return statistics.median(ts)

def sahi_count(proc, img_path, prompt="crack", tile=672, overlap=0.25, thr=0.35):
    im = Image.open(img_path).convert("RGB"); W, H = im.size
    proc.confidence_threshold = thr
    step = max(1, int(tile*(1-overlap)))
    xs = list(range(0, max(1, W-tile+1), step)) or [0]
    ys = list(range(0, max(1, H-tile+1), step)) or [0]
    if xs[-1]+tile < W: xs.append(max(0, W-tile))
    if ys[-1]+tile < H: ys.append(max(0, H-tile))
    boxes=[]; scores=[]; n_tiles=0
    for y in ys:
        for x in xs:
            crop = im.crop((x, y, min(x+tile,W), min(y+tile,H))); n_tiles+=1
            with torch.autocast(DEV, dtype=torch.bfloat16):
                st = proc.set_image(crop); out = proc.set_text_prompt(prompt=prompt, state=st)
            bx = out.get("boxes"); sc = out.get("scores")
            if bx is not None and len(bx):
                bx = bx.detach().float().cpu().clone(); bx[:,[0,2]]+=x; bx[:,[1,3]]+=y
                boxes += bx.tolist(); scores += sc.detach().float().cpu().tolist()
    # NMS merge across tiles
    if boxes:
        import torchvision
        keep = torchvision.ops.nms(torch.tensor(boxes), torch.tensor(scores), 0.5)
        return len(keep), n_tiles, round(max(scores),3)
    return 0, n_tiles, 0.0

results = {}
m = load_model()
proc = Sam3Processor(m, resolution=1008, device=DEV, confidence_threshold=0.35)

# baseline (working)
torch.cuda.reset_peak_memory_stats()
results["A_baseline"] = dict(ms=round(bench_latency(proc, IMG_DET),1),
                             resident_gb=round(torch.cuda.memory_allocated()/1024**3,2),
                             peak_gb=round(torch.cuda.max_memory_allocated()/1024**3,2),
                             crack_0006=detect(proc,IMG_DET),
                             crack_0001_miss=detect(proc,IMG_MISS))

# SAHI on the miss image (uses same working model/proc)
try:
    t0=time.time(); c,nt,top = sahi_count(proc, IMG_MISS); dt=(time.time()-t0)*1000
    c6,nt6,_ = sahi_count(proc, IMG_DET)
    results["E_SAHI"] = dict(crack_0001_sahi=c, crack_0001_sahi_topscore=top, n_tiles=nt,
                             sahi_ms=round(dt,1), crack_0006_sahi=c6)
except Exception as e:
    results["E_SAHI"] = dict(error=f"{type(e).__name__}: {str(e)[:160]}")

# torch.compile the vision backbone (fp32 weights + autocast = the working path)
try:
    torch.cuda.reset_peak_memory_stats()
    m.backbone.vision_backbone = torch.compile(m.backbone.vision_backbone, mode="reduce-overhead")
    proc2 = Sam3Processor(m, resolution=1008, device=DEV, confidence_threshold=0.35)
    ms = bench_latency(proc2, IMG_DET, n=N)  # warmup triggers compile
    results["C_compile"] = dict(ms=round(ms,1), peak_gb=round(torch.cuda.max_memory_allocated()/1024**3,2),
                                crack_0006=detect(proc2,IMG_DET))
except Exception as e:
    results["C_compile"] = dict(error=f"{type(e).__name__}: {str(e)[:200]}")

print("\n===== OPT BENCH v2 (working fp32+autocast config) =====")
for k,v in results.items(): print(f"{k}: {v}")
