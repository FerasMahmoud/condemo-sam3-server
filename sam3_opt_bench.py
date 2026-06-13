#!/usr/bin/env python3
"""
Benchmark inference optimizations for the FT SAM3 server, one harness, freed GPU.
Measures latency + peak VRAM + detection sanity for: baseline(fp32-load+bf16 autocast),
bf16-weight-load, torch.compile, FP8 (torchao), and SAHI tiling (recall on a miss-image).
Robust: each technique isolated in try/except so one failure doesn't kill the run.
"""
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
IMG_DET = "/home/feras/cs_dataset/images/val/crack_0006.jpg"   # has cracks
IMG_MISS = "/home/feras/cs_dataset/images/val/crack_0001.jpg"  # baseline misses this
N = 12

def load_model(dtype=None):
    m = build_sam3_image_model(checkpoint_path=None, load_from_HF=False,
                               enable_segmentation=True, eval_mode=True, device=DEV)
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
    m.load_state_dict(sd, strict=False)
    if dtype is not None:
        m = m.to(dtype)
    return m

def vram_gb():
    return torch.cuda.max_memory_allocated() / 1024**3

def resident_gb():
    return torch.cuda.memory_allocated() / 1024**3

def detect(proc, img_path, prompt="crack", thr=0.35):
    im = Image.open(img_path).convert("RGB")
    with torch.autocast(DEV, dtype=torch.bfloat16):
        st = proc.set_image(im)
        out = proc.set_text_prompt(prompt=prompt, state=st)
    m = out.get("masks")
    return 0 if m is None else int(m.shape[0])

def bench_latency(proc, img_path, prompt="crack", thr=0.35, n=N):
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

results = {}

# ---------- A. baseline: fp32 weights + bf16 autocast (current server) ----------
try:
    torch.cuda.reset_peak_memory_stats()
    m = load_model(dtype=None)  # fp32 weights
    proc = Sam3Processor(m, resolution=1008, device=DEV, confidence_threshold=0.35)
    res = resident_gb()
    ms = bench_latency(proc, IMG_DET)
    cnt = detect(proc, IMG_DET)
    results["A_baseline_fp32load"] = dict(ms=round(ms,1), resident_gb=round(res,2), peak_gb=round(vram_gb(),2), crack_0006=cnt)
    del m, proc; gc.collect(); torch.cuda.empty_cache()
except Exception as e:
    results["A_baseline_fp32load"] = dict(error=f"{type(e).__name__}: {e}")

# ---------- B. bf16 weight-load ----------
try:
    torch.cuda.reset_peak_memory_stats()
    m = load_model(dtype=torch.bfloat16)
    proc = Sam3Processor(m, resolution=1008, device=DEV, confidence_threshold=0.35)
    res = resident_gb()
    ms = bench_latency(proc, IMG_DET)
    cnt = detect(proc, IMG_DET)
    results["B_bf16_weightload"] = dict(ms=round(ms,1), resident_gb=round(res,2), peak_gb=round(vram_gb(),2), crack_0006=cnt)
    # keep this model for C (compile)
except Exception as e:
    results["B_bf16_weightload"] = dict(error=f"{type(e).__name__}: {e}")
    m = None

# ---------- C. torch.compile on the bf16 model ----------
try:
    if m is not None:
        torch.cuda.reset_peak_memory_stats()
        # compile the heavy vision backbone forward
        m.backbone.vision_backbone = torch.compile(m.backbone.vision_backbone, mode="reduce-overhead")
        proc = Sam3Processor(m, resolution=1008, device=DEV, confidence_threshold=0.35)
        ms = bench_latency(proc, IMG_DET, n=N)   # warmup inside triggers compile
        cnt = detect(proc, IMG_DET)
        results["C_torch_compile"] = dict(ms=round(ms,1), peak_gb=round(vram_gb(),2), crack_0006=cnt)
    else:
        results["C_torch_compile"] = dict(error="skipped, no bf16 model")
    del m, proc; gc.collect(); torch.cuda.empty_cache()
except Exception as e:
    results["C_torch_compile"] = dict(error=f"{type(e).__name__}: {str(e)[:160]}")
    try: del m, proc
    except: pass
    gc.collect(); torch.cuda.empty_cache()

# ---------- D. FP8 weight-only (torchao) ----------
try:
    import torchao
    from torchao.quantization import quantize_
    try:
        from torchao.quantization import Float8WeightOnlyConfig
        cfg = Float8WeightOnlyConfig()
    except Exception:
        from torchao.quantization import float8_weight_only
        cfg = float8_weight_only()
    torch.cuda.reset_peak_memory_stats()
    m = load_model(dtype=torch.bfloat16)
    quantize_(m, cfg)
    proc = Sam3Processor(m, resolution=1008, device=DEV, confidence_threshold=0.35)
    res = resident_gb()
    ms = bench_latency(proc, IMG_DET)
    c6 = detect(proc, IMG_DET); s114 = detect(proc, "/home/feras/cs_dataset/images/val/scratch_0114.jpg", "scratch")
    results["D_fp8_torchao"] = dict(ms=round(ms,1), resident_gb=round(res,2), peak_gb=round(vram_gb(),2),
                                    crack_0006=c6, scratch_0114=s114)
    del m, proc; gc.collect(); torch.cuda.empty_cache()
except Exception as e:
    results["D_fp8_torchao"] = dict(error=f"{type(e).__name__}: {str(e)[:160]}")

# ---------- E. SAHI tiling (manual) — recall on the miss-image ----------
def sahi_detect(proc, img_path, prompt="crack", tile=672, overlap=0.25, thr=0.35):
    im = Image.open(img_path).convert("RGB"); W, H = im.size
    step = int(tile * (1 - overlap))
    boxes_all = []
    xs = list(range(0, max(1, W - tile + 1), step)) or [0]
    ys = list(range(0, max(1, H - tile + 1), step)) or [0]
    if xs[-1] + tile < W: xs.append(max(0, W - tile))
    if ys[-1] + tile < H: ys.append(max(0, H - tile))
    n_tiles = 0
    for y in ys:
        for x in xs:
            crop = im.crop((x, y, min(x+tile, W), min(y+tile, H)))
            n_tiles += 1
            with torch.autocast(DEV, dtype=torch.bfloat16):
                st = proc.set_image(crop); out = proc.set_text_prompt(prompt=prompt, state=st)
            bx = out.get("boxes"); sc = out.get("scores")
            if bx is not None and len(bx):
                bx = bx.detach().float().cpu().clone()
                bx[:, [0,2]] += x; bx[:, [1,3]] += y
                for b, s in zip(bx.tolist(), sc.detach().float().cpu().tolist()):
                    boxes_all.append((b, s))
    return len(boxes_all), n_tiles

try:
    torch.cuda.reset_peak_memory_stats()
    m = load_model(dtype=torch.bfloat16)
    proc = Sam3Processor(m, resolution=1008, device=DEV, confidence_threshold=0.35)
    # baseline full-image on the miss image
    base_miss = detect(proc, IMG_MISS)
    t0 = time.time(); sahi_cnt, n_tiles = sahi_detect(proc, IMG_MISS); sahi_ms = (time.time()-t0)*1000
    results["E_sahi_on_missimg"] = dict(crack_0001_fullimage=base_miss, crack_0001_sahi=sahi_cnt,
                                        n_tiles=n_tiles, sahi_ms=round(sahi_ms,1))
    del m, proc; gc.collect(); torch.cuda.empty_cache()
except Exception as e:
    results["E_sahi_on_missimg"] = dict(error=f"{type(e).__name__}: {str(e)[:160]}")

print("\n===== OPT BENCH RESULTS =====")
for k, v in results.items():
    print(f"{k}: {v}")
