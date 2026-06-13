#!/usr/bin/env python3
"""
SAM3 (facebook/sam3) inference speed benchmark — for ConDemo crack/scratch server speedup.
Compares the current server path (fp32) vs bf16 vs bf16+torch.compile vs lower resolution,
keeping the SAME text-prompt inference (prompt="crack"). Reports median latency + VRAM + mask
count (sanity) per config so we pick the fastest config that doesn't degrade output.

Run (AFTER training finishes, GPU free):
  HF_HOME=/mnt/c/Users/feras/.cache/huggingface /home/feras/venv-sam3/bin/python /home/feras/sam3_speed_bench.py
Optional: pass an image path as argv[1]; else auto-picks a val crack image.
"""
import os, sys, glob, time, statistics, warnings
os.environ.setdefault("HF_HOME", "/mnt/c/Users/feras/.cache/huggingface")
warnings.filterwarnings("ignore")
import torch
from PIL import Image
from transformers import Sam3Processor, Sam3Model

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "facebook/sam3"
PROMPT = "crack"
N_WARMUP, N_RUNS = 3, 12

def find_image():
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        return sys.argv[1]
    for pat in ("/home/feras/cs_dataset/images/val/crack*.jpg",
                "/home/feras/cs_dataset/images/val/*.jpg",
                "/home/feras/cs_dataset/images/train/*.jpg"):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    raise SystemExit("no test image found; pass one as argv[1]")

IMG_PATH = find_image()
IM = Image.open(IMG_PATH).convert("RGB")
print(f"device={DEV}  image={IMG_PATH}  size={IM.size}  prompt={PROMPT!r}")
print(f"torch={torch.__version__}  warmup={N_WARMUP} runs={N_RUNS}\n")

def vram_mb():
    if DEV != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated() / 1024**2

def bench(label, model, proc, dtype, size_override=None):
    """Time the full server infer path: processor -> model -> post_process."""
    torch.cuda.reset_peak_memory_stats() if DEV == "cuda" else None
    if size_override is not None:
        try:
            proc.image_processor.size = size_override
        except Exception as e:
            print(f"[{label}] size override failed ({e}); using default")
    def one():
        inp = proc(images=IM, text=PROMPT, return_tensors="pt").to(DEV)
        if dtype is not None:
            inp = {k: (v.to(dtype) if torch.is_floating_point(v) else v) for k, v in inp.items()}
        with torch.no_grad():
            o = model(**inp)
        res = proc.post_process_instance_segmentation(
            o, threshold=0.4, mask_threshold=0.5,
            target_sizes=inp["original_sizes"].tolist())[0]
        return len(res.get("masks", []))
    try:
        for _ in range(N_WARMUP):
            one()
        if DEV == "cuda":
            torch.cuda.synchronize()
        ts, ncount = [], 0
        for _ in range(N_RUNS):
            t0 = time.time()
            ncount = one()
            if DEV == "cuda":
                torch.cuda.synchronize()
            ts.append((time.time() - t0) * 1000)
        med = statistics.median(ts)
        print(f"{label:28s} median={med:7.1f}ms  p10={min(ts):6.1f}  masks={ncount:2d}  peakVRAM={vram_mb():6.0f}MB")
        return med
    except Exception as e:
        print(f"{label:28s} FAILED: {type(e).__name__}: {e}")
        return None

results = {}

# A) baseline: fp32, default resolution (== current server)
m = Sam3Model.from_pretrained(MODEL_ID).to(DEV).eval()
p = Sam3Processor.from_pretrained(MODEL_ID)
results["fp32 (current server)"] = bench("fp32 default-res", m, p, None)
del m; torch.cuda.empty_cache() if DEV == "cuda" else None

# B) bf16, default resolution
m = Sam3Model.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to(DEV).eval()
p = Sam3Processor.from_pretrained(MODEL_ID)
results["bf16"] = bench("bf16 default-res", m, p, torch.bfloat16)

# C) bf16 + torch.compile
try:
    mc = torch.compile(m, mode="reduce-overhead")
    results["bf16+compile"] = bench("bf16+compile default-res", mc, p, torch.bfloat16)
except Exception as e:
    print(f"bf16+compile           SKIPPED: {e}")

# D/E) bf16 lower resolution (quality tradeoff — verify mask count stays sane)
for px in (896, 672):
    p2 = Sam3Processor.from_pretrained(MODEL_ID)
    # try common HF size schemas; bench() catches failures
    for schema in ({"longest_edge": px}, {"height": px, "width": px}):
        r = bench(f"bf16 res~{px} {list(schema)[0]}", m, p2, torch.bfloat16, size_override=schema)
        if r is not None:
            results[f"bf16 res{px}"] = r
            break

print("\n=== SUMMARY (lower ms = faster) ===")
base = results.get("fp32 (current server)")
for k, v in results.items():
    if v is None:
        continue
    spd = f"{base/v:.2f}x" if base else "-"
    print(f"  {k:26s} {v:7.1f}ms   {spd} vs fp32")
print("\nApply the fastest config with acceptable mask count to sam3_server.py.")
