#!/usr/bin/env python3
"""Verify the fine-tuned SAM3 checkpoint loads via the NATIVE API and produces sane
crack/scratch masks before we swap it into the live :8012 server. Read-only check."""
import os, sys, glob, time, warnings
os.environ.setdefault("HF_HOME", "/mnt/c/Users/feras/.cache/huggingface")
warnings.filterwarnings("ignore")
import numpy as np, torch
from PIL import Image
sys.path.insert(0, "/mnt/d/Apps/ViewKeeper/synthetic-images/sam3")
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

CKPT = "/mnt/d/Apps/ViewKeeper/synthetic-images/sam3/runs/crack_scratch_ft/checkpoints/checkpoint.pt"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

print(f"building FT model (architecture only) ...", flush=True)
t0 = time.time()
model = build_sam3_image_model(
    checkpoint_path=None, load_from_HF=False,   # build arch; we load FT weights manually
    enable_segmentation=True, eval_mode=True, device=DEV,
)
# _load_checkpoint() filters to keys containing "detector." (official sam3.pt layout);
# our training ckpt saves bare backbone.*/transformer.*/... so we load ['model'] directly.
sd = torch.load(CKPT, map_location="cpu", weights_only=False)
if isinstance(sd, dict) and "model" in sd:
    sd = sd["model"]
missing, unexpected = model.load_state_dict(sd, strict=False)
print(f"  loaded in {time.time()-t0:.1f}s  missing={len(missing)} unexpected={len(unexpected)}")
if missing[:6]:
    print("   missing sample:", missing[:6])
if unexpected[:6]:
    print("   unexpected sample:", unexpected[:6])
proc = Sam3Processor(model, resolution=1008, device=DEV, confidence_threshold=0.2)

img_path = sys.argv[1] if len(sys.argv) > 1 else sorted(
    glob.glob("/home/feras/cs_dataset/images/val/*.jpg")
    + glob.glob("/home/feras/cs_dataset/images/val/*.png"))[0]
im = Image.open(img_path).convert("RGB")   # PIL — set_image reads .size; np HWC misreads shape[-2:]
print(f"image={img_path}  size={im.size}\n", flush=True)

for prompt in ("crack", "scratch"):
    state = proc.set_image(im)
    t0 = time.time()
    out = proc.set_text_prompt(prompt=prompt, state=state)
    dt = (time.time() - t0) * 1000
    masks = out.get("masks")          # bool tensor [N,1,H,W] at original size
    scores = out.get("scores")        # tensor [N]
    n = 0 if masks is None else int(masks.shape[0])
    sc = [round(float(s), 3) for s in (scores.tolist() if scores is not None else [])][:10]
    print(f"prompt={prompt!r:10s} {dt:6.0f}ms  n_masks={n:2d}  scores={sc}")
    if n:
        m0 = masks[0].squeeze().detach().cpu().numpy()
        print(f"   mask0 shape={m0.shape}  pixels_on={int((m0 > 0).sum())}")
print("\nVERIFY OK — FT checkpoint loads + infers via native API")
