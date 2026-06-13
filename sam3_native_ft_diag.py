#!/usr/bin/env python3
"""Diagnostic: load FT SAM3 natively, dump RAW score distribution (threshold below 0 so every
query is kept) across several val images. Tells calibration (low scores) from broken (zero signal)."""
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

model = build_sam3_image_model(checkpoint_path=None, load_from_HF=False,
                               enable_segmentation=True, eval_mode=True, device=DEV)
sd = torch.load(CKPT, map_location="cpu", weights_only=False)
sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
missing, unexpected = model.load_state_dict(sd, strict=False)
print(f"load: missing={len(missing)} unexpected={len(unexpected)}", flush=True)

proc = Sam3Processor(model, resolution=1008, device=DEV, confidence_threshold=-1.0)  # keep ALL queries

imgs = sorted(glob.glob("/home/feras/cs_dataset/images/val/*.jpg")
              + glob.glob("/home/feras/cs_dataset/images/val/*.png"))[:4]
print(f"testing {len(imgs)} images\n", flush=True)

for p in imgs:
    im = Image.open(p).convert("RGB")
    for prompt in ("crack", "scratch"):
        st = proc.set_image(im)
        out = proc.set_text_prompt(prompt=prompt, state=st)
        sc = out.get("scores")
        if sc is None or len(sc) == 0:
            print(f"{os.path.basename(p):16s} {prompt:8s} -> scores EMPTY (none kept even at thr=-1)")
            continue
        sc = sc.detach().float().cpu()
        print(f"{os.path.basename(p):16s} {prompt:8s} -> n={len(sc):3d}  max={sc.max():.3f} "
              f"mean={sc.mean():.3f}  >.5:{int((sc>.5).sum())} >.3:{int((sc>.3).sum())} >.1:{int((sc>.1).sum())}")
