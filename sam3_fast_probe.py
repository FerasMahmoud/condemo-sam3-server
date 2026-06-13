#!/usr/bin/env python3
"""Quick probe: is fast EfficientSAM3 detecting cracks at LOW confidence (threshold issue) or
truly blind? Keep ALL queries (threshold below 0) and print max raw score. Also test a generic
prompt ('floor','tile') to check whether text-prompting works AT ALL on the distilled model."""
import os, sys, glob, warnings
os.environ.setdefault("HF_HOME", "/mnt/c/Users/feras/.cache/huggingface")
warnings.filterwarnings("ignore")
import torch
from PIL import Image
REPO = "/mnt/d/Apps/ViewKeeper/synthetic-images/efficientsam3"
sys.path.insert(0, f"{REPO}/sam3")
CKPT = f"{REPO}/checkpoints/efficient_sam3_tinyvit_11m_mobileclip_s1.pth"
BPE = f"{REPO}/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
DEV = "cuda"
from sam3.model_builder import build_efficientsam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
model = build_efficientsam3_image_model(checkpoint_path=CKPT, backbone_type="tinyvit", model_name="11m",
    text_encoder_type="MobileCLIP-S1", bpe_path=BPE if os.path.exists(BPE) else None)
model.to(DEV).eval()
proc = Sam3Processor(model, device=DEV)
proc.confidence_threshold = -1.0   # keep ALL queries

imgs = sorted(glob.glob("/home/feras/cs_dataset/images/val/crack_000*.jpg"))[:3]
for p in imgs:
    im = Image.open(p).convert("RGB")
    for prompt in ("crack", "thin crack", "floor", "tile", "line"):
        st = proc.set_image(im)
        with torch.autocast(DEV, dtype=torch.bfloat16):
            out = proc.set_text_prompt(prompt=prompt, state=st)
        sc = out.get("scores"); n = 0 if sc is None else int(len(sc))
        mx = 0.0 if n == 0 else float(sc.detach().float().max())
        print(f"{os.path.basename(p):16s} '{prompt}'  n_queries={n}  max_raw_score={mx:.4f}")
    print()
