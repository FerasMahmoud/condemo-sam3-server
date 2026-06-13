#!/usr/bin/env python3
"""
ConDemo SAM3 local segmentation service (FastAPI, :8012).
Foundation-model crack/scratch segmenter — generalizes to the real domain where the
public-data YOLO fails. Runs in venv-sam3 (transformers>=5.10 Sam3Model) on the RTX 5080.

  POST /infer  multipart: file=<image>, prompt="crack"|"scratch" (default crack), threshold=0.4
               -> { source, prompt, count, masks:[[[x,y normalized],...]], scores, inferenceMs, w, h }
  GET  /health -> { status, device, model }
"""
import os
os.environ.setdefault("HF_HOME", "/mnt/c/Users/feras/.cache/huggingface")
import io, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, torch, cv2
from PIL import Image
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from transformers import Sam3Processor, Sam3Model

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("loading SAM3 (facebook/sam3) ...", flush=True)
PROC = Sam3Processor.from_pretrained("facebook/sam3")
MODEL = Sam3Model.from_pretrained("facebook/sam3").to(DEV).eval()
# warmup
with torch.no_grad():
    _w = PROC(images=Image.new("RGB", (640, 640)), text="crack", return_tensors="pt").to(DEV)
    MODEL(**_w)
print(f"SAM3 ready on {DEV}", flush=True)

app = FastAPI(title="condemo SAM3 local", version="1.0")

@app.get("/health")
def health():
    return {"status": "ok", "device": DEV, "model": "facebook/sam3"}

@app.post("/infer")
async def infer(file: UploadFile = File(...), prompt: str = Form("crack"), threshold: float = Form(0.4)):
    raw = await file.read()
    im = Image.open(io.BytesIO(raw)).convert("RGB"); W, H = im.size
    t0 = time.time()
    inp = PROC(images=im, text=prompt, return_tensors="pt").to(DEV)
    with torch.no_grad():
        o = MODEL(**inp)
    res = PROC.post_process_instance_segmentation(
        o, threshold=threshold, mask_threshold=0.5, target_sizes=inp["original_sizes"].tolist())[0]
    masks = res.get("masks", []); scores = [round(float(s), 4) for s in res.get("scores", [])]
    polys = []
    for mk in masks:
        mn = (mk.cpu().numpy() if torch.is_tensor(mk) else np.array(mk)).astype(np.uint8)
        cnts, _ = cv2.findContours(mn, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) < 25:
                continue
            ap = cv2.approxPolyDP(c, 0.002 * cv2.arcLength(c, True), True).reshape(-1, 2).astype(float)
            if len(ap) >= 3:
                polys.append([[round(float(x) / W, 5), round(float(y) / H, 5)] for x, y in ap])
    return JSONResponse({
        "source": "sam3-local", "prompt": prompt, "count": len(polys),
        "masks": polys, "scores": scores, "inferenceMs": round((time.time() - t0) * 1000, 1),
        "w": W, "h": H,
    })
