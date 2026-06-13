#!/usr/bin/env python3
"""Position/orientation robustness test for the FT SAM3 crack model on the live :8012 server.
Pastes a real crack onto a clean surface at a 3x3 grid of positions + 4 rotations, asks the
server to detect "crack", and checks: (a) it fires, (b) the mask centroid lands in the right
cell. Answers "does detection/seg hold in different positions?"."""
import io, glob, os, json, subprocess
import numpy as np
from PIL import Image

SERVER = "http://localhost:8012/infer"
CRACK = "/home/feras/cs_dataset/images/val/crack_0006.jpg"   # strong-detection crack
# clean background = a negative (no-defect) surface image, else flat gray
negs = glob.glob("/home/feras/cs_dataset/images/val/neg_*.jpg")
BG = Image.open(negs[0]).convert("RGB").resize((900, 900)) if negs else Image.new("RGB", (900, 900), (180, 178, 175))

crack = Image.open(CRACK).convert("RGB")

def infer(pil_img, prompt="crack", thr=0.35):
    buf = io.BytesIO(); pil_img.save(buf, "JPEG"); buf.seek(0)
    open("/tmp/_postest.jpg", "wb").write(buf.getvalue())
    r = subprocess.run(["curl","-s","-X","POST",SERVER,"-F","file=@/tmp/_postest.jpg",
                        "-F",f"prompt={prompt}","-F",f"threshold={thr}"], capture_output=True, text=True, timeout=30)
    try:
        d = json.loads(r.stdout); return d
    except: return {"count": -1, "masks": [], "scores": []}

def centroid(masks):
    """avg of all polygon points (normalized) -> (cx,cy)"""
    pts = [p for poly in masks for p in poly]
    if not pts: return None
    a = np.array(pts); return (round(float(a[:,0].mean()),2), round(float(a[:,1].mean()),2))

CELL = 300   # crack tile size on the 900x900 canvas
positions = {  # name: (col,row) -> expected normalized centroid ~ ((col+.5)/3,(row+.5)/3)
    "top-left":(0,0),"top-mid":(1,0),"top-right":(2,0),
    "mid-left":(0,1),"center":(1,1),"mid-right":(2,1),
    "bot-left":(0,2),"bot-mid":(1,2),"bot-right":(2,2),
}
tile = crack.resize((CELL, CELL))

print("=== POSITION GRID (crack pasted in each cell of a 3x3 clean canvas) ===")
hits=0
for name,(c,r) in positions.items():
    canvas = BG.copy(); canvas.paste(tile, (c*CELL, r*CELL))
    d = infer(canvas)
    cen = centroid(d.get("masks",[]))
    exp = ((c+0.5)/3, (r+0.5)/3)
    ok_pos = cen is not None and abs(cen[0]-exp[0])<0.22 and abs(cen[1]-exp[1])<0.22
    detected = d.get("count",0) > 0
    hits += 1 if detected else 0
    top = round(max(d.get("scores",[0]) or [0]),3)
    print(f"{name:10s} expect~{tuple(round(e,2) for e in exp)}  detected={detected}  count={d.get('count')}  centroid={cen}  pos_ok={ok_pos}  top={top}")
print(f"\nGRID DETECTION: {hits}/9 positions detected")

print("\n=== ROTATION (crack centered, rotated) ===")
for ang in (0,45,90,135):
    canvas = BG.copy()
    rt = tile.rotate(ang, expand=False, fillcolor=(180,178,175))
    canvas.paste(rt, (CELL, CELL))
    d = infer(canvas)
    print(f"rot {ang:3d}deg  detected={d.get('count',0)>0}  count={d.get('count')}  top={round(max(d.get('scores',[0]) or [0]),3)}")

print("\n=== SCALE (crack centered, different sizes) ===")
for sz in (150,300,500,750):
    canvas = BG.copy()
    t = crack.resize((sz,sz)); off=(900-sz)//2
    canvas.paste(t,(off,off))
    d = infer(canvas)
    print(f"size {sz:3d}px  detected={d.get('count',0)>0}  count={d.get('count')}  top={round(max(d.get('scores',[0]) or [0]),3)}")
