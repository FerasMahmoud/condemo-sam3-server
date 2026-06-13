#!/usr/bin/env python3
"""Position/orientation invariance test done RIGHT: apply whole-image geometric transforms
(flips, 90-deg rotations, wrap-translations) to real crack images that detect well, and check
the FT SAM3 server (:8012) still detects. Moving the WHOLE image avoids the seam/aspect-distortion
artifacts of pasting a tile. Translation via np.roll (content shifts to a new position)."""
import io, json, subprocess
import numpy as np
from PIL import Image

SERVER = "http://localhost:8012/infer"
IMGS = ["/home/feras/cs_dataset/images/val/crack_0006.jpg",
        "/home/feras/cs_dataset/images/val/crack_0012.jpg",
        "/home/feras/cs_dataset/images/val/scratch_0114.jpg"]

def infer(pil, prompt, thr=0.35):
    buf = io.BytesIO(); pil.save(buf, "JPEG", quality=95);
    open("/tmp/_pt2.jpg","wb").write(buf.getvalue())
    r = subprocess.run(["curl","-s","-X","POST",SERVER,"-F","file=@/tmp/_pt2.jpg",
                        "-F",f"prompt={prompt}","-F",f"threshold={thr}"], capture_output=True, text=True, timeout=30)
    try: d=json.loads(r.stdout); return d.get("count",-1), round(max(d.get("scores",[0]) or [0]),3)
    except: return -1, 0

def roll(pil, fx, fy):
    a = np.array(pil); H,W = a.shape[:2]
    return Image.fromarray(np.roll(np.roll(a, int(fy*H), 0), int(fx*W), 1))

transforms = [
    ("identity",      lambda im: im),
    ("flip-H",        lambda im: im.transpose(Image.FLIP_LEFT_RIGHT)),
    ("flip-V",        lambda im: im.transpose(Image.FLIP_TOP_BOTTOM)),
    ("rot90",         lambda im: im.rotate(90, expand=True)),
    ("rot180",        lambda im: im.rotate(180, expand=True)),
    ("rot270",        lambda im: im.rotate(270, expand=True)),
    ("shift +40%x",   lambda im: roll(im, 0.4, 0.0)),
    ("shift +40%y",   lambda im: roll(im, 0.0, 0.4)),
    ("shift diag",    lambda im: roll(im, 0.3, 0.3)),
]

for path in IMGS:
    name = path.split("/")[-1]
    prompt = "scratch" if "scratch" in name else "crack"
    im = Image.open(path).convert("RGB")
    print(f"\n=== {name} (prompt={prompt}, size={im.size}) ===")
    hits=0
    for tname, tf in transforms:
        c, top = infer(tf(im), prompt)
        det = c>0; hits += 1 if det else 0
        print(f"  {tname:12s} detected={det}  count={c:3d}  top={top}")
    print(f"  --> {hits}/{len(transforms)} transforms detected")
