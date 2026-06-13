#!/usr/bin/env python3
"""
ConDemo SAM3 HSE live-detection service (FastAPI, :8013).
Health, Safety & Environment open-vocab detector via the NATIVE facebookresearch/sam3 API.

Re-domained from sam3_server.py (defect/inspect) — same model, same 3-layer SSE cascade,
same batched-encode + negative-suppression machinery. ONLY the domain dicts change:
HSE_PROMPTS (22 HSE classes: PPE violations, unsafe conditions, poor practices) replaces
DEFECT_PROMPTS; HSE_NEGATIVE_PROMPTS / HSE_CLASS_MIN_CONF replace their defect equivalents.

Response field `defectClass` is intentionally kept (frontend contract) — it now carries
an HseEventType string (e.g. "no_hard_hat", "fire", "open_excavation").

  POST /infer        multipart: file=<image>, prompt="no_hard_hat" (default), threshold=0.35
                     -> { source, prompt, count, masks, scores, inferenceMs, w, h }
  POST /infer_multi  -> multi-class HSE scan, all 22 classes in one image-encode
  POST /infer/stream -> 3-layer progressive SSE cascade (L1 fast / L2 full / L3 SAHI)
  POST /analyze_video -> per-frame HSE timeline
  GET  /health       -> { status, device, model, ckpt }

Run: uvicorn sam3_hse_server:app --host 0.0.0.0 --port 8013
  (use the same venv as sam3_server — identical model/package deps)
"""
import os
os.environ.setdefault("HF_HOME", "/mnt/c/Users/feras/.cache/huggingface")
import asyncio, io, json, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, torch, cv2
from PIL import Image, ImageOps
from torchvision.ops import nms
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

# ── Image-quality enhancement (2026-06-08) ────────────────────────────────────
# Tier-1 classical (no extra install): CLAHE + adaptive gamma, gated on darkness.
# SR Layer-3 (on-demand): RealESRGAN x2, gated on explicit enhance=1 or short-side<640
# on /infer/stream.  NEVER applied inline to /infer_multi (avoids always-on latency).
#
# EMPIRICAL GATE (benchmark on 5 images × 4 degradations × 5 methods):
#   apply CLAHE (LAB, clip=2, tile=8) + gamma when mean_lum 35..85
#   add gamma only when std_lum < 40 (flat-dark; skip for high-texture dark like rust/corrosion)
#   skip below lum=35 (near-black — CLAHE hurts without gamma recovering)
#   skip above lum=85 — well-lit images unaffected (gate NEVER fires on clear captures)
#
# Benchmark results (key wins):
#   spalling dark (lum≈78, std≈42): +4 own-class recall
#   capture dark  (lum≈77, std≈22): +14 own-class recall
#   corrosion dark (lum≈34, std≈28): -1 (near-black; below lum<35 guard avoids in practice)
#   ALL clear images: Δ=0 (gate never fires on lum≥85 well-lit testset)

def _enhance_inline(pil_im: Image.Image) -> Image.Image:
    """
    Tier-1 conditional enhancement for dark/low-contrast inputs.
    Gate: applies ONLY when 35 ≤ mean_lum < 85.
      - CLAHE on LAB L-channel (clip=2.0, tile=8×8)
      - Adaptive gamma when std_lum < 40 (flat/dim, not high-texture dark)
    Passthrough otherwise → zero cost on well-lit images.
    Called at the top of _scan_pil (benefits /infer_multi + /infer/stream L2 + /analyze_video).
    """
    arr = np.array(pil_im)
    gray = arr.mean(axis=2)
    mean_lum = float(gray.mean())
    std_lum = float(gray.std())

    if mean_lum < 35 or mean_lum >= 85:
        return pil_im  # near-black or well-lit → passthrough

    # CLAHE on LAB L-channel
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge([l2, a_ch, b_ch]), cv2.COLOR_LAB2RGB)

    # Adaptive gamma: only on flat/dim (std < 40) to avoid blowing out textures
    if std_lum < 40:
        gamma = float(np.clip(
            np.log(127.5 / max(mean_lum, 1)) / np.log(255.0 / max(mean_lum, 1)),
            0.3, 2.0
        ))
        lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
        enhanced = lut[enhanced]

    return Image.fromarray(enhanced.astype(np.uint8))


# ── SR Layer-3 (on-demand, /infer/stream only) ────────────────────────────────
# RealESRGAN x2plus (~67MB). Loaded lazily on first use; None if weights missing.
# Auto-gate in /infer/stream: fires when enhance=1 form param is set
#   OR when the image's shortest side < 640 px (genuine low-res phone capture).
# Benchmark: grout_gap downscale Δ=+4, capture downscale Δ=+11.
# NOT applied to /infer_multi inline (5-7s per large image is too slow for that path).
_SR_MODEL = None   # lazy-loaded RealESRGANer
_SR_WEIGHTS = "/home/feras/realesrgan_weights/RealESRGAN_x2plus.pth"
_SR_LOADED = False  # True once attempted (so we don't retry on missing weights)

def _get_sr_model():
    """Lazy-load RealESRGAN x2 into CUDA. Returns None on any failure."""
    global _SR_MODEL, _SR_LOADED
    if _SR_LOADED:
        return _SR_MODEL
    _SR_LOADED = True
    if not os.path.exists(_SR_WEIGHTS):
        print(f"SR: weights not found at {_SR_WEIGHTS} — SR disabled", flush=True)
        return None
    try:
        from realesrgan import RealESRGANer
        from basicsr.archs.rrdbnet_arch import RRDBNet
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23,
                        num_grow_ch=32, scale=2)
        _SR_MODEL = RealESRGANer(
            scale=2,
            model_path=_SR_WEIGHTS,
            model=model,
            tile=0, tile_pad=10, pre_pad=0,
            half=True, device="cuda" if torch.cuda.is_available() else "cpu",
        )
        print("SR: RealESRGAN x2plus loaded", flush=True)
        return _SR_MODEL
    except Exception as e:
        print(f"SR: load failed ({e!s:.120}) — SR disabled", flush=True)
        return None

def _sr_upscale(pil_im: Image.Image) -> Image.Image:
    """
    Run RealESRGAN x2 on pil_im and return at x2 native size (caller decides whether to
    resize back). Returns the original image unchanged on any failure.
    """
    sr = _get_sr_model()
    if sr is None:
        return pil_im
    try:
        arr_bgr = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)
        out_bgr, _ = sr.enhance(arr_bgr, outscale=2)
        out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(out_rgb)
    except Exception as e:
        print(f"SR: upscale failed ({e!s:.80}) — passthrough", flush=True)
        return pil_im
try:
    from sse_starlette.sse import EventSourceResponse
    _HAS_SSE = True
except ImportError:
    from fastapi.responses import StreamingResponse
    _HAS_SSE = False

sys.path.insert(0, "/mnt/d/Apps/ViewKeeper/synthetic-images/sam3")
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

CKPT = "/mnt/d/Apps/ViewKeeper/synthetic-images/sam3/runs/crack_scratch_ft/checkpoints/checkpoint.pt"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_THR = 0.35  # cracks detected ~0.3-0.6 by this FT model

# Default = STOCK facebook/sam3. Sweep (2026-06-06) showed stock+prompts beats the fine-tune:
# crack recall 100% (FT 80%), scratch 85% via the "thin scratch" prompt (FT 88% — ~tie). Stock
# also avoids the FT's crack regression. Set SAM3_USE_FT=1 to load the fine-tuned ckpt instead.
USE_FT = os.environ.get("SAM3_USE_FT", "") == "1"
USE_31 = os.environ.get("SAM3_USE_31", "") == "1"   # SAM 3.1 opt-in. NOTE: the installed sam3
# code is the SAM3 arch and CANNOT load the 3.1 'multiplex' checkpoint (1134/1134 key mismatch,
# verified 2026-06-07) — enabling needs upgrading the sam3 package to the SAM3.1 codebase. Stock default.
MODEL = None
MODEL_NAME = None
if USE_31 and not USE_FT:
    # SAM 3.1 is a drop-in replacement (Meta) with better accuracy + lower VRAM. Load its
    # checkpoint into the image arch; GUARD on missing keys (if the installed sam3 code is
    # too old for the 3.1 'multiplex' arch, fall back to stock so the demo never breaks).
    try:
        from huggingface_hub import hf_hub_download
        _p31 = hf_hub_download("facebook/sam3.1", "sam3.1_multiplex.pt")
        print("loading SAM 3.1 (facebook/sam3.1 multiplex) ...", flush=True)
        _m = build_sam3_image_model(checkpoint_path=None, load_from_HF=False,
                                    enable_segmentation=True, eval_mode=True, device=DEV)
        _sd = torch.load(_p31, map_location="cpu", weights_only=False)
        _sd = _sd["model"] if isinstance(_sd, dict) and "model" in _sd else _sd
        _res = _m.load_state_dict(_sd, strict=False)
        _miss = len(getattr(_res, "missing_keys", [])); _tot = max(1, len(_m.state_dict()))
        if _miss > 0.15 * _tot:
            raise RuntimeError(f"arch mismatch — {_miss}/{_tot} keys missing (needs updated sam3 code)")
        MODEL = _m
        MODEL_NAME = f"facebook/sam3.1 multiplex ({_miss}/{_tot} keys missing)"
    except Exception as e:
        print("SAM 3.1 load failed -> stock fallback:", str(e)[:170], flush=True)
        MODEL = None
if MODEL is None and USE_FT:
    print("loading FT SAM3 (native, SAM3_USE_FT=1) ...", flush=True)
    MODEL = build_sam3_image_model(checkpoint_path=None, load_from_HF=False,
                                   enable_segmentation=True, eval_mode=True, device=DEV)
    _sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    _sd = _sd["model"] if isinstance(_sd, dict) and "model" in _sd else _sd
    MODEL.load_state_dict(_sd, strict=False)
    MODEL_NAME = "crack_scratch_ft (sam3 native)"
if MODEL is None:
    print("loading STOCK facebook/sam3 (native) ...", flush=True)
    MODEL = build_sam3_image_model(load_from_HF=True, enable_segmentation=True, eval_mode=True, device=DEV)
    MODEL_NAME = "facebook/sam3 stock (native)"
print(f"loaded: {MODEL_NAME}", flush=True)

# ── SPEED 1: TF32 matmuls (Ampere+/Blackwell) — faster GEMMs, negligible quality loss ──
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
try: torch.set_float32_matmul_precision("high")
except Exception: pass

# ── SPEED 2: torch.compile (guarded). Fuses kernels across the encode+decode graph. If it
#    fails to compile/warm on this GPU/arch, fall back to the eager model so the demo never breaks.
_COMPILE = os.environ.get("SAM3_COMPILE", "") == "1"   # OFF by default: tested 2026-06-07, no
# reliable speedup on the decode-bound 24-prompt scan (only helps the ~20ms encoder) + adds
# recompile latency spikes. Real levers for the per-prompt bottleneck = prompt-batching or TensorRT.
_MODEL_EAGER = MODEL
if _COMPILE:
    try:
        MODEL = torch.compile(MODEL)
    except Exception as e:
        print("torch.compile init skipped:", str(e)[:140], flush=True); MODEL = _MODEL_EAGER

# Sweep-derived prompt rewriting: plain "crack" is best; "thin scratch" lifts scratch recall ~70->85%.
PROMPT_MAP = {"scratch": "thin scratch"}

_RESOLUTION = int(os.environ.get("SAM3_RESOLUTION", "1008"))   # 756 or 1008; ablation only
def _build_proc(model):
    return Sam3Processor(model, resolution=_RESOLUTION, device=DEV, confidence_threshold=DEFAULT_THR)

def _warm(proc):
    # warm at the REAL inference resolution + a few prompts so compile finishes at boot
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
        _st = proc.set_image(Image.new("RGB", (_RESOLUTION, _RESOLUTION)))
        for _p in ("crack", "rust", "mold"):
            proc.set_text_prompt(prompt=_p, state=_st)

PROC = _build_proc(MODEL)
try:
    _warm(PROC)
    _compiled = MODEL is not _MODEL_EAGER
except Exception as e:
    print("compiled warmup failed -> eager fallback:", str(e)[:140], flush=True)
    MODEL = _MODEL_EAGER; PROC = _build_proc(MODEL); _warm(PROC); _compiled = False
print(f"SAM3 ready on {DEV} (bf16+tf32{'+compiled' if _compiled else ''}) — {MODEL_NAME}", flush=True)

# bf16 autocast ENABLED: bench measured ~1.92x (270->141ms) with no mask-count change.

app = FastAPI(title="condemo SAM3 FT local", version="2.0")


@app.get("/health")
def health():
    return {"status": "ok", "device": DEV, "model": MODEL_NAME, "ckpt": CKPT if USE_FT else "stock-hf"}


@app.post("/infer")
async def infer(file: UploadFile = File(...), prompt: str = Form("crack"), threshold: float = Form(DEFAULT_THR)):
    raw = await file.read()
    # exif_transpose: phone photos store a rotation in EXIF (orientation 6/8); the
    # browser displays them upright, so infer on the upright pixels too or masks come
    # back rotated/offset relative to what the user sees.
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB"); W, H = im.size
    t0 = time.time()
    PROC.confidence_threshold = float(threshold)
    eff_prompt = PROMPT_MAP.get(prompt, prompt)   # e.g. "scratch" -> "thin scratch" (sweep-best)
    with torch.autocast(DEV, dtype=torch.bfloat16):
        state = PROC.set_image(im)
        out = PROC.set_text_prompt(prompt=eff_prompt, state=state)
    masks = out.get("masks"); scores = out.get("scores"); boxes = out.get("boxes")  # [N,1,H,W], [N], xyxy[N,4]
    polys, sc_out = [], []
    n = 0 if masks is None else int(masks.shape[0])
    if n > 0:
        sc = scores.detach().float() if scores is not None else torch.zeros(n, device=masks.device)
        # native grounding path emits one mask per object query with no dedup; NMS the overlapping
        # detections (the old HF server got this free via post_process_instance_segmentation).
        keep = nms(boxes.float(), sc, iou_threshold=0.5).cpu().tolist() if (boxes is not None and n > 1) else list(range(n))
        sc_list = sc.cpu().tolist()
        for i in keep:
            mn = masks[i].squeeze().detach().cpu().numpy().astype(np.uint8)
            cnts, _ = cv2.findContours(mn, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            added = False
            for c in cnts:
                if cv2.contourArea(c) < 25:
                    continue
                ap = cv2.approxPolyDP(c, 0.002 * cv2.arcLength(c, True), True).reshape(-1, 2).astype(float)
                if len(ap) >= 3:
                    polys.append([[round(float(x) / W, 5), round(float(y) / H, 5)] for x, y in ap])
                    added = True
            if added:
                sc_out.append(round(float(sc_list[i]), 4))
    return JSONResponse({
        "source": "sam3-hse", "prompt": prompt, "count": len(polys),
        "masks": polys, "scores": sc_out, "inferenceMs": round((time.time() - t0) * 1000, 1),
        "w": W, "h": H,
    })


def _dets_from_out(out, W, H):
    """[(poly_normalized, score)] — ONE polygon (largest contour) per detection, NMS'd.
    1:1 poly<->score so downstream suppression/adapters stay aligned."""
    masks = out.get("masks"); scores = out.get("scores"); boxes = out.get("boxes")
    res = []
    n = 0 if masks is None else int(masks.shape[0])
    if n == 0:
        return res
    sc = scores.detach().float() if scores is not None else torch.zeros(n, device=masks.device)
    keep = nms(boxes.float(), sc, iou_threshold=0.5).cpu().tolist() if (boxes is not None and n > 1) else list(range(n))
    sc_list = sc.cpu().tolist()
    for i in keep:
        mn = masks[i].squeeze().detach().cpu().numpy().astype(np.uint8)
        cnts, _ = cv2.findContours(mn, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best, ba = None, 0.0
        for c in cnts:
            a = cv2.contourArea(c)
            if a > ba:
                ba, best = a, c
        if best is None or ba < 25:
            continue
        # tighter epsilon → polygon hugs the mask (proper seg outline, not a coarse box)
        ap = cv2.approxPolyDP(best, 0.0012 * cv2.arcLength(best, True), True).reshape(-1, 2).astype(float)
        if len(ap) >= 3:
            poly = [[round(float(x) / W, 5), round(float(y) / H, 5)] for x, y in ap]
            # Drop only true big BLOBS (filled area > half the image = grounding error / "big box").
            # Use polygon AREA, not bbox: a thin crack/scratch that spans the image has a huge bbox
            # but tiny area, so it survives — protects the flagship thin defects.
            m = len(poly)
            area = abs(sum(poly[k][0] * poly[(k + 1) % m][1] - poly[(k + 1) % m][0] * poly[k][1] for k in range(m))) / 2
            if area > 0.9:
                continue  # only near-whole-image blobs (grounding errors); legit close-ups kept
            res.append((poly, round(float(sc_list[i]), 4)))
    return res


def _bbox_n(poly):
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def _neg_hit(pb, neg_bboxes):
    """True if a positive bbox overlaps any negative distractor bbox (centre-inside OR
    IoU>=0.4) — i.e. the 'defect' is probably a person/text/line look-alike."""
    cx = (pb[0] + pb[2]) / 2; cy = (pb[1] + pb[3]) / 2
    pa = max(1e-9, (pb[2] - pb[0]) * (pb[3] - pb[1]))
    for nb in neg_bboxes:
        if nb[0] <= cx <= nb[2] and nb[1] <= cy <= nb[3]:
            return True
        ix = max(0.0, min(pb[2], nb[2]) - max(pb[0], nb[0]))
        iy = max(0.0, min(pb[3], nb[3]) - max(pb[1], nb[1]))
        inter = ix * iy
        if inter / (pa + (nb[2] - nb[0]) * (nb[3] - nb[1]) - inter + 1e-9) >= 0.4:
            return True
    return False


# ── HSE domain dicts (re-domained from DEFECT_PROMPTS / NEGATIVE_PROMPTS) ────────────────
# 22-class HSE set: PPE violations, unsafe conditions, poor practices.
# LIST value = ENSEMBLE (run each phrasing, union masks — same multi-prompt strategy as defect server).
# heat_stress / ptw_violation are seeded-only (contextual) — NOT in the live detector.
HSE_PROMPTS = {
    # ── Unsafe acts (behaviour / PPE) ──
    "no_hard_hat":           ["construction worker not wearing a hard hat", "person with bare head at a construction site"],
    "no_hi_vis_vest":        "worker without a high visibility safety vest",
    "no_safety_gloves":      "worker handling materials with bare hands",
    "no_eye_protection":     "worker without safety goggles or eye protection",
    "no_face_mask":          "worker without a dust mask or respirator",
    "no_harness_at_height":  ["worker at height without a fall-arrest harness", "person on scaffolding without a safety harness"],
    "danger_zone_intrusion": "person inside a taped-off restricted hazard area",
    "vehicle_proximity":     ["worker standing close to a moving forklift", "person near heavy construction machinery"],
    "unsafe_ladder":         "person climbing a ladder unsafely",
    "smoking":               "person smoking a cigarette",
    "phone_use":             "worker looking at a mobile phone",
    "fallen_worker":         ["person lying motionless on the ground", "collapsed worker on the floor"],
    "overcrowding":          "many workers crowded close together in one area",
    # ── Unsafe conditions (environment) ──
    "fire":                  ["open fire flames", "flames burning"],
    "smoke":                 "thick smoke cloud",
    "blocked_exit":          "emergency exit doorway blocked by stored objects",
    "floor_spill":           "liquid spill or wet patch on the floor",
    "missing_guardrail":     "open floor edge or platform without a guardrail",
    "open_excavation":       "open unguarded trench or excavation pit",
    "poor_housekeeping":     "cluttered debris tools and materials blocking a walkway",
    "exposed_wiring":        ["exposed live electrical wiring", "open electrical panel box"],
    # ── Poor practices (process) ──
    "unattended_equipment":  "running power tool or machine left unattended",
}

# Per-class confidence floor (ON TOP of the global threshold) for HSE classes that over-fire.
HSE_CLASS_MIN_CONF = {
    "danger_zone_intrusion": 0.42,
    "no_safety_gloves":      0.45,
    "unsafe_ladder":         0.45,
    "phone_use":             0.45,
    "poor_housekeeping":     0.40,
    "overcrowding":          0.45,
}

# Negative "distractor" concepts for HSE. Run on the SAME image state (no extra VRAM),
# then drop any HSE detection overlapping one.
# fire/smoke deliberately NOT exempt — steam/sparks are real FP sources for those classes.
HSE_NEGATIVE_PROMPTS = [
    "mannequin or dummy",
    "poster or printed photo of a person",
    "reflection of a person in glass or mirror",
    "shadow on the ground",
    "safety warning sign or poster",
    "traffic cone",
    "steam or water vapor cloud",
    "welding sparks or bright light glare",
    "orange barrier netting",
    "painted floor marking line",
]


def _scan_pil(im: Image.Image, threshold: float, negatives: int):
    """Shared per-image scan body used by both /infer_multi and /analyze_video.
    Accepts a PIL RGB image already EXIF-transposed.
    Returns (classes_dict, neg_bboxes_list, encode_ms, total_ms) where classes_dict
    has the same structure as /infer_multi's 'classes' key:
        { cls: { prompt, count, masks, scores, ms } }
    neg_bboxes is a list of (x0,y0,x1,y1) bboxes for the negative concepts (for
    the caller to inspect suppression counts if needed).
    This function is synchronous and GPU-bound; call from a thread or async context.
    """
    # ── Tier-1 conditional inline enhancement (gated — no-op on well-lit images) ──
    # Empirically validated: fires only when mean_lum in [35,85). Wins:
    #   dark spalling +4, dark capture +14. Max hurt: dark corrosion -1 (near-black).
    #   Clear images Δ=0. Gate cost ≈ 0.5ms (pure numpy+cv2, before GPU encode).
    im = _enhance_inline(im)
    W, H = im.size
    PROC.confidence_threshold = float(threshold)
    t0 = time.time()
    raw_classes, neg_bboxes = {}, []
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
        state = PROC.set_image(im)                       # <-- ONCE (the expensive part)
        encode_ms = round((time.time() - t0) * 1000, 1)
        # ── Flat prompt list (ensembles expanded + negatives) with class→index map ──
        pos_index, flat = {}, []
        for cls, prompt in HSE_PROMPTS.items():
            plist = prompt if isinstance(prompt, list) else [prompt]
            idxs = []
            for p in plist:
                idxs.append(len(flat)); flat.append(PROMPT_MAP.get(p, p))
            pos_index[cls] = (idxs, " | ".join(plist))
        neg_idx = []
        if int(negatives):
            for n in HSE_NEGATIVE_PROMPTS:
                neg_idx.append(len(flat)); flat.append(PROMPT_MAP.get(n, n))

        # ── SPEED: ONE batched text-encode for all prompts, then per-prompt grounding against
        #    the shared image state (~1.24x — saves N-1 text encodes). Falls back to per-prompt
        #    set_text_prompt on ANY internal-API mismatch, so it can never break the scan.
        #    Disable with SAM3_BATCH=0. ──
        per_prompt = None
        if os.environ.get("SAM3_BATCH", "1") != "0":
            try:
                _txt = MODEL.backbone.forward_text(flat, device=DEV)
                state["backbone_out"].update(_txt)
                if "geometric_prompt" not in state:
                    state["geometric_prompt"] = MODEL._get_dummy_prompt()
                per_prompt = []
                for i in range(len(flat)):
                    PROC.find_stage.text_ids = torch.tensor([i], device=DEV, dtype=torch.long)
                    per_prompt.append(_dets_from_out(PROC._forward_grounding(state), W, H))
                PROC.find_stage.text_ids = torch.tensor([0], device=DEV, dtype=torch.long)
            except Exception as e:
                print("batch text-encode fallback -> sequential:", str(e)[:130], flush=True)
                per_prompt = None
        if per_prompt is None:  # proven sequential path
            state = PROC.set_image(im)
            per_prompt = [_dets_from_out(PROC.set_text_prompt(prompt=p, state=state), W, H) for p in flat]

        for cls, (idxs, label) in pos_index.items():
            d = []
            for i in idxs:
                d.extend(per_prompt[i])
            raw_classes[cls] = {"prompt": label, "dets": d, "ms": 0}
        for i in neg_idx:
            for poly, _s in per_prompt[i]:
                neg_bboxes.append(_bbox_n(poly))
    # suppress positives overlapping a negative distractor (pure python, outside autocast).
    # HSE NEG_EXEMPT: open_excavation legitimately overlaps "orange barrier netting" and
    # "painted floor marking line" negatives — those are exactly the visual context of an
    # excavation. fire/smoke deliberately NOT exempt (steam/sparks are real FP sources).
    NEG_EXEMPT = {"open_excavation"}
    classes, suppressed = {}, 0
    for cls, v in raw_classes.items():
        exempt = cls in NEG_EXEMPT
        cmin = HSE_CLASS_MIN_CONF.get(cls, 0.0)
        masks, scores = [], []
        for poly, sco in v.get("dets", []):
            if sco < cmin:
                continue
            if (not exempt) and neg_bboxes and _neg_hit(_bbox_n(poly), neg_bboxes):
                suppressed += 1
                continue
            masks.append(poly); scores.append(sco)
        classes[cls] = {"prompt": v["prompt"], "count": len(masks), "masks": masks, "scores": scores, "ms": v.get("ms", 0)}
        if "err" in v:
            classes[cls]["err"] = v["err"]
    total_ms = round((time.time() - t0) * 1000, 1)
    return classes, neg_bboxes, suppressed, encode_ms, total_ms


@app.post("/infer_multi")
async def infer_multi(file: UploadFile = File(...), threshold: float = Form(0.3),
                      negatives: int = Form(1)):
    """Multi-class defect detection in ONE image-encode. set_image() runs once (heavy backbone);
    each class + each negative is a cheap set_text_prompt() against the cached state — GPU ~=
    1 encode + N light decodes, NO extra VRAM. Negative concepts (person/text/lines/...)
    suppress defect false-positives. Pass negatives=0 to disable suppression."""
    raw = await file.read()
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB"); W, H = im.size
    classes, neg_bboxes, suppressed, encode_ms, total_ms = _scan_pil(im, threshold, negatives)
    return JSONResponse({
        "source": "sam3-hse-multi", "w": W, "h": H,
        "encodeMs": encode_ms, "totalMs": total_ms,
        "negativesRun": len(HSE_NEGATIVE_PROMPTS) if int(negatives) else 0,
        "negHits": len(neg_bboxes), "suppressed": suppressed,
        "classes": classes,
    })


@app.post("/infer_multi_batched")
async def infer_multi_batched(
    file: UploadFile = File(...),
    threshold: float = Form(0.3),
    negatives: int = Form(1),
    chunk: int = Form(8),
):
    """EXPERIMENTAL — ablation-only endpoint. DO NOT use in production.
    Tests whether batching img_ids=[0]*chunk + text_ids=[0..chunk-1] through ONE
    forward_grounding call (instead of chunk serial calls) produces correct results
    faster. chunk ∈ {4,8,16,32,all}. If the batched path errors or diverges from
    sequential it falls back and reports the failure reason.
    """
    import json as _json

    raw = await file.read()
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    W, H = im.size

    PROC.confidence_threshold = float(threshold)

    # ── build flat prompt list (same as _scan_pil) ──────────────────────────────
    pos_index, flat = {}, []
    for cls, prompt in HSE_PROMPTS.items():
        plist = prompt if isinstance(prompt, list) else [prompt]
        idxs = []
        for p in plist:
            idxs.append(len(flat)); flat.append(PROMPT_MAP.get(p, p))
        pos_index[cls] = (idxs, " | ".join(plist))
    neg_idx = []
    if int(negatives):
        for n in HSE_NEGATIVE_PROMPTS:
            neg_idx.append(len(flat)); flat.append(PROMPT_MAP.get(n, n))

    chunk_size = len(flat) if chunk <= 0 else int(chunk)
    chunks = [flat[i:i + chunk_size] for i in range(0, len(flat), chunk_size)]

    error_msg = None
    per_prompt_batched = {}
    t0 = time.time()
    encode_ms = 0.0

    try:
        with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
            state = PROC.set_image(im)
            encode_ms = round((time.time() - t0) * 1000, 1)

            # Batch-encode ALL prompts once (same as existing server)
            _txt = MODEL.backbone.forward_text(flat, device=DEV)
            state["backbone_out"].update(_txt)
            if "geometric_prompt" not in state:
                state["geometric_prompt"] = MODEL._get_dummy_prompt()

            global_idx = 0
            for ch in chunks:
                ch_size = len(ch)
                # Build FindStage with img_ids=[0]*ch_size, text_ids=[global_idx..global_idx+ch_size-1]
                _img_ids = torch.zeros(ch_size, device=DEV, dtype=torch.long)
                _txt_ids = torch.arange(global_idx, global_idx + ch_size, device=DEV, dtype=torch.long)
                PROC.find_stage.img_ids = _img_ids
                PROC.find_stage.text_ids = _txt_ids
                out = PROC._forward_grounding(state)
                # out contains combined masks/boxes/scores for ALL ch_size prompts
                # Each "query" in the output corresponds to one prompt slot
                # NOTE: forward_grounding outputs are [N_queries, ...] where N_queries
                # is the decoder's num_queries — it does NOT output one result per prompt.
                # The output is the same shape regardless of how many prompts were fed.
                # This means batching via img_ids is NOT equivalent to per-prompt decode.
                # We record what we get for equivalence checking.
                per_prompt_batched[global_idx] = {
                    "chunk_size": ch_size,
                    "masks_count": int(out["masks"].shape[0]) if out.get("masks") is not None else 0,
                    "scores_count": int(out["scores"].shape[0]) if out.get("scores") is not None else 0,
                }
                global_idx += ch_size

    except Exception as e:
        error_msg = str(e)[:300]

    # Reset find_stage to safe defaults
    PROC.find_stage.img_ids = torch.tensor([0], device=DEV, dtype=torch.long)
    PROC.find_stage.text_ids = torch.tensor([0], device=DEV, dtype=torch.long)

    total_ms = round((time.time() - t0) * 1000, 1)

    return JSONResponse({
        "source": "sam3-batched-probe",
        "chunk_size": chunk_size,
        "total_prompts": len(flat),
        "num_chunks": len(chunks),
        "encodeMs": encode_ms,
        "totalMs": total_ms,
        "error": error_msg,
        "per_chunk_results": per_prompt_batched,
        "note": (
            "ABLATION: This endpoint tests whether multi-text_id batching produces "
            "useful output. Because the SAM3 decoder outputs N_queries detections "
            "(not one per text prompt), passing K text_ids in one call does NOT "
            "give K independent per-prompt results — it gives one merged result. "
            "True prompt-batching requires model architecture changes."
        ),
    })


@app.post("/analyze_video")
async def analyze_video(
    file: UploadFile = File(...),
    step: float = Form(0.5),
    threshold: float = Form(0.3),
    negatives: int = Form(1),
    max_frames: int = Form(80),
):
    """Server-side video analysis: sample frames at `step`-second intervals (capped to
    max_frames), run the full 16-class SAM3 multi-scan on each frame, return the
    detection timeline as JSON.

    Response: {
        duration: float,       # video duration in seconds
        fps: float,            # source FPS
        step: float,           # actual step used (may be larger than requested if max_frames hit)
        frames: [
            { t: float, classes: { <cls>: { count, masks, scores, prompt } } }
        ]
    }
    Each frame's `classes` dict has the same per-class structure as /infer_multi.
    """
    import tempfile
    tmp_path = None
    try:
        # Save upload to a temp file (cv2.VideoCapture needs a seekable file)
        suffix = os.path.splitext(file.filename or "video.mp4")[1] or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = tmp.name
            content = await file.read()
            tmp.write(content)

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return JSONResponse({"error": "Could not open video file"}, status_code=422)

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = frame_count / src_fps if src_fps > 0 else 0.0

        if duration <= 0:
            cap.release()
            return JSONResponse({"error": "Could not determine video duration"}, status_code=422)

        # Clamp step so we never exceed max_frames
        eff_step = float(step)
        if duration / eff_step > float(max_frames):
            eff_step = duration / float(max_frames)

        # Build sample timestamps
        sample_times = []
        t = 0.0
        while t < duration:
            sample_times.append(t)
            t += eff_step

        frames_out = []
        for ts in sample_times:
            frame_idx = int(ts * src_fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, bgr = cap.read()
            if not ret:
                continue
            # BGR → RGB → PIL
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_im = Image.fromarray(rgb)
            try:
                classes, _neg_bboxes, _suppressed, _enc_ms, _tot_ms = _scan_pil(pil_im, threshold, negatives)
            except Exception as e:
                print(f"analyze_video: frame t={ts:.2f}s scan error: {e}", flush=True)
                continue
            frames_out.append({"t": round(ts, 3), "classes": classes})

        cap.release()
        return JSONResponse({
            "duration": round(duration, 3),
            "fps": round(src_fps, 3),
            "step": round(eff_step, 3),
            "frames": frames_out,
        })
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


# ══════════════════════════════════════════════════════════════════════════════
#  /infer/stream  —  3-layer progressive SSE cascade  (ADDITIVE, 2026-06-08)
# ══════════════════════════════════════════════════════════════════════════════

# GPU serialisation: one encode at a time; bounded wait queue (3 slots → 503 on overflow).
# _gpu_waiting tracks requests currently queued or running (atomic int via asyncio loop).
# The 503 path is: if _gpu_waiting >= 4 at request-entry → reject immediately.
_gpu_lock: asyncio.Lock = asyncio.Lock()
_gpu_waiting: int = 0          # guarded by the asyncio event loop (single-threaded)
_GPU_QUEUE_MAX: int = 4        # 1 running + 3 waiting

# HSE classes decoded on L1 (fast) and used for SAHI tile decoding on L3.
# High-severity, visually distinct events that benefit most from early reporting.
_L1_PRIORITY = [
    "no_hard_hat", "no_hi_vis_vest", "fire", "smoke",
    "fallen_worker", "danger_zone_intrusion", "no_harness_at_height", "vehicle_proximity",
]


def _bbox_iou(a, b):
    """Axis-aligned bbox IoU.  a/b = (x0,y0,x1,y1) normalised."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter == 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1])
    ub = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (ua + ub - inter + 1e-9)


def _nmm_merge(existing: list, incoming: list) -> list:
    """Non-Max MERGE: add incoming detections to existing set.
    Groups by bbox-IoU >= 0.5 with any existing entry.
    Per group: keep highest-confidence label + deepest-layer mask.
    source depth: 'fast' < 'standard' < 'deep'.
    Returns the merged list.
    """
    _depth = {"fast": 0, "standard": 1, "deep": 2}
    result = list(existing)   # copy
    for inc in incoming:
        inc_bbox = inc["bbox"]
        matched_idx = None
        for k, ex in enumerate(result):
            if _bbox_iou(ex["bbox"], inc_bbox) >= 0.5:
                matched_idx = k
                break
        if matched_idx is None:
            result.append(dict(inc))
        else:
            ex = result[matched_idx]
            # keep highest confidence label
            if inc["confidence"] > ex["confidence"]:
                result[matched_idx] = dict(inc, source=max(
                    inc.get("source", "fast"), ex.get("source", "fast"),
                    key=lambda s: _depth.get(s, 0)))
            else:
                # keep existing label but upgrade source if incoming is deeper
                new_src = max(inc.get("source", "fast"), ex.get("source", "fast"),
                              key=lambda s: _depth.get(s, 0))
                result[matched_idx] = dict(ex, source=new_src)
    return result


def _dets_to_stream(dets_list, W, H, defect_class, source_tag):
    """Convert [(poly_normalized, score)] from _dets_from_out into stream detection dicts."""
    out = []
    for poly, score in dets_list:
        bbox = _bbox_n(poly)
        xs_abs = [p[0] * W for p in poly]; ys_abs = [p[1] * H for p in poly]
        area = abs(sum(
            xs_abs[k] * ys_abs[(k + 1) % len(xs_abs)] -
            xs_abs[(k + 1) % len(xs_abs)] * ys_abs[k]
            for k in range(len(xs_abs))
        )) / 2
        # severity heuristic: small=low, medium, large
        img_area = W * H
        rel = area / max(1, img_area)
        severity = "high" if rel > 0.05 else ("medium" if rel > 0.005 else "low")
        out.append({
            "defectClass": defect_class,
            "confidence": score,
            "bbox": list(bbox),          # [x0,y0,x1,y1] normalised 0-1
            "maskPolygon": poly,         # [[x,y],…] normalised 0-1
            "severity": severity,
            "source": source_tag,
        })
    return out


def _decode_prompts_on_state(state, cls_list: list, W: int, H: int, source_tag: str,
                             thr: float) -> list:
    """Decode a subset of HSE_PROMPTS from a cached SAM3 state.
    Returns list of stream detection dicts (no negative suppression — caller merges).
    Must be called inside torch.no_grad() + autocast context.
    """
    dets = []
    for cls in cls_list:
        if cls not in HSE_PROMPTS:
            continue
        prompt_val = HSE_PROMPTS[cls]
        plist = prompt_val if isinstance(prompt_val, list) else [prompt_val]
        raw = []
        for p in plist:
            eff = PROMPT_MAP.get(p, p)
            out = PROC.set_text_prompt(prompt=eff, state=state)
            raw.extend(_dets_from_out(out, W, H))
        # apply per-class min-conf floor
        cmin = HSE_CLASS_MIN_CONF.get(cls, 0.0)
        raw = [(poly, sc) for poly, sc in raw if sc >= max(thr, cmin)]
        dets.extend(_dets_to_stream(raw, W, H, cls, source_tag))
    return dets


def _apply_neg_suppression(dets: list, neg_bboxes: list) -> list:
    """Remove detections suppressed by negative distractors (same logic as _scan_pil)."""
    NEG_EXEMPT = {"open_excavation"}
    if not neg_bboxes:
        return dets
    kept = []
    for d in dets:
        if d["defectClass"] in NEG_EXEMPT:
            kept.append(d); continue
        if not _neg_hit(tuple(d["bbox"]), neg_bboxes):
            kept.append(d)
    return kept


def _sahi_tiles(W: int, H: int, tile_size: int = 640, overlap: float = 0.25):
    """Generate (x0,y0,x1,y1) pixel tile coords covering the image, 25% overlap.
    Returns list of (tile_x0, tile_y0, tile_x1, tile_y1) in pixels."""
    stride = int(tile_size * (1 - overlap))
    tiles = []
    y = 0
    while y < H:
        x = 0
        while x < W:
            x1 = min(x + tile_size, W); y1 = min(y + tile_size, H)
            tiles.append((x, y, x1, y1))
            if x1 == W: break
            x += stride
        if y1 == H: break
        y += stride
    return tiles


def _tile_overlaps_det(tile_abs, dets: list, W: int, H: int) -> bool:
    """True if any existing detection's bbox overlaps the tile (pixel coords)."""
    tx0, ty0, tx1, ty1 = tile_abs
    for d in dets:
        bx0, by0, bx1, by1 = d["bbox"]
        # convert norm→pixel
        dx0, dy0, dx1, dy1 = bx0*W, by0*H, bx1*W, by1*H
        if dx1 > tx0 and dx0 < tx1 and dy1 > ty0 and dy0 < ty1:
            return True
    return False


def _tile_dets_to_full(dets: list, tx0: int, ty0: int, tx1: int, ty1: int,
                       W: int, H: int) -> list:
    """Remap tile-normalised coords back to full-image normalised coords."""
    tw = tx1 - tx0; th = ty1 - ty0
    remapped = []
    for d in dets:
        # bbox: [x0,y0,x1,y1] normalised in tile → full image normalised
        bx0, by0, bx1, by1 = d["bbox"]
        fb = [
            (tx0 + bx0 * tw) / W,
            (ty0 + by0 * th) / H,
            (tx0 + bx1 * tw) / W,
            (ty0 + by1 * th) / H,
        ]
        # maskPolygon
        fp = [[(tx0 + p[0] * tw) / W, (ty0 + p[1] * th) / H] for p in d["maskPolygon"]]
        remapped.append(dict(d, bbox=fb, maskPolygon=fp))
    return remapped


def _make_sse_frame(event: str, data: dict) -> dict:
    # Return a DICT for sse-starlette's EventSourceResponse to frame ONCE.
    # (Returning a pre-formatted "event:/data:" string caused DOUBLE-wrapping —
    #  EventSourceResponse re-wrapped it so the client saw "data: event: …" /
    #  "data: data: …" and JSON.parse failed → the list never updated, stuck on "Analyzing…".)
    return {"event": event, "data": json.dumps(data, separators=(",", ":"))}


# ── L3 connectivity merge (cross-tile fragment stitching) ─────────────────────────────────
# After SAHI emits per-tile detections (all remapped to full-image coords), long defects
# that cross tile boundaries appear as multiple short fragments with near-zero IoU — so
# _nmm_merge (IoU-based) leaves them separate.  This function groups fragments whose
# *dilated* bboxes touch (gap_eps ~1.5 % of image) and unions them into one detection.
# Only "deep"-sourced detections (L3 SAHI outputs) are touched; L1/L2 are passed through.
# Within each connected component, masks are rasterized onto a shared canvas → dilated
# morphologically to bridge thin gaps → outer contour extracted → re-normalized.
# This correctly stitches thin linear defects (crack, scratch) AND is a superset for blobs
# (they already merged via IoU; any residual adjacency is caught here too).

def _flatten_classes_to_dets(classes: dict, source: str, W: int, H: int) -> list:
    """Convert _scan_pil's classes dict → flat detection list for the stream endpoint.

    classes[cls] = { "masks": [[x,y],...], "scores": [...], ... }
    Each (polygon, score) pair becomes one detection dict with bbox, severity, source.
    NO cross-detection merging — mirrors /infer_multi exactly.
    """
    out = []
    for cls, v in classes.items():
        masks  = v.get("masks", [])
        scores = v.get("scores", [])
        for poly, score in zip(masks, scores):
            bbox = _bbox_n(poly)
            xs_abs = [p[0] * W for p in poly]
            ys_abs = [p[1] * H for p in poly]
            m = len(poly)
            area_abs = abs(sum(
                xs_abs[k] * ys_abs[(k + 1) % m] - xs_abs[(k + 1) % m] * ys_abs[k]
                for k in range(m)
            )) / 2
            img_area = W * H
            rel = area_abs / max(1, img_area)
            severity = "high" if rel > 0.05 else ("medium" if rel > 0.005 else "low")
            out.append({
                "defectClass":  cls,
                "confidence":   score,
                "bbox":         list(bbox),
                "maskPolygon":  poly,
                "severity":     severity,
                "source":       source,
            })
    return out


def _connectivity_merge_l3(detections: list, W: int, H: int,
                            gap_eps: float = 0.015) -> list:
    """
    Group L3 ("deep") detections per class using dilated-bbox connectivity,
    union each component's mask polygons, and return the stitched list.

    Parameters
    ----------
    detections : flat list of detection dicts (mixed sources)
    W, H       : full image pixel dimensions
    gap_eps    : normalized gap tolerance (~1.5 % of image — ~15-20 px on a 1024px image)

    Returns
    -------
    New list with the same L1/L2 detections plus merged L3 components.
    """
    # Split: pass through non-deep, process deep
    pass_through = [d for d in detections if d.get("source") != "deep"]
    deep_dets    = [d for d in detections if d.get("source") == "deep"]

    if not deep_dets:
        return detections  # nothing to merge

    # Group by class
    from collections import defaultdict
    by_class: dict = defaultdict(list)
    for idx, d in enumerate(deep_dets):
        by_class[d["defectClass"]].append(idx)

    # Union-Find helpers
    parent = list(range(len(deep_dets)))
    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def _union(a, b):
        pa, pb = _find(a), _find(b)
        if pa != pb:
            parent[pa] = pb

    # Build adjacency within each class using dilated bboxes
    # Dilated bbox: expand each side by gap_eps (normalized)
    def _dilate_bbox(bb):
        return (bb[0] - gap_eps, bb[1] - gap_eps, bb[2] + gap_eps, bb[3] + gap_eps)

    def _bbox_intersects(a, b):
        return a[2] > b[0] and a[0] < b[2] and a[3] > b[1] and a[1] < b[3]

    for cls_idxs in by_class.values():
        dilated = [_dilate_bbox(tuple(deep_dets[i]["bbox"])) for i in cls_idxs]
        for ci in range(len(cls_idxs)):
            for cj in range(ci + 1, len(cls_idxs)):
                if _bbox_intersects(dilated[ci], dilated[cj]):
                    _union(cls_idxs[ci], cls_idxs[cj])

    # Collect components
    from collections import defaultdict as _dd
    comp_map: dict = _dd(list)
    for idx in range(len(deep_dets)):
        comp_map[_find(idx)].append(idx)

    # Raster canvas size for polygon union (independent of image size — normalized coords)
    _CANVAS = 1024

    merged_deep = []
    for root, members in comp_map.items():
        if len(members) == 1:
            merged_deep.append(dict(deep_dets[members[0]]))
            continue

        # Multiple fragments → union via rasterization
        group = [deep_dets[i] for i in members]
        conf  = max(d["confidence"] for d in group)

        # Rasterize all polygons onto a shared canvas
        canvas = np.zeros((_CANVAS, _CANVAS), dtype=np.uint8)
        for d in group:
            pts = np.array([[int(round(p[0] * (_CANVAS - 1))),
                             int(round(p[1] * (_CANVAS - 1)))]
                            for p in d["maskPolygon"]], dtype=np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(canvas, [pts], 1)

        # Small morphological close to bridge the tile-seam gap
        # Kernel ~ gap_eps * CANVAS pixels
        ksize = max(3, int(gap_eps * _CANVAS * 2) | 1)  # odd, at least 3
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        canvas = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, kernel)

        cnts, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            # Fallback: keep largest-confidence fragment
            merged_deep.append(dict(max(group, key=lambda d: d["confidence"])))
            continue

        # Largest contour = the stitched defect
        best_cnt = max(cnts, key=cv2.contourArea)
        ap = cv2.approxPolyDP(best_cnt,
                              0.0012 * cv2.arcLength(best_cnt, True), True
                              ).reshape(-1, 2).astype(float)
        if len(ap) < 3:
            # Fall back: keep highest-conf fragment
            merged_deep.append(dict(max(group, key=lambda d: d["confidence"])))
            continue

        poly_merged = [[round(float(pt[0]) / (_CANVAS - 1), 5),
                        round(float(pt[1]) / (_CANVAS - 1), 5)] for pt in ap]
        bbox_merged = _bbox_n(poly_merged)

        # Severity from merged area
        xs_abs = [p[0] * W for p in poly_merged]
        ys_abs = [p[1] * H for p in poly_merged]
        m = len(poly_merged)
        area_abs = abs(sum(
            xs_abs[k] * ys_abs[(k+1) % m] - xs_abs[(k+1) % m] * ys_abs[k]
            for k in range(m)
        )) / 2
        rel = area_abs / max(1, W * H)
        severity = "high" if rel > 0.05 else ("medium" if rel > 0.005 else "low")

        merged_deep.append({
            "defectClass": group[0]["defectClass"],
            "confidence":  conf,
            "bbox":        list(bbox_merged),
            "maskPolygon": poly_merged,
            "severity":    severity,
            "source":      "deep",
            "_mergedFrom": len(members),  # debug hint, stripped downstream if needed
        })

    return pass_through + merged_deep


@app.post("/infer/stream")
async def infer_stream(
    request: Request,
    file: UploadFile = File(...),
    threshold: float = Form(0.3),
    negatives: int = Form(1),
    enhance: int = Form(0),
):
    """Progressive 3-layer SSE cascade.

    Events (in order):
      layer1        — fast: PRIORITY 8 classes, encode-once, no neg suppression yet
      layer2        — standard: remaining 30 classes + neg suppression, NMM-merged with L1
      layer3_partial — deep/SAHI: one event per active tile (cumulative merged set)
      done          — final merged set + timing summary

    JSON shape per event:
      { event: str, detections: [...], timingMs: {encode, layer1, layer2, layer3, total},
        meta: {totalTiles?, activeTiles?, tileIdx?, tileCoords?} }

    Detection shape:
      { defectClass: str, confidence: float, bbox: [x0,y0,x1,y1],
        maskPolygon: [[x,y],...], severity: "low"|"medium"|"high", source: "fast"|"standard"|"deep" }
    All coords normalised 0-1.

    enhance=1 (or auto-gate: shortest side < 640): run RealESRGAN x2 upscale before L3/SAHI.
    Benchmark win: grout_gap downscale Δ+4, small-capture downscale Δ+11.
    SR runs before L3 (additive deep pass) only, NOT before L1/L2 (too slow for full scan).
    """
    raw = await file.read()

    # ── GPU queue / 503 guard ──────────────────────────────────────────────
    # Checked before entering the generator so we can return a real HTTP 503.
    global _gpu_waiting
    if _gpu_waiting >= _GPU_QUEUE_MAX:
        return JSONResponse({"error": "GPU busy — try again shortly"}, status_code=503)
    _gpu_waiting += 1

    async def _stream():
        global _gpu_waiting
        t_start = time.time()
        timings = {"encode": 0.0, "layer1": 0.0, "layer2": 0.0, "layer3": 0.0, "total": 0.0}

        async with _gpu_lock:
            loop = asyncio.get_event_loop()
            merged = []   # running NMM-merged detection list

            try:
                # ── SETUP ─────────────────────────────────────────────────────────
                im = await loop.run_in_executor(
                    None,
                    lambda: ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
                )
                W, H = im.size

                # ── SR Layer-3 gate: explicit enhance=1 OR auto on short-side < 640 ──
                # Runs SR BEFORE L3/SAHI only (not L1/L2 — too slow for full-image scan).
                # Benchmark: grout_gap downscale +4, capture downscale +11.
                # Auto-gate triggers on genuinely small phone images (< 640 shortest side).
                # Does NOT fire on large clear images (benchmark: clear captures show Δ=0
                # or slight -5 on clear small capture, so auto-gate = short-side < 640 only
                # when NOT already-clear; but since we can't distinguish, we use a stricter
                # auto threshold: shortest_side < 512 to avoid hurting clear small captures).
                _sr_short_side = min(W, H)
                _do_sr = bool(int(enhance)) or (_sr_short_side < 512)
                _sr_applied = False
                _im_for_l3 = im   # default: same as L1/L2 image

                if _do_sr:
                    def _sr_work():
                        sr_out = _sr_upscale(im)   # x2 → native SR size
                        return sr_out
                    _im_for_l3 = await loop.run_in_executor(None, _sr_work)
                    if _im_for_l3 is not im:   # SR actually ran (not passthrough)
                        _sr_applied = True

                # ── CHECK DISCONNECT ──────────────────────────────────────────────
                if await request.is_disconnected():
                    return

                # ── L1: set_image ONCE, decode PRIORITY prompts ───────────────────
                def _l1_work():
                    PROC.confidence_threshold = float(threshold)
                    t_enc0 = time.time()
                    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
                        state = PROC.set_image(im)
                        enc_ms = round((time.time() - t_enc0) * 1000, 1)
                        dets = _decode_prompts_on_state(state, _L1_PRIORITY, W, H, "fast", float(threshold))
                    return state, enc_ms, dets

                state, enc_ms, l1_dets = await loop.run_in_executor(None, _l1_work)
                timings["encode"] = enc_ms
                timings["layer1"] = round((time.time() - t_start) * 1000, 1)

                merged = _nmm_merge(merged, l1_dets)

                yield _make_sse_frame("layer1", {
                    "event": "layer1",
                    "detections": list(merged),
                    "timingMs": dict(timings),
                    "meta": {"classesDecoded": len(_L1_PRIORITY)},
                })

                if await request.is_disconnected():
                    return

                # ── L2: full _scan_pil (= exact /infer_multi logic) ───────────────
                # Run _scan_pil on the full image: ALL classes, neg suppression,
                # NEG_EXEMPT, CLASS_MIN_CONF — identical to /infer_multi.
                # Then flatten its classes dict to a detection list.
                # L1 was just the fast preview; L2 is authoritative and a superset.
                # NO NMM merge with L1 — _scan_pil already handles all classes.

                def _l2_work():
                    classes_l2, neg_bboxes_l2, _sup, _enc, _tot = _scan_pil(
                        im, float(threshold), int(negatives))
                    return classes_l2, neg_bboxes_l2

                classes_l2, neg_bboxes = await loop.run_in_executor(None, _l2_work)

                # L2 is now the authoritative set — no cross-layer NMM
                merged = _flatten_classes_to_dets(classes_l2, "standard", W, H)

                timings["layer2"] = round((time.time() - t_start) * 1000, 1)

                yield _make_sse_frame("layer2", {
                    "event": "layer2",
                    "detections": list(merged),
                    "timingMs": dict(timings),
                    "meta": {
                        "classesDecoded": len(HSE_PROMPTS),
                        "negativesRun": len(HSE_NEGATIVE_PROMPTS) if int(negatives) else 0,
                    },
                })

                if await request.is_disconnected():
                    return

                # ── L3: SAHI — additive deep dets, conservative dedup vs L2 ──────
                # L3 accumulates tile detections in a SEPARATE list (deep_dets).
                # After all tiles: connectivity-merge AMONG deep dets only (cross-tile
                # fragment stitching). Then APPEND to merged, dropping a deep det only
                # if it is a near-duplicate (IoU >= 0.7) of an existing L2 det.
                # L2 (merged) is NEVER collapsed by L3 logic.
                # If SR was applied, tile from the SR image (higher-resolution patches
                # give better fine-detail recall). Remap coords back to original image space.
                _l3_im = _im_for_l3  # SR image (x2 size) if SR ran, else original
                _l3_W, _l3_H = _l3_im.size
                _sr_scale_x = _l3_W / W  # 2.0 if SR ran, 1.0 otherwise
                _sr_scale_y = _l3_H / H
                tiles = _sahi_tiles(_l3_W, _l3_H, tile_size=640, overlap=0.25)
                # Map L2 dets (original coords) to SR space for tile-overlap test
                def _det_sr_space(det):
                    b = det["bbox"]
                    return dict(det, bbox=[b[0], b[1], b[2], b[3]])  # already normalised
                active_tiles = [t for t in tiles if _tile_overlaps_det(t, merged, _l3_W, _l3_H)]
                deep_dets: list = []   # accumulate across all tiles

                for tile_idx, (tx0, ty0, tx1, ty1) in enumerate(active_tiles):
                    if await request.is_disconnected():
                        return

                    def _tile_work(_tx0=tx0, _ty0=ty0, _tx1=tx1, _ty1=ty1):
                        tile_im = _l3_im.crop((_tx0, _ty0, _tx1, _ty1))
                        tw, th = tile_im.size
                        with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
                            tile_state = PROC.set_image(tile_im)
                            tile_dets = _decode_prompts_on_state(
                                tile_state, _L1_PRIORITY, tw, th, "deep", float(threshold))
                        return tile_dets, tw, th

                    tile_dets_local, tw, th = await loop.run_in_executor(None, _tile_work)

                    # remap to full-image coords (SR-space → original-image normalised)
                    # _tile_dets_to_full maps tile-normalised → _l3_W×_l3_H normalised.
                    # If SR ran, _l3_W = 2×W so the returned coords are already in [0,1]
                    # relative to the SR image. We then scale back to original by dividing
                    # by _sr_scale (which is 1.0 if SR was not used → no-op).
                    tile_dets_full = _tile_dets_to_full(
                        tile_dets_local, tx0, ty0, tx1, ty1, _l3_W, _l3_H)
                    if _sr_applied:
                        # rescale normalised coords from SR space → original image space
                        def _rescale_det(d):
                            bx0, by0, bx1, by1 = d["bbox"]
                            nb = [bx0 / _sr_scale_x, by0 / _sr_scale_y,
                                  bx1 / _sr_scale_x, by1 / _sr_scale_y]
                            np_ = [[p[0] / _sr_scale_x, p[1] / _sr_scale_y]
                                   for p in d["maskPolygon"]]
                            return dict(d, bbox=nb, maskPolygon=np_)
                        tile_dets_full = [_rescale_det(d) for d in tile_dets_full]
                    tile_dets_full = _apply_neg_suppression(tile_dets_full, neg_bboxes)

                    # accumulate — do NOT merge into L2 set yet
                    deep_dets.extend(tile_dets_full)

                    # emit partial: combined L2 + deep_dets-so-far (no merging — just union)
                    timings["total"] = round((time.time() - t_start) * 1000, 1)
                    yield _make_sse_frame("layer3_partial", {
                        "event": "layer3_partial",
                        "detections": list(merged) + list(deep_dets),
                        "timingMs": dict(timings),
                        "meta": {
                            "totalTiles": len(tiles),
                            "activeTiles": len(active_tiles),
                            "tileIdx": tile_idx,
                            "tileCoords": [tx0, ty0, tx1, ty1],
                        },
                    })

                timings["layer3"] = round((time.time() - t_start) * 1000, 1)

                # ── L3 POST-PROCESS: connectivity-merge AMONG deep dets only ──────
                # Groups "deep" detections whose dilated bboxes touch into stitched dets.
                # L2 (merged) is passed through _connectivity_merge_l3 untouched
                # (it only touches source=="deep"). After stitching: append deep dets
                # to merged, dropping only high-IoU (>=0.7) duplicates of L2 dets.
                combined_for_stitch = list(merged) + list(deep_dets)
                pre_stitch_count = len(combined_for_stitch)
                stitched = _connectivity_merge_l3(combined_for_stitch, W, H, gap_eps=0.015)
                # _connectivity_merge_l3 passes L2 (non-deep) through; now remove
                # any "deep" det that has IoU >= 0.7 with any L2 det (conservative dedup)
                l2_dets_only = [d for d in stitched if d.get("source") != "deep"]
                deep_stitched = [d for d in stitched if d.get("source") == "deep"]
                additive_deep = []
                for dd in deep_stitched:
                    is_dup = any(
                        _bbox_iou(tuple(dd["bbox"]), tuple(ld["bbox"])) >= 0.7
                        for ld in l2_dets_only
                    )
                    if not is_dup:
                        additive_deep.append(dd)
                merged = l2_dets_only + additive_deep
                stitch_delta = pre_stitch_count - len(merged)  # >0 means fragments fused / dups dropped

                timings["total"] = round((time.time() - t_start) * 1000, 1)

                yield _make_sse_frame("done", {
                    "event": "done",
                    "detections": list(merged),
                    "timingMs": dict(timings),
                    "meta": {
                        "totalTiles": len(tiles),
                        "activeTiles": len(active_tiles),
                        "totalDetections": len(merged),
                        "stitchDelta": stitch_delta,
                        "w": W,
                        "h": H,
                        "srApplied": _sr_applied,
                        "srScale": 2 if _sr_applied else 1,
                    },
                })

            finally:
                torch.cuda.empty_cache()

        # always decrement the queue counter regardless of lock path
        _gpu_waiting -= 1

    if _HAS_SSE:
        return EventSourceResponse(_stream())
    else:
        # Manual SSE fallback via StreamingResponse
        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
