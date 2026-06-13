#!/usr/bin/env python3
"""
ConDemo SAM3 local segmentation service (FastAPI, :8012).
FINE-TUNED crack/scratch model via the NATIVE facebookresearch/sam3 API.

Replaces the previous stock facebook/sam3 (HF transformers) server. The FT checkpoint was
trained on the crack/scratch domain (val bbox AP 0.42); it loads in the native model's own
module layout, NOT the HF Sam3Model layout. Stock fallback: sam3_server.stock_backup.py.

  POST /infer  multipart: file=<image>, prompt="crack"|"scratch" (default crack), threshold=0.35
               -> { source, prompt, count, masks:[[[x,y normalized],...]], scores, inferenceMs, w, h }
  GET  /health -> { status, device, model, ckpt }

Run (systemd condemo-sam3.service): venv-sam3 uvicorn sam3_server:app --host 0.0.0.0 --port 8012
"""
import os
os.environ.setdefault("HF_HOME", "/mnt/c/Users/feras/.cache/huggingface")
import asyncio, io, json, sys, time, warnings
from datetime import datetime
warnings.filterwarnings("ignore")
import numpy as np, torch, cv2
from PIL import Image, ImageDraw, ImageOps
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

# ── Image-hash DETECTION CACHE (SQLite, 2026-06-09) ───────────────────────────
# The INSPECT page calls SAM3 (/infer_multi for single-pass image/frame scans,
# /infer/stream for the SSE cascade). Without a cache the same re-uploaded image is
# re-detected every time → inconsistent results + wasted GPU. This keyed cache returns
# the SAME SAVED detections instantly on a repeat upload.
#
#   key = sha256(image_bytes) + ":" + domain + ":" + threshold + ":" + MODEL_VERSION
#         (+ output-affecting flags appended via `extra` so a cached result is NEVER
#          returned for a different effective config — e.g. negatives / enhance /
#          fast-only / deep-drop. Still transparent: identical result shape.)
#   HIT  -> return the saved result immediately (skip all inference / the whole cascade).
#   MISS -> run detection as normal, then STORE the final result_json.
#
# MODEL_VERSION (env) is part of the key so bumping it auto-invalidates the whole cache
# when the model / params change. Every DB touch is wrapped — a cache failure NEVER
# breaks inference (falls back to a normal detection run).
import sqlite3, hashlib
MODEL_VERSION = os.environ.get("MODEL_VERSION", "v1")
_CACHE_DB = os.environ.get("SAM3_CACHE_DB", "/home/feras/sam3_detection_cache.db")
_CACHE_ENABLED = os.environ.get("SAM3_CACHE", "1") != "0"
# Sprint 2026-06-13: TTL + LRU prune config (env-tunable, in-place migration safe).
# TTL: drop entries older than this many days. LRU: cap total row count, evict least-recently-accessed.
_CACHE_TTL_DAYS: float = float(os.environ.get("SAM3_CACHE_TTL_DAYS", "14"))
_CACHE_MAX_ENTRIES: int = int(os.environ.get("SAM3_CACHE_MAX_ENTRIES", "10000"))
_CACHE_PRUNE_EVERY: int = int(os.environ.get("SAM3_CACHE_PRUNE_EVERY", "100"))   # prune every Nth _cache_put
_cache_put_count: int = 0   # monotonic counter for opportunistic prune-on-write

def _cache_init():
    if not _CACHE_ENABLED:
        return
    try:
        con = sqlite3.connect(_CACHE_DB, timeout=5)
        con.execute(
            "CREATE TABLE IF NOT EXISTS detection_cache ("
            "cache_key TEXT PRIMARY KEY, result_json TEXT, created_at TEXT)"
        )
        # In-place migration: add the REAL `created_at` (per spec) + `last_accessed` columns.
        # The legacy `created_at TEXT` is kept (existing 913 entries are valid); SQLite string
        # comparison on ISO-8601 is monotonic, so TTL via `created_at < ?` still works. The new
        # REAL `last_accessed` carries the LRU timestamp. ALTER ADD COLUMN is a no-op on
        # second-and-later runs ("duplicate column" is caught and ignored).
        for _alter in (
            "ALTER TABLE detection_cache ADD COLUMN created_at REAL",
            "ALTER TABLE detection_cache ADD COLUMN last_accessed REAL",
        ):
            try:
                con.execute(_alter)
            except Exception as _e:
                # "duplicate column name: created_at" / "duplicate column name: last_accessed" — expected
                if "duplicate column" not in str(_e).lower():
                    print(f"[cache] ALTER warn: {str(_e)[:80]}", flush=True)
        con.commit(); con.close()
    except Exception as e:
        print(f"[cache] init failed ({e!s:.120}) — caching disabled this run", flush=True)

def _cache_key(image_bytes: bytes, domain: str, threshold, extra: str = "") -> str:
    """sha256(image_bytes):domain:threshold:MODEL_VERSION[:extra]. extra carries the
    extra output-affecting flags (negatives / enhance / toggle-state) so identical
    bytes under a different effective config don't collide."""
    h = hashlib.sha256(image_bytes).hexdigest()
    base = f"{h}:{domain}:{threshold}:{MODEL_VERSION}"
    # Fold the FAST-SAM3 flag in so the batched and serial decode paths NEVER cross-serve
    # a cached result (they can differ slightly in mask geometry / det count).
    extra = f"{extra}:fast{int(SAM3_FAST)}" if extra else f"fast{int(SAM3_FAST)}"
    return f"{base}:{extra}"

def _cache_get(key: str):
    """Return the stored result dict, or None on miss / any DB error. Updates `last_accessed`
    on hit for LRU tracking (best-effort; a write failure does not break the read)."""
    if not _CACHE_ENABLED:
        return None
    try:
        con = sqlite3.connect(_CACHE_DB, timeout=5)
        row = con.execute(
            "SELECT result_json FROM detection_cache WHERE cache_key=?", (key,)
        ).fetchone()
        if row:
            # LRU bump — fire-and-forget; never raise out of this path
            try:
                con.execute(
                    "UPDATE detection_cache SET last_accessed=? WHERE cache_key=?",
                    (time.time(), key),
                )
                con.commit()
            except Exception as _ue:
                print(f"[cache] last_accessed update skipped: {str(_ue)[:80]}", flush=True)
        con.close()
        if row:
            return json.loads(row[0])
    except Exception as e:
        print(f"[cache] get failed ({e!s:.120}) — falling back to inference", flush=True)
    return None

def _cache_put(key: str, result: dict):
    """Store result_json for key. Swallows all errors (never breaks a response).
    Sprint 2026-06-13: also writes `last_accessed` (epoch seconds, REAL) and opportunistically
    runs `_cache_prune()` every `_CACHE_PRUNE_EVERY` puts to keep the table bounded."""
    global _cache_put_count
    if not _CACHE_ENABLED:
        return
    try:
        con = sqlite3.connect(_CACHE_DB, timeout=5)
        _now = time.time()
        con.execute(
            "INSERT OR REPLACE INTO detection_cache "
            "(cache_key, result_json, created_at, last_accessed) "
            "VALUES (?,?,?,?)",
            (key, json.dumps(result, separators=(",", ":")), time.strftime("%Y-%m-%dT%H:%M:%S"), _now),
        )
        con.commit(); con.close()
    except Exception as e:
        print(f"[cache] put failed ({e!s:.120}) — result not cached", flush=True)
        return
    # Opportunistic prune on every Nth put. Counter is monotonic and the prune is best-effort
    # (swallows its own errors so it can never break the write path).
    _cache_put_count += 1
    if _CACHE_PRUNE_EVERY > 0 and (_cache_put_count % _CACHE_PRUNE_EVERY) == 0:
        _cache_prune()

def _cache_prune() -> dict:
    """TTL + LRU prune. Deletes (a) entries older than `_CACHE_TTL_DAYS`, AND (b) the least-
    recently-accessed rows above `_CACHE_MAX_ENTRIES` cap. Both happen in one DELETE so the
    table ends up with ≤ MAX rows and no row older than TTL. Returns a tiny stats dict
    ({deleted, remaining, ttlDays, maxEntries}) for the /cache/stats endpoint.

    Best-effort: any DB error is logged, never raised (cache must not break inference)."""
    if not _CACHE_ENABLED:
        return {"deleted": -1, "remaining": -1, "ttlDays": _CACHE_TTL_DAYS, "maxEntries": _CACHE_MAX_ENTRIES}
    try:
        con = sqlite3.connect(_CACHE_DB, timeout=5)
        # ISO-8601 string cutoff — the legacy `created_at TEXT` column stores "%Y-%m-%dT%H:%M:%S"
        # which sorts lexicographically the same as chronologically, so a string compare is
        # correct for TTL. The new REAL `created_at` (per spec) is best-effort: if present it's
        # the same time, and SQLite will use the first matching column.
        _cutoff_iso = time.strftime(
            "%Y-%m-%dT%H:%M:%S",
            time.gmtime(time.time() - _CACHE_TTL_DAYS * 86400.0),
        )
        # Subquery cap = MAX(0, COUNT(*) - maxEntries) → drop the oldest-by-LRU rows first
        _cap = max(0, _CACHE_MAX_ENTRIES)
        con.execute(
            "DELETE FROM detection_cache WHERE "
            "created_at < ? "
            "OR rowid IN (SELECT rowid FROM detection_cache "
            "             ORDER BY COALESCE(last_accessed, 0) ASC "
            "             LIMIT (SELECT MAX(0, COUNT(*) - ?) FROM detection_cache))",
            (_cutoff_iso, _cap),
        )
        con.commit()
        _remaining = con.execute("SELECT COUNT(*) FROM detection_cache").fetchone()[0]
        con.close()
        return {"deleted": "n/a", "remaining": int(_remaining),
                "ttlDays": _CACHE_TTL_DAYS, "maxEntries": _CACHE_MAX_ENTRIES}
    except Exception as e:
        print(f"[cache] prune failed ({e!s:.120}) — table unchanged", flush=True)
        return {"deleted": -1, "remaining": -1, "ttlDays": _CACHE_TTL_DAYS, "maxEntries": _CACHE_MAX_ENTRIES}

def _cache_count() -> int:
    if not _CACHE_ENABLED:
        return -1
    try:
        con = sqlite3.connect(_CACHE_DB, timeout=5)
        n = con.execute("SELECT COUNT(*) FROM detection_cache").fetchone()[0]
        con.close()
        return int(n)
    except Exception:
        return -1

_cache_init()

# ── FEEDBACK MEMORY (2026-06-12, user: "not real fine-tuning but kind of learning") ──
# Human-in-the-loop retrieval memory: the inspect UI lets the user mark a detection
# ✕ false-positive / ✓ correct, or draw a box for a MISSED defect. Each mark stores
# the region crop + SigLIP-2 embeddings (region + whole image) in sqlite. At scan
# time the final detection set consults this library:
#   - a det whose region embedding is ≥ FB_FP_SIM cosine to a same-class FP exemplar
#     (and not closer to a same-class CORRECT exemplar) is SUPPRESSED;
#   - if the whole image matches a MISSED exemplar (≥ FB_MISS_SIM, or exact sha),
#     and that class isn't already detected there, the stored region is re-grounded
#     via crop decode and added back (source "memory").
# SAM3 stays frozen — this is the Roboflow-style data-engine loop; the stored crops
# double as a labeled dataset for future specialist fine-tunes.
_FB_DB        = "/home/feras/sam3_feedback.db"
_FB_FP_SIM    = float(os.environ.get("FB_FP_SIM", "0.88"))
_FB_MISS_SIM  = float(os.environ.get("FB_MISS_SIM", "0.90"))
_FB_MARGIN    = float(os.environ.get("FB_CORRECT_MARGIN", "0.02"))
_FB_EMB_MODEL = os.environ.get("FB_EMB_MODEL", "google/siglip2-base-patch16-256")
_FB_ON        = os.environ.get("FEEDBACK_MEMORY", "1") == "1"


def _fb_init():
    try:
        con = sqlite3.connect(_FB_DB, timeout=10)
        con.execute("""CREATE TABLE IF NOT EXISTS feedback(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT, verdict TEXT, domain TEXT, defect_class TEXT,
            bbox TEXT, mask_polygon TEXT, conf REAL, source TEXT,
            image_sha TEXT, img_w INT, img_h INT,
            thumb BLOB, emb BLOB, emb_global BLOB, hint TEXT)""")
        con.execute("CREATE INDEX IF NOT EXISTS idx_fb_dom ON feedback(domain, verdict)")
        con.commit(); con.close()
    except Exception as e:
        print("[feedback] db init failed:", str(e)[:100], flush=True)


def _fb_gen() -> str:
    """Monotonic feedback generation marker — folded into the detection-cache key so
    any feedback write/delete auto-invalidates cached scans (else a cached set would
    replay a det the user just marked FP)."""
    try:
        con = sqlite3.connect(_FB_DB, timeout=5)
        r = con.execute("SELECT IFNULL(MAX(id),0), COUNT(*) FROM feedback").fetchone()
        con.close()
        return f"{r[0]}-{r[1]}"
    except Exception:
        return "0-0"


def _fb_count() -> int:
    try:
        con = sqlite3.connect(_FB_DB, timeout=5)
        n = con.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        con.close()
        return int(n)
    except Exception:
        return -1


_fb_init()

sys.path.insert(0, "/mnt/d/Apps/ViewKeeper/synthetic-images/sam3")
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

CKPT = "/mnt/d/Apps/ViewKeeper/synthetic-images/sam3/runs/crack_scratch_ft_DEPRECATED_2026-06-13/checkpoints/checkpoint.pt"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_THR = 0.35  # cracks detected ~0.3-0.6 by this FT model

# Default = STOCK facebook/sam3. Sweep (2026-06-06) showed stock+prompts beats the fine-tune:
# crack recall 100% (FT 80%), scratch 85% via the "thin scratch" prompt (FT 88% — ~tie). Stock
# also avoids the FT's crack regression. Set SAM3_USE_FT=1 to load the fine-tuned ckpt instead.
#
# ENABLE-USE_FT POLICY (2026-06-13 sprint): FT=1 only if scratch recall on real val > 0.85,
# otherwise stock. Stock wins on crack in every measured sweep. The runs dir has been renamed
# to crack_scratch_ft_DEPRECATED_2026-06-13 (see DEPRECATED.txt inside) to mark it non-active.
USE_FT = os.environ.get("SAM3_USE_FT", "0") == "1"
# FAST-SAM3 — native prompt-BATCHED decode (Method-B). Default OFF: restarting the service
# deploys this file with ZERO behavior change. Flip SAM3_FAST=1 (+ optional SAM3_FAST_VERIFY=1
# / SAM3_FAST_CHUNK=N) to enable. Folded into _cache_key so fast/serial never cross-serve.
SAM3_FAST = os.environ.get("SAM3_FAST", "0") == "1"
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
# Sprint 2026-06-13: explicit SAM3 mode announcement so operators see at-a-glance which model is live.
# FT runs dir was renamed to *_DEPRECATED_2026-06-13 (see DEPRECATED.txt) — do not enable USE_FT=1
# unless the in-code FT policy above is satisfied (scratch recall on real val > 0.85).
if USE_FT:
    print(f"SAM3 mode: FT (USE_FT=1) loading from {CKPT}", flush=True)
else:
    print(f"SAM3 mode: stock (USE_FT=0) | FT available at {CKPT} (set USE_FT=1 to use)", flush=True)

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


@app.on_event("startup")
async def _on_startup():
    """Sprint 2026-06-13: run a one-shot TTL+LRU prune at boot so the cache DB never carries
    years-old dets into a new MODEL_VERSION cycle. Best-effort: any failure is logged, never
    raised (a failed prune must not block the service from coming up)."""
    try:
        _stats = _cache_prune()
        print(f"[cache] startup prune done: remaining={_stats.get('remaining')} "
              f"ttlDays={_stats.get('ttlDays')} maxEntries={_stats.get('maxEntries')}",
              flush=True)
    except Exception as e:
        print(f"[cache] startup prune failed: {str(e)[:120]}", flush=True)


# ── cv-key guard (2026-06-10): the server is now PUBLIC via the Cloudflare tunnel
# (sam3.firashome.uk) for the Vercel demo. Tunnel traffic carries Cf-* headers —
# require X-Cv-Key on those requests; direct localhost (dev) flows untouched.
_CV_API_KEY = os.environ.get("CV_API_KEY", "")

@app.middleware("http")
async def _cv_key_guard(request, call_next):
    if _CV_API_KEY and "cf-connecting-ip" in request.headers:
        if request.url.path != "/health" and request.headers.get("x-cv-key") != _CV_API_KEY:
            from starlette.responses import JSONResponse as _JR
            return _JR({"error": "unauthorized"}, status_code=401)
    return await call_next(request)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "busy": _gpu_lock.locked(),
        "gpuWaiting": _gpu_waiting,    # sprint 2026-06-13: queue depth for external monitors
        "device": DEV,
        "model": MODEL_NAME,
        "ckpt": CKPT if USE_FT else "stock-hf",
        "domains": list(_DOMAINS.keys()),
        "cache": {
            "enabled": _CACHE_ENABLED,
            "db": _CACHE_DB,
            "modelVersion": MODEL_VERSION,
            "entries": _cache_count(),
        },
    }


@app.get("/cache/stats")
def cache_stats():
    """Sprint 2026-06-13: cache introspection for ops dashboards. Reports current row count,
    age of the oldest entry (seconds since the ISO `created_at`), and what the row count
    WOULD be if `_cache_prune()` ran right now (the same prune that fires on startup + every
    100th put). Use this to monitor whether the cache is growing past the LRU cap or holding
    onto stale entries past the TTL — both trigger the same DELETE in `_cache_prune()`."""
    out = {
        "enabled": _CACHE_ENABLED,
        "db": _CACHE_DB,
        "modelVersion": MODEL_VERSION,
        "ttlDays": _CACHE_TTL_DAYS,
        "maxEntries": _CACHE_MAX_ENTRIES,
        "pruneEveryPuts": _CACHE_PRUNE_EVERY,
        "putsSinceLastPrune": _cache_put_count % max(1, _CACHE_PRUNE_EVERY),
        "entries": -1,
        "oldestEntryAge": None,
        "newestEntryAge": None,
        "entriesAfterPrune": -1,
    }
    if not _CACHE_ENABLED:
        return out
    try:
        con = sqlite3.connect(_CACHE_DB, timeout=5)
        out["entries"] = int(con.execute("SELECT COUNT(*) FROM detection_cache").fetchone()[0])
        _oldest = con.execute(
            "SELECT MIN(created_at) FROM detection_cache WHERE created_at IS NOT NULL"
        ).fetchone()[0]
        _newest = con.execute(
            "SELECT MAX(created_at) FROM detection_cache WHERE created_at IS NOT NULL"
        ).fetchone()[0]
        con.close()
        # `created_at` may be the legacy TEXT ISO timestamp or the new REAL epoch — handle both.
        # ISO-8601 strings sort lexicographically (the TTL prune uses this), but they don't
        # coerce to a float. Parse the ISO form in Python when the float cast fails.
        def _to_epoch(v):
            if v is None: return None
            try: return float(v)
            except (TypeError, ValueError):
                try: return datetime.fromisoformat(v).timestamp()
                except (TypeError, ValueError): return None
        _o = _to_epoch(_oldest)
        if _o is not None:
            out["oldestEntryAge"] = round(max(0.0, time.time() - _o), 1)
        _n = _to_epoch(_newest)
        if _n is not None:
            out["newestEntryAge"] = round(max(0.0, time.time() - _n), 1)
        # Compute the post-prune count WITHOUT actually running the prune (so the endpoint
        # is a read-only monitor). Mirrors the SQL in `_cache_prune()` exactly.
        try:
            con = sqlite3.connect(_CACHE_DB, timeout=5)
            _cutoff_iso = time.strftime(
                "%Y-%m-%dT%H:%M:%S",
                time.gmtime(time.time() - _CACHE_TTL_DAYS * 86400.0),
            )
            _cap = max(0, _CACHE_MAX_ENTRIES)
            _after = con.execute(
                "SELECT COUNT(*) FROM detection_cache WHERE "
                "NOT (created_at < ?) "
                "AND rowid NOT IN (SELECT rowid FROM detection_cache "
                "                  ORDER BY COALESCE(last_accessed, 0) ASC "
                "                  LIMIT (SELECT MAX(0, COUNT(*) - ?) FROM detection_cache))",
                (_cutoff_iso, _cap),
            ).fetchone()[0]
            con.close()
            out["entriesAfterPrune"] = int(_after)
        except Exception as e:
            out["entriesAfterPrune"] = -1
            print(f"[cache] /cache/stats post-prune count failed: {str(e)[:80]}", flush=True)
    except Exception as e:
        print(f"[cache] /cache/stats failed: {str(e)[:80]}", flush=True)
    return out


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
        "source": "sam3-ft-local", "prompt": prompt, "count": len(polys),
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


# ── Crack cross-fire tamer (2026-06-09) ───────────────────────────────────────
# The literal "crack" prompt is greedy: it fires 26–80× on non-crack images
# (spalling, efflorescence, grout, wall_hole …) and buries the true class with FPs.
# Class-aware suppression: a "crack" detection is dropped when a DIFFERENT-class
# detection that is HIGHER-confidence BY A MARGIN overlaps it (bbox IoU >= IoU thr) —
# e.g. 0.9 spalling beats a 0.4 crack on the same region.
#
# SAFETY — do NOT hurt real cracks (task hard requirement):
#   * a crack scoring >= _CRACK_TRUST_CONF is a genuine detection and is NEVER tamed
#     (on crack.png the true crack scores 0.65 while a paint_drip FP scores 0.86 and
#      overlaps it — without this floor, taming would delete the real crack).
#   * the dominating class must beat the crack by >= _CRACK_DOMINATE_MARGIN, so a
#     barely-higher look-alike cannot evict a crack.
# Net: only the weak (< trust) greedy crack fires that a clearly-stronger other class
# sits on get removed — exactly the FPs that bury the true class on non-crack images.
# Operates on a FLAT detection list (each dict has defectClass/confidence/bbox).
CRACK_DOMINATE_IOU      = 0.5
_CRACK_TRUST_CONF       = float(os.environ.get("CRACK_TRUST_CONF", "0.55"))
_CRACK_DOMINATE_MARGIN  = float(os.environ.get("CRACK_DOMINATE_MARGIN", "0.15"))

# ── Cross-class region dedup (2026-06-09) ─────────────────────────────────────
# Per-class NMS leaves the SAME physical region reported under several different
# class labels (e.g. one spot fires as crack + spalling + efflorescence). After all
# the per-class assembly (NEG_EXEMPT / CLASS_MIN_CONF / crack-taming) we run ONE
# cross-class NMS pass: sort every surviving det by confidence desc, greedily keep
# the highest, and DROP any lower-confidence det — REGARDLESS of class — whose IoU
# with an already-kept det >= CROSS_CLASS_NMS_IOU. The IoU is deliberately HIGH
# (0.70) so genuinely-distinct overlapping defects (a crack AND spalling sharing an
# area) are preserved — only near-identical region duplicates collapse to one.
# Domain-agnostic: applied identically to BOTH defect + HSE. Reversible via env.
CROSS_CLASS_NMS      = os.environ.get("CROSS_CLASS_NMS", "1") == "1"
CROSS_CLASS_NMS_IOU  = float(os.environ.get("CROSS_CLASS_NMS_IOU", "0.70"))
# Structural classes outrank cosmetic look-alikes in the cross-class collapse —
# a cosmetic det on the same spot must beat them by this margin to win.
CROSS_CLASS_STRUCT_BONUS = float(os.environ.get("CROSS_CLASS_STRUCT_BONUS", "0.25"))
_STRUCTURAL_CLASSES = {
    # Deliberately TIGHT: only the crack family + load-bearing damage. A broader set
    # backfired in testing — wall_hole (+bonus @0.77) evicted the semantically-correct
    # caulk_defect @0.92 on a sealant joint. Keep the bonus for classes that are
    # unambiguously more important than any cosmetic look-alike.
    "crack", "tile_crack", "spalling", "exposed_rebar", "corrosion", "damp_seepage",
}

# ── HSE cross-class priority (2026-06-10) ─────────────────────────────────────
# Same mechanism as the defect structural-bonus, but for HSE. Defect + HSE class
# names never collide, so adding HSE names to the SAME bonus check is safe and keeps
# _cross_class_nms domain-agnostic. WHY this is needed:
#   PPE-derived violations (no_hard_hat, no_hi_vis_vest, …) are emitted AT THE PERSON
#   BBOX. A fallen worker, a smoker, a phone user etc. ARE persons, so the generic PPE
#   violation fires on the SAME bbox and (being higher-conf) EVICTS the safety-critical
#   class in the cross-class collapse — e.g. no_hard_hat@0.957 deleted fallen_worker@0.93
#   on fallen_worker.png (verified). A real safety event must outrank a generic one.
# HSE_PRIORITY_BONUS lifts genuine safety violations above generic scene/PPE classes.
HSE_PRIORITY_BONUS = float(os.environ.get("HSE_PRIORITY_BONUS", "0.30"))
_HSE_PRIORITY_CLASSES = {
    # Life-safety events — must never be evicted by a co-located PPE/scene class.
    "fallen_worker", "fire", "smoke", "exposed_wiring", "open_excavation",
    "blocked_exit", "smoking", "phone_use", "ptw_violation",
}
# PPE-violation classes are all emitted at the SAME person bbox, so a worker missing
# BOTH a hat and a vest yields two fully-overlapping dets. Cross-class NMS must NOT
# collapse one PPE violation into another — they are DISTINCT, co-valid violations on
# one person. Suppression between two PPE-violation classes is disabled below.
_HSE_PPE_VIOLATION_CLASSES = {
    "no_hard_hat", "no_hi_vis_vest", "no_safety_gloves",
    "no_eye_protection", "no_face_mask", "no_harness_at_height",
}

# ── Floor spatial prior (2026-06-09, VIDEO walkthroughs only) ─────────────────
# floor_* classes cross-fire on WALL corners/edges in walkthrough footage. In a
# walkthrough the horizon sits roughly mid-frame, so a floor_{scratch,gap} det
# whose bbox center lies in the TOP part of the frame is almost certainly a wall
# → require a much higher confidence there. Applied ONLY via /analyze_video
# (cfg flag) — NEVER to still photos, where a deliberate close-up of a floor
# legitimately fills the whole frame. Env: FLOOR_PRIOR=0 disables.
FLOOR_PRIOR          = os.environ.get("FLOOR_PRIOR", "1") == "1"
FLOOR_TOP_FRAC       = float(os.environ.get("FLOOR_TOP_FRAC", "0.45"))      # "top" = center-y above this
FLOOR_TOP_MIN_CONF   = float(os.environ.get("FLOOR_TOP_MIN_CONF", "0.80"))  # conf needed up there
_FLOOR_PRIOR_CLASSES = {"floor_scratch", "floor_gap"}


def _floor_prior_classes(classes: dict) -> dict:
    """Drop floor_* dets centered in the top of the frame unless very confident.
    Operates on a _scan_pil classes dict; polygons are normalized 0..1 (y=0 top)."""
    if not FLOOR_PRIOR:
        return classes
    for cls in _FLOOR_PRIOR_CLASSES:
        v = classes.get(cls)
        if not v or not v.get("masks"):
            continue
        keep_m, keep_s = [], []
        for poly, sco in zip(v.get("masks", []), v.get("scores", [])):
            bb = _bbox_n(poly)
            cy = (bb[1] + bb[3]) / 2.0
            if cy < FLOOR_TOP_FRAC and float(sco) < FLOOR_TOP_MIN_CONF:
                continue  # floor class up on a wall, not confident enough — drop
            keep_m.append(poly); keep_s.append(sco)
        if len(keep_m) != len(v.get("masks", [])):
            classes[cls] = dict(v, masks=keep_m, scores=keep_s, count=len(keep_m))
    return classes


def _cross_class_nms(dets: list, iou_thr: float = None) -> tuple:
    """Cross-class NMS on a FLAT detection list (any domain).

    Collapses near-identical overlapping regions that survived PER-CLASS NMS under
    DIFFERENT class labels into the single highest-confidence detection, so one
    physical object is not reported many times.

    Greedy: sort by confidence desc; keep the top det; drop any remaining det
    (REGARDLESS of class) whose bbox IoU with an already-kept det >= iou_thr.
    Uses the established _bbox_iou helper (no mask-IoU helper exists in this file;
    bbox IoU is what _nmm_merge / crack-tame / L3 dedup all use → consistent).

    Returns (kept_list, n_dropped). Original det order among survivors is preserved
    (we re-emit in the input order, not confidence order, so the wire output keeps
    its existing layering). Off (no-op) when CROSS_CLASS_NMS is disabled.
    """
    if iou_thr is None:
        iou_thr = CROSS_CLASS_NMS_IOU
    if not CROSS_CLASS_NMS or len(dets) < 2:
        return dets, 0
    # Highest confidence first — with a STRUCTURAL priority bonus: when a real
    # structural defect (crack/spalling/rebar/…) and a cosmetic look-alike
    # (paint_drip/overspray/scuff) fire on the same spot, the structural one
    # should win unless the cosmetic is MUCH more confident (> bonus margin).
    # Without this, a paint_drip FP @0.86 evicts a genuine crack @0.66.
    def _prio(i):
        c = dets[i].get("defectClass")
        b = 0.0
        if c in _STRUCTURAL_CLASSES:
            b += CROSS_CLASS_STRUCT_BONUS            # defect: structural > cosmetic
        if c in _HSE_PRIORITY_CLASSES:
            b += HSE_PRIORITY_BONUS                  # HSE: safety event > generic scene/PPE
        return b
    order = sorted(
        range(len(dets)),
        key=lambda i: (
            float(dets[i].get("confidence", 0.0)) + _prio(i),
            (lambda b: (b[2] - b[0]) * (b[3] - b[1]))(tuple(dets[i]["bbox"])),
        ),
        reverse=True,
    )
    kept_idx, kept_boxes = [], []
    for i in order:
        bb = tuple(dets[i]["bbox"])
        ci = dets[i].get("defectClass")
        dup = False
        for ki, kb in zip(kept_idx, kept_boxes):
            if _bbox_iou(bb, kb) >= iou_thr:
                # PPE violations are PERSON-ANCHORED findings — they inherently overlap
                # the person and anything else detected on/near that person. They must
                # never be evicted by a different class (2026-06-10: the welder's
                # ptw_violation@0.97+bonus was eating his no_face_mask/no_eye dets),
                # and never evict others. Same-class PPE duplicates still collapse.
                ck = dets[ki].get("defectClass")
                if (ci in _HSE_PPE_VIOLATION_CLASSES or ck in _HSE_PPE_VIOLATION_CLASSES) and ci != ck:
                    continue
                dup = True
                break
        if dup:
            continue
        kept_idx.append(i); kept_boxes.append(bb)
    if len(kept_idx) == len(dets):
        return dets, 0
    keep = set(kept_idx)
    kept = [d for k, d in enumerate(dets) if k in keep]   # preserve input order
    return kept, len(dets) - len(kept)


def _cross_class_nms_classes(classes: dict, iou_thr: float = None) -> dict:
    """Apply cross-class NMS to a _scan_pil classes dict (used by /infer_multi).

    Flattens classes → flat dets (tagging each with its source class + polygon),
    runs _cross_class_nms, then rebuilds each class's masks/scores from the
    survivors. Internal _ppe_* presence keys (HSE pre-derivation) are left ALONE so
    PPE geometry derivation downstream is unaffected. Domain-agnostic."""
    if not CROSS_CLASS_NMS:
        return classes
    if iou_thr is None:
        iou_thr = CROSS_CLASS_NMS_IOU
    # Only dedup real output classes; never touch _ppe_* scaffolding.
    real = {c: v for c, v in classes.items() if not c.startswith("_ppe_")}
    flat = []
    for cls, v in real.items():
        for poly, sco in zip(v.get("masks", []), v.get("scores", [])):
            flat.append({"defectClass": cls, "confidence": sco,
                         "bbox": _bbox_n(poly), "_poly": poly})
    if len(flat) < 2:
        return classes
    kept, dropped = _cross_class_nms(flat, iou_thr)
    if not dropped:
        return classes
    rebuilt: dict = {c: {"masks": [], "scores": []} for c in real}
    for d in kept:
        rebuilt[d["defectClass"]]["masks"].append(d["_poly"])
        rebuilt[d["defectClass"]]["scores"].append(d["confidence"])
    for cls, v in real.items():
        m = rebuilt[cls]["masks"]; s = rebuilt[cls]["scores"]
        classes[cls] = dict(v, masks=m, scores=s, count=len(m))
    return classes


# ── Same-class containment collapse (2026-06-12) ──────────────────────────────
# WHY: SAM3 PCS returns ALL instances per concept prompt, and every class runs an
# ENSEMBLE of prompt phrasings. For thin elongated defects (crack/scratch/grout)
# one phrasing often returns the FULL defect while another returns SUB-SEGMENTS of
# the same physical defect as separate instances. bbox-IoU NMS can NEVER catch
# these: a fully-contained fragment of a thin diagonal crack scores IoU≈0.1-0.4
# against the full det (incident 2026-06-12: brick-wall crack listed 2-3x in the
# inspect UI; fragment bbox IoU 0.37 < CROSS_CLASS_NMS_IOU 0.45). Standard fix is
# same-label containment suppression (e.g. CAD-Prompted SAM3, arXiv 2602.20551).
# Done at MASK level: rasterize polygons at low res + 1px dilate; if
# inter/min_area >= _COLLAPSE_IOM the two dets are the same physical defect →
# keep the LARGER mask (full extent), lift its confidence to the group max.
# Mask-level IoM is safe across domains: two DISTINCT instances (two people, two
# hats, two separate cracks) never share >=55% of the smaller mask's pixels.
_COLLAPSE_IOM = float(os.environ.get("SAME_CLASS_COLLAPSE_IOM", "0.55"))
_COLLAPSE_RES = 256
_COLLAPSE_ON  = os.environ.get("SAME_CLASS_COLLAPSE", "1") == "1"


def _poly_raster(poly, res: int = _COLLAPSE_RES):
    """Rasterize a normalised [[x,y],…] polygon to a res×res bool mask.
    1px dilate so near-coincident thin outlines still intersect. None if degenerate."""
    if not poly or len(poly) < 3:
        return None
    try:
        im = Image.new("1", (res, res), 0)
        ImageDraw.Draw(im).polygon(
            [(min(res - 1.0, max(0.0, float(p[0]) * (res - 1))),
              min(res - 1.0, max(0.0, float(p[1]) * (res - 1)))) for p in poly],
            fill=1, outline=1)
        m = np.asarray(im, dtype=np.uint8)
        return cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    except Exception:
        return None


def _same_class_collapse(dets: list, iom_thr: float = None) -> list:
    """Collapse SAME-class detections whose masks are mostly contained in a larger
    same-class mask (prompt-ensemble fragments of one physical defect).
    Keeps the larger-mask det, lifts its confidence to the max of the absorbed
    group. Preserves input order. Pure CPU (PIL+numpy), ~ms for typical counts."""
    if not _COLLAPSE_ON or len(dets) < 2:
        return dets
    if iom_thr is None:
        iom_thr = _COLLAPSE_IOM
    rasters = [_poly_raster(d.get("maskPolygon")) for d in dets]
    areas = []
    for d, r in zip(dets, rasters):
        if r is not None:
            areas.append(int(r.sum()))
        else:  # mask-less det → bbox-area fallback (same res scale)
            x0, y0, x1, y1 = d["bbox"]
            areas.append(max(1, int((x1 - x0) * (y1 - y0) * _COLLAPSE_RES * _COLLAPSE_RES)))
    absorbed = [False] * len(dets)
    conf = [float(d.get("confidence", 0.0)) for d in dets]
    by_cls: dict = {}
    for i, d in enumerate(dets):
        by_cls.setdefault(d.get("defectClass"), []).append(i)
    for idxs in by_cls.values():
        if len(idxs) < 2:
            continue
        idxs = sorted(idxs, key=lambda i: -areas[i])  # big absorbs small
        for pos, i in enumerate(idxs):
            if absorbed[i]:
                continue
            bi = dets[i]["bbox"]
            for j in idxs[pos + 1:]:
                if absorbed[j]:
                    continue
                bj = dets[j]["bbox"]
                if min(bi[2], bj[2]) <= max(bi[0], bj[0]) or min(bi[3], bj[3]) <= max(bi[1], bj[1]):
                    continue  # bboxes disjoint → masks disjoint
                ri, rj = rasters[i], rasters[j]
                if ri is not None and rj is not None:
                    inter = int(np.logical_and(ri, rj).sum())
                    iom = inter / max(1, min(areas[i], areas[j]))
                else:  # bbox IoM fallback when either mask is missing
                    ix = min(bi[2], bj[2]) - max(bi[0], bj[0])
                    iy = min(bi[3], bj[3]) - max(bi[1], bj[1])
                    ia = (bi[2] - bi[0]) * (bi[3] - bi[1])
                    ja = (bj[2] - bj[0]) * (bj[3] - bj[1])
                    iom = (ix * iy) / max(1e-9, min(ia, ja))
                if iom >= iom_thr:
                    absorbed[j] = True
                    conf[i] = max(conf[i], conf[j])
    if not any(absorbed):
        return dets
    out = []
    for k, d in enumerate(dets):
        if absorbed[k]:
            continue
        if conf[k] != float(d.get("confidence", 0.0)):
            d = dict(d, confidence=conf[k])
        out.append(d)
    return out


def _same_class_collapse_classes(classes: dict) -> dict:
    """_same_class_collapse for a _scan_pil classes dict (mirrors
    _cross_class_nms_classes plumbing). _ppe_* scaffolding left alone."""
    if not _COLLAPSE_ON:
        return classes
    real = {c: v for c, v in classes.items() if not c.startswith("_ppe_")}
    flat = []
    for cls, v in real.items():
        for poly, sco in zip(v.get("masks", []), v.get("scores", [])):
            flat.append({"defectClass": cls, "confidence": sco,
                         "bbox": _bbox_n(poly), "maskPolygon": poly})
    if len(flat) < 2:
        return classes
    kept = _same_class_collapse(flat)
    if len(kept) == len(flat):
        return classes
    rebuilt: dict = {c: {"masks": [], "scores": []} for c in real}
    for d in kept:
        rebuilt[d["defectClass"]]["masks"].append(d["maskPolygon"])
        rebuilt[d["defectClass"]]["scores"].append(d["confidence"])
    for cls, v in real.items():
        m = rebuilt[cls]["masks"]; s = rebuilt[cls]["scores"]
        classes[cls] = dict(v, masks=m, scores=s, count=len(m))
    return classes


# ── Feedback memory: embedder + scan-time hook ────────────────────────────────

_EMB = {"model": None, "proc": None, "failed": False}


def _emb_load() -> bool:
    """Lazy-load the SigLIP-2 embedder (~0.4GB VRAM). Never raises."""
    if _EMB["model"] is not None:
        return True
    if _EMB["failed"]:
        return False
    try:
        from transformers import AutoModel, AutoProcessor
        t0 = time.time()
        _EMB["proc"] = AutoProcessor.from_pretrained(_FB_EMB_MODEL)
        _EMB["model"] = AutoModel.from_pretrained(_FB_EMB_MODEL).to(DEV).eval()
        print(f"[feedback] embedder {_FB_EMB_MODEL} loaded in {time.time()-t0:.1f}s", flush=True)
        return True
    except Exception as e:
        _EMB["failed"] = True
        print("[feedback] embedder load FAILED:", str(e)[:140], flush=True)
        return False


def _embed_pils(pils: list):
    """Batch-embed PIL images → L2-normalised float32 [N,D], or None."""
    if not pils or not _emb_load():
        return None
    try:
        with torch.no_grad():
            inp = _EMB["proc"](images=pils, return_tensors="pt").to(DEV)
            out = _EMB["model"].get_image_features(**inp)
            # transformers 4.x returns the pooled tensor; 5.x returns an output object
            if torch.is_tensor(out):
                f = out
            elif getattr(out, "pooler_output", None) is not None:
                f = out.pooler_output
            else:
                f = out.last_hidden_state.mean(dim=1)
            f = torch.nn.functional.normalize(f.float(), dim=-1)
            return f.cpu().numpy().astype(np.float32)
    except Exception as e:
        print("[feedback] embed error:", str(e)[:120], flush=True)
        return None


def _fb_crop(im, xywh, pad: float = 0.15):
    """Padded region crop (normalised xywh) for embedding/thumbnail."""
    W, H = im.size
    x, y, w, h = xywh
    x0 = max(0.0, x - pad * w); y0 = max(0.0, y - pad * h)
    x1 = min(1.0, x + w + pad * w); y1 = min(1.0, y + h + pad * h)
    px0, py0 = int(x0 * W), int(y0 * H)
    px1, py1 = max(px0 + 2, int(x1 * W)), max(py0 + 2, int(y1 * H))
    return im.crop((px0, py0, px1, py1))


def _xywh_iom(a, b) -> float:
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    return (ix * iy) / max(1e-9, min(aw * ah, bw * bh))


_FB_CACHE = {"key": None, "rows": []}


def _fb_rows(domain: str) -> list:
    """All feedback exemplars for a domain, embeddings parsed. Cached per fb-generation."""
    key = (_fb_gen(), domain)
    if _FB_CACHE["key"] != key:
        rows = []
        try:
            con = sqlite3.connect(_FB_DB, timeout=5)
            con.row_factory = sqlite3.Row
            rs = con.execute("SELECT * FROM feedback WHERE domain=?", (domain,)).fetchall()
            con.close()
            for r in rs:
                try:
                    rows.append({
                        "id": r["id"], "verdict": r["verdict"], "domain": r["domain"],
                        "defect_class": r["defect_class"], "bbox": json.loads(r["bbox"]),
                        "mask_polygon": json.loads(r["mask_polygon"]) if r["mask_polygon"] else None,
                        "conf": r["conf"], "hint": r["hint"] or "", "image_sha": r["image_sha"],
                        "emb": np.frombuffer(r["emb"], dtype=np.float32) if r["emb"] else None,
                        "emb_global": np.frombuffer(r["emb_global"], dtype=np.float32) if r["emb_global"] else None,
                    })
                except Exception:
                    continue
        except Exception as e:
            print("[feedback] rows load error:", str(e)[:100], flush=True)
        _FB_CACHE["key"] = key
        _FB_CACHE["rows"] = rows
    return _FB_CACHE["rows"]


def _fb_ground(im, r: dict):
    """Re-ground a stored MISSED region on the current image: crop (pad 25%,
    upscale ≥512) and decode the class prompts + the user's hint on the zoom.
    Returns a stream det dict (source 'memory') or None. Same recipe as
    /recover_region. Must be called while holding the GPU (we run inside the
    stream's gpu lock via run_in_executor)."""
    try:
        cfg = _domain_cfg(r["domain"])
        W, H = im.size
        x, y, w, h = r["bbox"]
        cx0 = max(0.0, x - 0.25 * w); cy0 = max(0.0, y - 0.25 * h)
        cx1 = min(1.0, x + w + 0.25 * w); cy1 = min(1.0, y + h + 0.25 * h)
        crop = im.crop((int(cx0 * W), int(cy0 * H), int(cx1 * W), int(cy1 * H)))
        if crop.width < 8 or crop.height < 8:
            return None
        short = min(crop.size)
        if short < 512:
            sc = 512.0 / short
            crop = crop.resize((int(crop.width * sc), int(crop.height * sc)), Image.LANCZOS)
        prompts = []
        if r.get("hint"):
            prompts.append(r["hint"])
        pv = cfg["prompts"].get(r["defect_class"])
        if pv:
            prompts.extend(pv if isinstance(pv, list) else [pv])
        best = None
        with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
            state = PROC.set_image(crop)
            for pr in prompts[:4]:
                eff = PROMPT_MAP.get(pr, pr)
                outp = PROC.set_text_prompt(prompt=eff, state=state)
                for poly, sc_ in _dets_from_out(outp, crop.width, crop.height):
                    if sc_ >= 0.30 and (best is None or sc_ > best[1]):
                        best = (poly, sc_)
        if best is None:
            return None
        poly, sc_ = best
        kw, kh = (cx1 - cx0), (cy1 - cy0)
        fp = [[cx0 + px * kw, cy0 + py * kh] for px, py in poly]
        bb = _bbox_n(fp)
        area = (bb[2] - bb[0]) * (bb[3] - bb[1])
        return {"defectClass": r["defect_class"], "confidence": round(float(sc_), 3),
                "bbox": list(bb), "maskPolygon": fp,
                "severity": "high" if area > 0.05 else ("medium" if area > 0.005 else "low"),
                "source": "memory"}
    except Exception as e:
        print("[feedback] ground error:", str(e)[:100], flush=True)
        return None


def _apply_feedback_memory(im, dets: list, domain: str, image_sha: str = "",
                           recall: bool = True):
    """Consult the human-feedback library on the FINAL detection set.
    Returns (dets, {"fbSuppressed": n, "fbRecalled": m}). Never raises.
    recall=False → FP suppression only (video frames: sha/global recall is
    meaningless per-frame). Runs on GPU — call inside the gpu lock."""
    meta = {"fbSuppressed": 0, "fbRecalled": 0}
    if not _FB_ON:
        return dets, meta
    try:
        rows = _fb_rows(domain)
        if not rows:
            return dets, meta
        fp_rows = [r for r in rows if r["verdict"] == "fp"]
        ok_rows = [r for r in rows if r["verdict"] == "correct"]
        miss_rows = [r for r in rows if r["verdict"] == "missed"]
        out = list(dets)

        # ── FP suppression ────────────────────────────────────────────────
        if fp_rows and out:
            drop = set()
            # exact same image (sha) → the user's verdict applies verbatim
            sha_fp = [r for r in fp_rows if image_sha and r["image_sha"] == image_sha]
            for i, d in enumerate(out):
                bb = d["bbox"]
                dx = (bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1])
                for r in sha_fp:
                    if r["defect_class"] == d["defectClass"] and _xywh_iom(dx, tuple(r["bbox"])) >= 0.5:
                        drop.add(i); break
            # similar-looking regions (any image) → embedding match
            emb_fp = [r for r in fp_rows if r["emb"] is not None]
            if emb_fp:
                crops, idxs = [], []
                for i, d in enumerate(out):
                    if i in drop:
                        continue
                    bb = d["bbox"]
                    crops.append(_fb_crop(im, (bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1])))
                    idxs.append(i)
                vecs = _embed_pils(crops) if crops else None
                if vecs is not None:
                    for v, i in zip(vecs, idxs):
                        c = out[i]["defectClass"]
                        s_fp = max((float(np.dot(v, r["emb"])) for r in emb_fp
                                    if r["defect_class"] == c), default=-1.0)
                        s_ok = max((float(np.dot(v, r["emb"])) for r in ok_rows
                                    if r["emb"] is not None and r["defect_class"] == c), default=-1.0)
                        # confirmed-correct exemplars protect: only suppress when the
                        # det looks MORE like a known FP than any known good sample.
                        if s_fp >= _FB_FP_SIM and s_fp > s_ok + _FB_MARGIN:
                            drop.add(i)
            if drop:
                meta["fbSuppressed"] = len(drop)
                print(f"[feedback] suppressed {len(drop)} det(s) via FP library", flush=True)
                out = [d for k, d in enumerate(out) if k not in drop]

        # ── Missed recall ─────────────────────────────────────────────────
        if miss_rows and recall:
            sha_miss = [r for r in miss_rows if image_sha and r["image_sha"] == image_sha]
            cand = list(sha_miss)
            emb_miss = [r for r in miss_rows if r["emb_global"] is not None and r not in sha_miss]
            if emb_miss:
                gv = _embed_pils([im])
                if gv is not None:
                    g = gv[0]
                    for r in emb_miss:
                        if float(np.dot(g, r["emb_global"])) >= _FB_MISS_SIM:
                            cand.append(r)
            for r in cand[:4]:
                rx, ry, rw, rh = r["bbox"]
                covered = any(
                    d["defectClass"] == r["defect_class"] and
                    _xywh_iom((d["bbox"][0], d["bbox"][1],
                               d["bbox"][2] - d["bbox"][0], d["bbox"][3] - d["bbox"][1]),
                              (rx, ry, rw, rh)) >= 0.3
                    for d in out)
                if covered:
                    continue
                det = _fb_ground(im, r)
                if det is None and image_sha and r["image_sha"] == image_sha:
                    # exact image the user annotated → trust the stored region as-is
                    det = {"defectClass": r["defect_class"],
                           "confidence": float(r["conf"] or 0.66),
                           "bbox": [rx, ry, rx + rw, ry + rh],
                           "maskPolygon": r["mask_polygon"],
                           "severity": "medium" if rw * rh > 0.008 else "low",
                           "source": "memory"}
                if det is not None:
                    meta["fbRecalled"] += 1
                    out.append(det)
            if meta["fbRecalled"]:
                print(f"[feedback] recalled {meta['fbRecalled']} missed region(s)", flush=True)
        return out, meta
    except Exception as e:
        print("[feedback] memory hook error:", str(e)[:140], flush=True)
        return dets, meta


def _apply_feedback_classes(im, classes: dict, domain: str):
    """Per-frame FP suppression for /analyze_video — flattens a _scan_pil classes
    dict, runs the feedback FP filter (recall=False), rebuilds.
    Returns (classes, n_suppressed). Never raises."""
    try:
        rows = _fb_rows(domain)
        if not any(r["verdict"] in ("fp", "correct") for r in rows):
            return classes, 0
        real = {c: v for c, v in classes.items() if not c.startswith("_ppe_")}
        flat = []
        for cls, v in real.items():
            for poly, sco in zip(v.get("masks", []), v.get("scores", [])):
                flat.append({"defectClass": cls, "confidence": sco,
                             "bbox": _bbox_n(poly), "maskPolygon": poly})
        if not flat:
            return classes, 0
        kept, meta = _apply_feedback_memory(im, flat, domain, image_sha="", recall=False)
        if len(kept) == len(flat):
            return classes, 0
        rebuilt = {c: {"masks": [], "scores": []} for c in real}
        for d in kept:
            rebuilt[d["defectClass"]]["masks"].append(d["maskPolygon"])
            rebuilt[d["defectClass"]]["scores"].append(d["confidence"])
        for cls, v in real.items():
            m = rebuilt[cls]["masks"]; s = rebuilt[cls]["scores"]
            classes[cls] = dict(v, masks=m, scores=s, count=len(m))
        return classes, meta.get("fbSuppressed", 0)
    except Exception as e:
        print("[feedback] classes hook error:", str(e)[:100], flush=True)
        return classes, 0


def _sha_exemplars(domain: str, image_sha: str) -> dict:
    """Same-image exemplars grouped by class → {cls: {"pos": [[cx,cy,w,h]…], "neg": […]}}.
    fp → negative box; missed/correct → positive box. Powers NATIVE SAM3 geometric
    exemplar refinement (PROC.add_geometric_prompt) when an image the user taught
    is scanned again."""
    out: dict = {}
    if not image_sha:
        return out
    for r in _fb_rows(domain):
        if r["image_sha"] != image_sha:
            continue
        x, y, w, h = r["bbox"]
        box = [x + w / 2.0, y + h / 2.0, w, h]   # SAM3 wants cxcywh, normalised
        slot = out.setdefault(r["defect_class"], {"pos": [], "neg": [], "keep": []})
        if r["verdict"] == "fp":
            slot["neg"].append(box)
        else:
            slot["pos"].append(box)
            if r["verdict"] == "correct":
                slot["keep"].append([x, y, w, h])   # xywh — explicit user truth, must survive
    return out


def _exemplar_refine_dets(state, domain: str, image_sha: str, W: int, H: int,
                          thr: float, source_tag: str = "standard",
                          prior: list = None) -> dict:
    """NATIVE SAM3 exemplar refinement (phase 2, 2026-06-12). For every class the
    user taught ON THIS EXACT IMAGE, re-decode it with text + the user's boxes as
    geometric exemplars (label=True positive / False negative). SAM3's PCS prompt
    encoder then removes the FP lookalikes / finds the missed instances and
    GENERALISES across the image — the model corrects itself instead of us
    filtering after (SAM 3 paper §refinement, arXiv 2511.16719).
    Returns {cls: [stream det dicts]} for refined classes only. Resets the state's
    geometric prompt after every class so later decodes are unaffected.
    GPU — call while holding the gpu lock. Never raises."""
    refined: dict = {}
    if not _FB_ON:
        return refined
    try:
        ex = _sha_exemplars(domain, image_sha)
        if not ex:
            return refined
        cfg = _domain_cfg(domain)
        with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
            for cls, boxes in list(ex.items())[:6]:      # bound extra GPU work per scan
                pv = cfg["prompts"].get(cls)
                if not pv:
                    continue   # derived classes (PPE etc.) have no prompt — post-hoc covers them
                plist = pv if isinstance(pv, list) else [pv]
                eff = PROMPT_MAP.get(plist[0], plist[0])
                try:
                    out = PROC.set_text_prompt(prompt=eff, state=state)
                    for b in boxes["pos"][:4]:
                        out = PROC.add_geometric_prompt(box=b, label=True, state=state)
                    for b in boxes["neg"][:4]:
                        out = PROC.add_geometric_prompt(box=b, label=False, state=state)
                    raw = _dets_from_out(out, W, H)
                finally:
                    # geometric boxes PERSIST in the state — clear them so the next
                    # class / future decodes are not contaminated
                    state["geometric_prompt"] = MODEL._get_dummy_prompt()
                cmin = cfg["min_conf"].get(cls, 0.0)
                keep = [(poly, sc) for poly, sc in raw if sc >= max(thr, cmin)]
                if cls in _MAX_AREA_FRAC:
                    keep = [(poly, sc) for poly, sc in keep if _poly_area_n(poly) <= _MAX_AREA_FRAC[cls]]
                refined[cls] = _dets_to_stream(keep, W, H, cls, source_tag)
                # SAFETY: a det the user explicitly ✓-CONFIRMED must survive refinement —
                # a broad negative exemplar may over-generalise (one ✕ wiping the whole
                # class on a uniform-texture image). Explicit user truth dominates.
                for kb in boxes.get("keep", []):
                    covered = any(_xywh_iom(kb, (d["bbox"][0], d["bbox"][1],
                                                 d["bbox"][2] - d["bbox"][0],
                                                 d["bbox"][3] - d["bbox"][1])) >= 0.3
                                  for d in refined[cls])
                    if covered or not prior:
                        continue
                    best = None
                    for d in prior:
                        if d.get("defectClass") != cls:
                            continue
                        iom = _xywh_iom(kb, (d["bbox"][0], d["bbox"][1],
                                             d["bbox"][2] - d["bbox"][0],
                                             d["bbox"][3] - d["bbox"][1]))
                        if iom >= 0.5 and (best is None or iom > best[0]):
                            best = (iom, d)
                    if best is not None:
                        refined[cls].append(dict(best[1]))
                print(f"[feedback] exemplar-refined {domain}/{cls}: {len(refined[cls])} dets "
                      f"(+{len(boxes['pos'])}pos/−{len(boxes['neg'])}neg)", flush=True)
    except Exception as e:
        print("[feedback] exemplar refine error:", str(e)[:140], flush=True)
    return refined


def _tame_crack_dets(dets: list) -> tuple:
    """Drop weak 'crack' dets dominated by a clearly-stronger different-class det.
    Returns (kept_list, n_dropped)."""
    cracks = [d for d in dets if d.get("defectClass") == "crack"]
    if not cracks:
        return dets, 0
    others = [d for d in dets if d.get("defectClass") != "crack"]
    if not others:
        return dets, 0
    kept, dropped = [], 0
    for d in dets:
        if d.get("defectClass") != "crack":
            kept.append(d); continue
        cc = float(d.get("confidence", 0.0))
        if cc >= _CRACK_TRUST_CONF:        # genuine crack — protected, never tamed
            kept.append(d); continue
        cb = tuple(d["bbox"])
        dominated = False
        for o in others:
            if float(o.get("confidence", 0.0)) >= cc + _CRACK_DOMINATE_MARGIN and \
               _bbox_iou(cb, tuple(o["bbox"])) >= CRACK_DOMINATE_IOU:
                dominated = True
                break
        if dominated:
            dropped += 1
        else:
            kept.append(d)
    return kept, dropped


def _tame_crack_classes(classes: dict) -> dict:
    """Apply crack cross-fire suppression on a _scan_pil classes dict in-place-ish.
    Builds a flat list (crack + every other class), runs _tame_crack_dets, then
    rewrites ONLY the 'crack' entry from survivors. Other classes are untouched."""
    crackv = classes.get("crack")
    if not crackv or not crackv.get("masks"):
        return classes
    flat = []
    for cls, v in classes.items():
        for poly, sco in zip(v.get("masks", []), v.get("scores", [])):
            flat.append({"defectClass": cls, "confidence": sco, "bbox": _bbox_n(poly),
                         "_poly": poly})
    kept, dropped = _tame_crack_dets(flat)
    if dropped:
        masks, scores = [], []
        for d in kept:
            if d["defectClass"] == "crack":
                masks.append(d["_poly"]); scores.append(d["confidence"])
        classes["crack"] = dict(crackv, masks=masks, scores=scores, count=len(masks))
    return classes


# ── Negative-suppression relaxation knobs (2026-06-09) ────────────────────────
# Two-band model that DECOUPLES recall recovery from the FP explosion:
#
#  • PROTECT band (pos_score >= _NEG_PROTECT_CONF): a confident positive is NEVER
#    deleted by a negative unless an OVERLAPPING negative is even MORE confident than
#    it (demote-not-delete). This is what brings back the 0.7–0.92-conf true positives
#    that the old rule zeroed (waterproof_membrane 0.92, wall_hole 0.78, tile_crack 0.70).
#
#  • LOW band (pos_score < _NEG_PROTECT_CONF): keep the ORIGINAL aggressive suppression
#    (centre-inside OR IoU>=0.4, no conf comparison). Low-conf positives are where the
#    look-alike cross-class FP flood lives; relaxing them is what exploded std FP
#    594→773 in testing, so they stay suppressed.
#
# Net: recover the strong TPs, hold the FP line. Faint sub-bar TPs (e.g. damp_seepage
# 0.38) may NOT recover at the standard stage — accepted trade vs. the FP blow-up; they
# are often recovered at the deep/SAHI stage anyway.
#
# Tunable via env for A/B sweeps without code edits.
_NEG_HIT_IOU      = float(os.environ.get("NEG_HIT_IOU", "0.4"))        # overlap trigger
# Protect-band floor 0.45 chosen by sweep on the 16-image defect testset:
#   0.45 → std 12/16, deep 13/16 recall, all 5 zeroed classes recovered (4 at std, 5 at deep)
#   0.50 → std 11/16, deep 12/16 (loses sealant_gap@0.46)
#   0.60 → std 10/16, deep 12/16 (loses sealant_gap + damp_seepage at std), lowest FP
# 0.45 maximises recall + class recovery; FP rise is the inherent cost of un-deleting the
# real low-conf TPs the negatives were killing alongside look-alike FPs (coupled effect).
_NEG_PROTECT_CONF = float(os.environ.get("NEG_PROTECT_CONF", "0.45"))  # protect band floor

# ── Defect cascade restructure (2026-06-09) ───────────────────────────────────
# DEFECT_DROP_DEEP (default ON): for domain=="defect", /infer/stream skips the L3
# SAHI/deep stage entirely and finalizes after the (additive) standard stage. The
# SAHI stage was the dominant cross-class false-positive source on defect images and
# the stretched 18-class fast pass + additive standard already give the needed recall.
# Set DEFECT_DROP_DEEP=0 to restore the old 3-layer (fast→standard→deep/SAHI) cascade.
# HSE is unaffected — it always runs all three layers.
DEFECT_DROP_DEEP = os.environ.get("DEFECT_DROP_DEEP", "1") == "1"

# DEFECT_STD_ADD_CONF: confidence bar a STANDARD detection must clear to be ADDED on
# top of the authoritative fast set (fast dets are kept exactly, never modified). Only
# standard dets that (a) don't overlap a fast det (IoU < DEFECT_STD_ADD_IOU) AND
# (b) clear this bar contribute genuinely-new coverage. Tunable; default 0.40.
DEFECT_STD_ADD_CONF = float(os.environ.get("DEFECT_STD_ADD_CONF", "0.40"))
DEFECT_STD_ADD_IOU  = float(os.environ.get("DEFECT_STD_ADD_IOU", "0.30"))

def _neg_hit(pb, neg_bboxes, pos_score=None, skip_lines=False):
    """Return True if `pb` should be suppressed by an overlapping negative distractor.

    Two-band relaxation (see _NEG_PROTECT_CONF doc above):
      * pos_score >= _NEG_PROTECT_CONF  → demote-not-delete: suppress ONLY if an
        overlapping (IoU >= _NEG_HIT_IOU) negative is MORE confident than the positive.
      * pos_score <  _NEG_PROTECT_CONF (or unknown) → ORIGINAL aggressive rule
        (centre-inside OR IoU >= _NEG_HIT_IOU), no confidence comparison.

    neg_bboxes entries are (x0,y0,x1,y1) or (x0,y0,x1,y1,score).
    """
    protected = pos_score is not None and pos_score >= _NEG_PROTECT_CONF
    cx = (pb[0] + pb[2]) / 2; cy = (pb[1] + pb[3]) / 2
    pa = max(1e-9, (pb[2] - pb[0]) * (pb[3] - pb[1]))
    for nb in neg_bboxes:
        nb_is_line = len(nb) >= 6 and nb[5]
        if skip_lines and nb_is_line:
            continue  # line-type negative — exempt for thin-linear classes
        ix = max(0.0, min(pb[2], nb[2]) - max(pb[0], nb[0]))
        iy = max(0.0, min(pb[3], nb[3]) - max(pb[1], nb[1]))
        inter = ix * iy
        iou = inter / (pa + (nb[2] - nb[0]) * (nb[3] - nb[1]) - inter + 1e-9)
        # Thin-linear class vs an OBJECT negative (furniture/bedding/person…):
        # categorical veto — a "floor scratch" ON a duvet is nonsense no matter how
        # confident (2026-06-11: bedding folds @0.78 beat the protect contest).
        nb_protected = protected and not (skip_lines and not nb_is_line)
        if nb_protected:
            # Confident positive: only a heavier-overlapping, MORE-confident negative wins.
            if iou < _NEG_HIT_IOU:
                continue
            nscore = nb[4] if len(nb) > 4 else None
            if nscore is not None and nscore <= pos_score:
                continue
            return True
        else:
            # Low-confidence positive: original aggressive trigger (centre OR IoU).
            if nb[0] <= cx <= nb[2] and nb[1] <= cy <= nb[3]:
                return True
            if iou >= _NEG_HIT_IOU:
                return True
    return False


# 16-class "Surfaces" defect set → context-rich SAM3 prompts. Adding context ("rust" ->
# "rust corrosion on metal") lifts open-vocab recall on domain/jargon terms (prompt-eng
# literature — same trick as scratch -> "thin scratch").
# GRID-optimized (2026-06-07): full prompt/ensemble/threshold sweep on Imagen test images.
# LIST value = ENSEMBLE (run each phrasing, union the masks) — multi-prompt recall, validated
# by the literature (≈98% recall w/ prompt voting). Rescued glass_scratch (0→0.87) +
# floor_scratch (0.45→0.76); better phrasings for rebar/tile_crack/membrane/paint_drip.
# "crack" kept verbatim (proven 100% on real crack data). Still weak even ensembled:
# peeling_paint / mold_algae / damp_seepage — fine-tune on real data later.
DEFECT_PROMPTS = {
    "crack": "crack",
    "tile_crack": ["cracked tile", "crack in floor tile"],
    "efflorescence": "white crystalline stain on wall",
    "spalling": "spalled concrete with chunks broken off exposing aggregate",
    "exposed_rebar": ["rusty steel bar", "exposed rebar"],
    "corrosion": "corroded rusty steel",
    # peeling: SAM3's text grounding is WEAK for this concept — probe 2026-06-10 on a
    # textbook Wikimedia peeling wall: "paint peeling off a wall"/"flaking paint"/4 other
    # phrasings all scored ZERO even at floor 0.30; only "blistering chipped paint"
    # grounds (0.33-0.39). Hence the unusually low explicit floor below.
    # 3-prompt ensemble: "blistering" catches small active blisters; "big area peeled
    # away" catches LARGE aftermath patches (user case 2026-06-10: big peel missed while
    # small blisters detected — scale-dependent grounding).
    "peeling_paint": ["blistering chipped paint", "big area of paint peeled away from the surface", "flaking paint with curled edges"],
    "paint_drip": ["dripped or run paint mark on surface", "paint icicle drip on surface"],  # ablation 2026-06-08: new prompts 1→5 count; NEG_EXEMPT rescues from shadow suppression
    "grout_gap": ["damaged tile joint with crumbled grout", "missing grout line between tiles"],
    "glass_scratch": ["fine scratch lines on a glass surface catching the light", "scratched glass pane"],
    "floor_scratch": ["deep scratches on floor", "scratched hardwood floor"],
    "sealant_gap": ["gap in sealant", "cracked sealant joint"],
    "wall_hole": ["hole smashed in a wall", "punched hole in drywall"],
    "damp_seepage": ["damp patch with water staining on a wall or ceiling", "water seepage stain"],
    "mold_algae": ["fuzzy black mold growth on a damp wall", "green algae growing on a wet surface"],
    "waterproof_membrane": "exposed bitumen membrane sheet",
    # ── 22 new snagging / indoor-finish classes (2026-06-08) ──────────────────────────────
    # Single prompts (not ensembles) to keep per-scan decode count bounded.
    # Paint & walls
    "uneven_paint":       "patchy uneven paint coverage with roller or brush marks",
    "paint_overspray":    "paint splatter or overspray on the wrong surface",
    "nail_pop":           "nail pop or screw pop bump in a wall",
    "drywall_seam":       "visible drywall tape joint seam line on a wall",
    "wall_dent":          "dent or ding in a wall surface",
    "scuff_mark":         "black scuff mark on a wall",
    # Tiles
    "tile_lippage":       "uneven tile lippage where one tile edge sits higher than the next",
    "chipped_tile":       "chipped tile corner or broken tile edge",
    "tile_misalignment":  "crooked misaligned tiles with uneven joints",
    "grout_haze":         "white grout haze or cloudy residue film on tile",
    # Floors
    "floor_gap":          "open gap between wooden floor planks",
    "skirting_gap":       "gap between the skirting board and the floor",
    # Doors & windows
    # (frame_gap removed 2026-06-08 — SAM3 read every NORMAL door/window frame edge as a
    #  "gap" → constant false positives + user confusion. Genuinely needs fine-tuning, not a prompt.)
    "door_misalignment":  "a door that is misaligned and not flush in its frame",
    "failed_glazing":     "fogging or condensation trapped between double glazing panes",
    "silicone_smear":     "smeared messy silicone sealant on glass or tile",
    # Joinery & finish
    "caulk_defect":       "messy uneven caulk bead along a joint",
    "cabinet_misalignment": "misaligned cabinet door with uneven gaps",
    "exposed_fastener":   "exposed nail head or screw head",
    # Fixtures & cleanliness
    "crooked_fixture":    "crooked or tilted electrical socket switch or faceplate",
    "leftover_debris":    "construction dust, debris, or sticker residue left on a surface",
    "protective_film":    "protective plastic film left on a surface or appliance",
}

# ── HSE domain dicts ──────────────────────────────────────────────────────────
# 2026-06-08 REWRITE: PPE = PRESENCE + GEOMETRY (not negation prompts).
#
# OLD APPROACH (broken): "construction worker NOT wearing a hard hat" — SAM3 ignores
# the NOT, fires on EVERY worker at 0.95-0.99 regardless of whether they wear a hat.
#
# NEW APPROACH — three tiers:
#
# TIER 1 — PPE PRESENCE PROMPTS (SAM3 detects these as PRESENT objects):
#   person, hard_hat, hi_vis_vest, safety_gloves, safety_glasses, face_mask, harness
#   These get "_ppe_presence" suffix keys in the scan dict (internal, not returned to UI).
#   Good descriptive prompts (<8 words each, object-centric).
#
# TIER 2 — PPE VIOLATION DERIVATION (post-processing geometry):
#   For each detected "person" bbox, check whether the corresponding PPE item overlaps
#   the correct anatomical region:
#     hard_hat       → top 30% of person bbox (head region)
#     hi_vis_vest    → middle 50% vertically, full width (torso)
#     safety_gloves  → bottom 25% of person bbox (hands/wrists)
#     safety_glasses → top 20% of person bbox (face)
#     face_mask      → top 20% of person bbox (face)
#     harness        → middle 60% of person bbox (torso/chest straps)
#   If PPE item det overlaps the correct region AND IoU-with-person ≥ PPE_ASSOC_IOU →
#   worker is COMPLIANT for that item. NO overlap → emit violation at the person bbox.
#   Derived violations are stored as "no_hard_hat", "no_hi_vis_vest", etc. so the
#   downstream API/UI is unchanged — only the METHOD of detection changes.
#
# TIER 3 — HAZARD / SCENE PRESENCE PROMPTS (SAM3 PRESENCE, no association needed):
#   fire, smoke, floor_spill, exposed_wiring, etc. — these detect present objects/scenes.
#   SAM3 CAN do these; keep presence detection + tuned prompts + per-class floors.
#
# INTERNAL KEYS (never returned to UI):
#   _ppe_person, _ppe_hard_hat, _ppe_hi_vis_vest, _ppe_safety_gloves,
#   _ppe_safety_glasses, _ppe_face_mask, _ppe_harness
#   These are scanned but stripped from the final classes dict before the response.
#
# PUBLIC KEYS (unchanged from before — UI is unaffected):
#   no_hard_hat, no_hi_vis_vest, no_safety_gloves, no_eye_protection,
#   no_face_mask, no_harness_at_height  ← derived via geometry
#   + all hazard/scene/behaviour classes ← direct presence detection

# ── PRESENCE prompts (internal PPE items + person detector) ──────────────────
# These are scanned to build the PPE association map. Keys are prefixed "_ppe_"
# so they never appear in the public API response.
_HSE_PPE_PRESENCE_PROMPTS = {
    "_ppe_person":          ["person", "human", "construction worker"],
    "_ppe_hard_hat":        ["safety helmet hard hat on a head", "yellow hard hat construction helmet"],
    "_ppe_hi_vis_vest":     ["high-visibility reflective safety vest", "fluorescent orange or yellow hi-vis vest"],
    "_ppe_safety_gloves":   ["protective work gloves on hands", "safety gloves worn by a worker"],
    "_ppe_safety_glasses":  ["safety goggles or glasses on face", "protective eye glasses"],
    "_ppe_face_mask":       ["dust respirator face mask", "construction face mask"],
    "_ppe_harness":         ["fall-arrest safety harness on torso", "climbing harness with chest straps"],
}

# Anatomical region for PPE association: (y_top_frac, y_bot_frac, x_left_frac, x_right_frac)
# PPE bbox must overlap this region of the person bbox to count as "worn".
_PPE_REGION = {
    "_ppe_hard_hat":       (0.00, 0.30, 0.10, 0.90),  # top 30% of person (head)
    "_ppe_hi_vis_vest":    (0.25, 0.75, 0.00, 1.00),  # mid-body torso
    "_ppe_safety_gloves":  (0.65, 1.00, 0.00, 1.00),  # lower 35% (hands)
    "_ppe_safety_glasses": (0.00, 0.22, 0.10, 0.90),  # upper face
    "_ppe_face_mask":      (0.08, 0.28, 0.10, 0.90),  # mid-face
    "_ppe_harness":        (0.20, 0.80, 0.00, 1.00),  # torso (wide — harness straps)
    # Farms hygiene items (2026-06-11, farms domain):
    "_ppe_lab_coat":       (0.15, 0.85, 0.00, 1.00),  # torso + upper legs (gown coverage)
    "_ppe_nitrile_gloves": (0.55, 1.00, 0.00, 1.00),  # lower body (hands)
}

# IoU threshold for PPE item bbox overlapping a person's anatomical region bbox.
# Set low (0.05) because PPE items are much smaller than person; even slight overlap
# in the correct anatomical region is enough to declare "worn".
PPE_ASSOC_IOU = 0.05

# Map from internal PPE presence key → public violation class name
_PPE_PRESENCE_TO_VIOLATION = {
    "_ppe_hard_hat":       "no_hard_hat",
    "_ppe_hi_vis_vest":    "no_hi_vis_vest",
    "_ppe_safety_gloves":  "no_safety_gloves",
    "_ppe_safety_glasses": "no_eye_protection",
    "_ppe_face_mask":      "no_face_mask",
    "_ppe_harness":        "no_harness_at_height",
    # Farms hygiene items (2026-06-11) — only derived when the calling domain's
    # prompt set contains the presence key (see _derive_ppe_violations cfg filter).
    "_ppe_lab_coat":       "no_lab_coat",
    "_ppe_nitrile_gloves": "no_nitrile_gloves",
}

# ── PUBLIC HSE prompts ────────────────────────────────────────────────────────
# PPE violation classes are NO LONGER direct-scan prompts. They are derived from
# presence + association in _derive_ppe_violations() below.
# Only hazard/scene/behaviour classes remain here as direct SAM3 presence prompts.
HSE_PROMPTS = {
    # ── Behaviour (SAM3 detects these directly — person IS doing the act) ──
    "danger_zone_intrusion": ["barrier tape",
                               "caution tape",
                               "hazard tape"],
    # vehicle_proximity VEHICLE-CENTRIC (2026-06-10): the old person-centric prompts
    # ("worker standing close to...") grounded EVERY hi-vis worker near machinery —
    # user saw 6+ rows @91% each. Anchor on the VEHICLE → one detection per machine.
    "vehicle_proximity":     ["forklift or excavator operating close to workers on foot",
                               "heavy construction vehicle moving near pedestrian workers"],
    "unsafe_ladder":         ["ladder",
                               "person on a ladder",
                               "ladder leaning against wall"],
    "smoking":               ["person with cigarette in mouth",
                               "cigarette",
                               "lit cigarette held by a person"],
    "phone_use":             ["mobile phone",
                               "cellphone",
                               "smartphone"],
    "fallen_worker":         ["person lying on the ground",
                               "fallen person on floor",
                               "person lying down"],
    "overcrowding":          "many workers crowded close together in one area",
    # ── Unsafe conditions (environment) ──
    "fire":                  ["open fire flames", "flames burning"],
    "smoke":                 ["thick black smoke",
                               "black smoke"],
    "blocked_exit":          ["green exit sign above a blocked door",
                               "emergency exit sign on a door",
                               "fire exit door"],
    "floor_spill":           "liquid spill or wet patch on the floor",
    # missing_guardrail TIGHTENED 2026-06-10: "concrete slab edge" grounded on garden
    # curbs / path edging / planter borders (CCTV image: 9+ FPs at 0.50-0.62 outlining
    # walkway edges). Demand HEIGHT + a drop — ground-level edges are not guardrail
    # hazards. The VLM scene audit also judges guardrails with full context.
    "missing_guardrail":     ["unprotected floor slab edge at height with an open drop",
                               "rooftop edge without safety barrier or railing",
                               "elevated open building edge missing a guardrail"],
    # open_excavation: prompt TIGHTENED 2026-06-10. Bare "excavation"/"trench" grounded
    # broadly on any dark ground patch/shadow (serial cross-firer). Demand a visible
    # open hole/pit/trench in the ground — keeps the obvious dug pit, sheds dark-floor FPs.
    "open_excavation":       ["deep open pit dug into the ground",
                               "open trench excavation with exposed soil walls"],
    "poor_housekeeping":     "cluttered debris tools and materials blocking a walkway",
    "exposed_wiring":        ["exposed live electrical wiring", "open electrical panel box"],
    # heat_stress: NO PROMPT — deliberately undetectable. It is a physiological state with
    # no visual signature SAM3 open-vocab can isolate: every distress prompt tested
    # ("slumped/leaning/exhausted worker", "collapsing from heat", "given water") fires
    # EQUALLY or HIGHER on any image merely containing a standing worker
    # (unsafe_ladder/smoking/danger_zone), so it cross-fired 6 classes for 1 marginal TP.
    # Reliable heat-stress detection needs a thermal/pose model, not text-grounded SAM3.
    # Leaving it out keeps it at its honest 0% recall WITHOUT polluting other classes.
    # ptw_violation: permit-to-work is paperwork SAM3 can't see; detect the hot-work hazard
    # (welding/cutting in progress) that REQUIRES a permit as the observable proxy.
    "ptw_violation":         ["worker welding with bright sparks",
                              "person welding or cutting steel with an arc"],
    # ── Poor practices (process) ──
    "unattended_equipment":  "running power tool or machine left unattended",
}

# Per-class confidence floor (ON TOP of the global threshold) for HSE classes that over-fire.
# vehicle_proximity / fallen_worker raised to 0.60 — both fired heavily as FPs (12× / 1×) on
# a compliant worker scene at floors 0.42/0.45. 0.60 keeps real positives (validated on
# /home/feras/hse_testset/vehicle_proximity.png + fallen_worker.png) but kills the FPs.
HSE_CLASS_MIN_CONF = {
    "danger_zone_intrusion": 0.55,   # raised: tape prompts fire broadly in batch mode; high floor needed
    "unsafe_ladder":         0.45,   # ladder prompts fire on background; modest floor
    "phone_use":             0.55,   # mobile phone/cellphone prompts fire on any phone in scene
    "smoking":               0.50,   # cigarette prompt fires broadly; floor keeps real signals
    "fallen_worker":         0.55,   # lying-down prompts fire on non-workers; raised floor
    "poor_housekeeping":     0.40,
    "overcrowding":          0.45,
    "vehicle_proximity":     0.60,
    "open_excavation":       0.55,   # raised: kills floor/ground cross-fires
    "unattended_equipment":  0.25,   # low floor: target fires at 0.87; cross-fires unavoidable without NMS
    "blocked_exit":          0.50,   # exit sign prompts fire on normal exits too
    "missing_guardrail":     0.55,   # raised 0.30→0.55 (2026-06-10): ground-level edge FPs at 0.50-0.62
    "smoke":                 0.45,   # black smoke prompts are discriminative; modest floor
    "ptw_violation":         0.55,   # welding/hot-work fires at 0.97 on target; high floor kills weak FPs
    # heat_stress: no entry — class has no prompt (see HSE_PROMPTS note); nothing to floor.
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
    # ── hazard FP suppressors (2026-06-08) ─────────────────────────────────────
    # vehicle_proximity suppression: parked/stationary vehicles have no proximity risk
    "parked stationary vehicle in a lot",
    "empty parking lot without workers",
    # fallen_worker suppression: upright people are NOT fallen
    "person standing upright on their feet",
    "worker walking normally on a path",
]


def _bbox_overlap_region(ppe_bbox, person_bbox, region):
    """
    Check whether a PPE item bbox overlaps the anatomical region of a person bbox.

    person_bbox: (px0, py0, px1, py1) normalised [0,1]
    ppe_bbox:    (ex0, ey0, ex1, ey1) normalised [0,1]
    region:      (y_top_frac, y_bot_frac, x_left_frac, x_right_frac) — fraction of
                 person bbox height/width that defines the anatomical zone.

    Returns IoU between ppe_bbox and the anatomical region bbox.
    """
    y_top_f, y_bot_f, x_left_f, x_right_f = region
    px0, py0, px1, py1 = person_bbox
    pw, ph = px1 - px0, py1 - py0
    if pw <= 0 or ph <= 0:
        return 0.0
    # Anatomical region in normalised coords
    ry0 = py0 + y_top_f * ph;  ry1 = py0 + y_bot_f * ph
    rx0 = px0 + x_left_f * pw; rx1 = px0 + x_right_f * pw
    # Intersection with ppe_bbox
    ex0, ey0, ex1, ey1 = ppe_bbox
    ix = max(0.0, min(ex1, rx1) - max(ex0, rx0))
    iy = max(0.0, min(ey1, ry1) - max(ey0, ry0))
    inter = ix * iy
    if inter == 0.0:
        return 0.0
    region_area = (rx1 - rx0) * (ry1 - ry0)
    ppe_area = (ex1 - ex0) * (ey1 - ey0)
    union = region_area + ppe_area - inter
    return inter / max(union, 1e-9)


# Minimum normalised bbox area for a detection to count as a real person.
# A real person typically spans ≥1% of the image area; tiny blobs (<0.15% = 0.0015)
# are almost always SAM3 false fires on background edges.
# Calibrated on observed false person at 0.008×0.03 = 0.00024 → well below floor.
# A worker in a site photo typically has 0.002–0.15 normalised area.
_PPE_PERSON_MIN_AREA = 0.0015

# Minimum normalised bbox area for a PPE item detection (hat/vest/etc.).
# Very small PPE detections (<0.001) are usually noise.
_PPE_ITEM_MIN_AREA = 0.0005


def _nms_bboxes(bboxes, scores, iou_thr=0.4):
    """Simple pure-python greedy NMS on (bbox, score) pairs. Returns kept indices."""
    if not bboxes:
        return []
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    kept = []
    suppressed = set()
    for i in order:
        if i in suppressed:
            continue
        kept.append(i)
        bi = bboxes[i]
        ai = max(1e-9, (bi[2]-bi[0]) * (bi[3]-bi[1]))
        for j in order:
            if j in suppressed or j == i:
                continue
            bj = bboxes[j]
            ix = max(0.0, min(bi[2], bj[2]) - max(bi[0], bj[0]))
            iy = max(0.0, min(bi[3], bj[3]) - max(bi[1], bj[1]))
            inter = ix * iy
            aj = max(1e-9, (bj[2]-bj[0]) * (bj[3]-bj[1]))
            iou = inter / (ai + aj - inter + 1e-9)
            if iou >= iou_thr:
                suppressed.add(j)
    return kept


# ── HYBRID PPE (2026-06-10, user: "do the hybrid in all classes") ────────────
# Per-class routing decided by testing:
#   hard_hat / hi_vis_vest  → GEOMETRIC (full-frame presence + anatomical region).
#       Crop-stage false-matches "hard hat" on HAIR at zoom (worn@0.9 on a bare
#       head) → hides real violations. Geometric is reliable for big items.
#   gloves / glasses / mask → CROP-STAGE (zoomed per-person re-scan). Tiny items
#       are invisible at full-frame scale; on a 512px person crop they ground.
#   harness                 → neither (needs height context) → VLM scene audit.
# Person recall: YOLO26-seg (edge :8011) ∪ SAM3 person prompts.
_HYBRID_PPE = os.environ.get("HSE_HYBRID_PPE", "1") == "1"
_CROP_PPE_CLASSES = {"_ppe_safety_gloves", "_ppe_safety_glasses", "_ppe_face_mask"}


def _edge_yolo_persons(im) -> list:
    """Persons from the edge YOLO26-seg service. Returns [(bbox, conf), ...] or []."""
    try:
        import urllib.request as _ur
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=88)
        raw = buf.getvalue()
        _b = "----pseg"
        body = ((f"--{_b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"f.jpg\"\r\n"
                 f"Content-Type: image/jpeg\r\n\r\n").encode() + raw + f"\r\n--{_b}--\r\n".encode())
        req = _ur.Request(os.environ.get("EDGE_PERSON_URL", "http://127.0.0.1:8011/infer-person"),
                          data=body, headers={"Content-Type": f"multipart/form-data; boundary={_b}"})
        r = json.load(_ur.urlopen(req, timeout=20))
        return [(tuple(p["bbox"]), float(p["confidence"]), p.get("poly"))
                for p in r.get("persons", []) if p.get("confidence", 0) >= 0.35][:8]
    except Exception as e:
        print("[hybrid-ppe] edge persons unavailable:", str(e)[:80], flush=True)
        return []


# ── Defect crop-zoom (2026-06-10): the HSE person-crop concept for thin defects ──
_DEFECT_CROP_ZOOM = os.environ.get("DEFECT_CROP_ZOOM", "1") == "1"
_ZOOM_CLASSES = {"floor_scratch", "sealant_gap"}  # data-driven (2026-06-10): the two classes
# zoom actually recovers (0.62/0.57 from sub-floor candidates). glass_scratch produced ZERO
# candidates on its own image but zoom-confirmed an 0.85 FP on the paint_drip control;
# grout_gap never confirmed on its own image either — both removed.
_ZOOM_CAND_MIN = float(os.environ.get("ZOOM_CAND_MIN", "0.18"))   # faintest proposal kept
_ZOOM_CONFIRM = float(os.environ.get("ZOOM_CONFIRM", "0.50"))     # crop-confidence to accept
_ZOOM_MAX_CROPS = int(os.environ.get("ZOOM_MAX_CROPS", "4"))


# ── Geometric sanity gate (2026-06-11): scratch-type masks must be LOCAL.
# A clean herringbone parquet grounded "scratched hardwood floor" as ONE mask
# covering 31% of the frame @0.91 (legit scratches measure 2-10%). A "scratch"
# spanning >MAX_AREA of the image is the FLOOR being segmented, not a scratch.
_MAX_AREA_FRAC = {
    "floor_scratch": 0.20, "glass_scratch": 0.30,
    # tile irregularities are LOCAL: a mask covering the whole floor is the tile
    # PATTERN (herringbone parquet grounded "tile_misalignment" 0.91 whole-floor).
    "tile_misalignment": 0.25, "tile_lippage": 0.25, "grout_haze": 0.30,
    "chipped_tile": 0.20, "grout_gap": 0.30,
}


# ── SURFACE-CONTEXT gate (2026-06-11, user concept): identify the room's surfaces
# FIRST (floor / wall / glass), then surface-bound defect classes must actually sit
# on their surface — a "floor scratch" on a bed/duvet dies semantically, no
# distractor list needed. CLOSE-UP fallback: when no surface grounds confidently
# (tight crop of a plank/pane), the gate disengages and the usual gates rule.
_SURFACE_GATE = os.environ.get("SURFACE_GATE", "1") == "1"
_SURFACE_PROMPTS = {
    "floor": "the floor",
    "wall": "interior wall",
    "ceiling": "the ceiling",
    "glass": "glass window or glass pane",
}
_SURFACE_MIN_CONF = float(os.environ.get("SURFACE_MIN_CONF", "0.45"))
# class → set of plausible surfaces (det must sit on ONE of them when the scene
# grounds surfaces). Classes that can live anywhere (crack, spalling, corrosion,
# sealant/caulk, paint_drip, debris, film…) are deliberately UNBOUND.
_SURFACE_BOUND = {
    "floor_scratch": {"floor"}, "floor_gap": {"floor"}, "skirting_gap": {"floor"},
    "glass_scratch": {"glass"}, "failed_glazing": {"glass"},
    "wall_hole": {"wall"}, "wall_dent": {"wall"}, "nail_pop": {"wall"},
    "drywall_seam": {"wall"}, "scuff_mark": {"wall"},
    "damp_seepage": {"wall", "ceiling"},   # damp lives on walls/ceilings, not beds/floors
    "uneven_paint": {"wall", "ceiling"},
    "crooked_fixture": {"wall"},           # sockets/switches are wall-mounted
}


def _surface_map(state, W: int, H: int) -> dict:
    """Decode the surface prompts on the existing image state → {surface: [bbox_n,…]}.
    Empty dict ⇒ close-up (no confident surface) ⇒ gate disengages."""
    out = {}
    try:
      with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
        for key, prompt in _SURFACE_PROMPTS.items():
            o = PROC.set_text_prompt(prompt=PROMPT_MAP.get(prompt, prompt), state=state)
            boxes = []
            for poly, sc in _dets_from_out(o, W, H):
                if sc >= _SURFACE_MIN_CONF:
                    boxes.append(_bbox_n(poly))
            if boxes:
                out[key] = boxes
    except Exception as e:
        print("[surface-gate] decode error:", str(e)[:80], flush=True)
    return out


def _on_surface(poly, surf_boxes: list) -> bool:
    """Detection counts as ON the surface when its bbox centre falls inside any
    surface bbox (loose on purpose — surfaces are big regions)."""
    bb = _bbox_n(poly)
    cx = (bb[0] + bb[2]) / 2.0
    cy = (bb[1] + bb[3]) / 2.0
    for sb in surf_boxes:
        if sb[0] <= cx <= sb[2] and sb[1] <= cy <= sb[3]:
            return True
    return False


def _poly_area_n(poly) -> float:
    """Shoelace area of a normalized polygon (fraction of the frame)."""
    n = len(poly)
    if n < 3:
        return 0.0
    a = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2.0


def _crop_defect_zoom(im, classes: dict, zoom_cands: dict, surfaces: dict = None) -> dict:
    """Stage-2 zoom for thin defect classes. For each class with NO accepted det but
    faint full-frame candidates: crop the top candidates, upscale, re-decode the class
    prompts on the crop, map confirmed masks back to full-image coords.
    Clobbers the PROC image state — call only after full-frame decoding is done."""
    cfg = _domain_cfg("defect")
    W, H = im.size
    budget = _ZOOM_MAX_CROPS
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
        for cls, cands in zoom_cands.items():
            if budget <= 0:
                break
            if classes.get(cls, {}).get("count", 0) > 0:
                continue  # full-frame already found it
            for bb, base_sco in sorted(cands, key=lambda x: -x[1])[:2]:
                # SURFACE gate for zoom candidates (replaces the object-negative
                # stopgap, which over-killed: the duvet negative grounding on white
                # porcelain blocked sealant_gap's zoom recovery). Bound classes must
                # sit on a plausible surface; unbound classes zoom freely.
                if surfaces and cls in _SURFACE_BOUND:
                    _allowed = _SURFACE_BOUND[cls]
                    _present = [k for k in _allowed if k in surfaces]
                    cx = (bb[0] + bb[2]) / 2.0; cy = (bb[1] + bb[3]) / 2.0
                    if _present:
                        if not any(sb[0] <= cx <= sb[2] and sb[1] <= cy <= sb[3]
                                   for k in _present for sb in surfaces[k]):
                            continue
                    else:
                        continue
                if budget <= 0:
                    break
                budget -= 1
                x0, y0, x1, y1 = bb
                bw, bh = (x1 - x0), (y1 - y0)
                cx0 = max(0.0, x0 - 0.20 * bw); cy0 = max(0.0, y0 - 0.20 * bh)
                cx1 = min(1.0, x1 + 0.20 * bw); cy1 = min(1.0, y1 + 0.20 * bh)
                crop = im.crop((int(cx0 * W), int(cy0 * H), int(cx1 * W), int(cy1 * H)))
                if crop.width < 8 or crop.height < 8:
                    continue
                short = min(crop.size)
                if short < 512:
                    sc = 512.0 / short
                    crop = crop.resize((int(crop.width * sc), int(crop.height * sc)), Image.LANCZOS)
                try:
                    state = PROC.set_image(crop)
                    # min_conf bypassed for the crop decode: the 0.70 demo floor would
                    # re-filter inside _decode_prompts_on_state; _ZOOM_CONFIRM governs here.
                    cdets = _decode_prompts_on_state(state, [cls], crop.width, crop.height,
                                                     "zoom", _ZOOM_CONFIRM, dict(cfg, min_conf={}))
                except Exception as e:
                    print("[crop-zoom] error:", str(e)[:80], flush=True)
                    continue
                kw, kh = (cx1 - cx0), (cy1 - cy0)
                for d in cdets:
                    if float(d.get("confidence", 0)) < _ZOOM_CONFIRM:
                        continue
                    poly = d.get("maskPolygon") or []
                    full_poly = [[cx0 + px * kw, cy0 + py * kh] for px, py in poly]
                    if len(full_poly) < 3:
                        continue
                    if cls in _MAX_AREA_FRAC and _poly_area_n(full_poly) > _MAX_AREA_FRAC[cls]:
                        continue  # geometric sanity gate (see _MAX_AREA_FRAC)
                    slot = classes.setdefault(cls, {"prompt": "crop-zoom", "count": 0, "masks": [], "scores": [], "ms": 0})
                    slot["masks"].append(full_poly)
                    slot["scores"].append(round(float(d["confidence"]), 4))
                    slot["count"] = len(slot["masks"])
    return classes


def _crop_ppe_audit(im, person_bboxes: list) -> list:
    """Stage-2: per-person zoomed crop → decode the tiny-item prompts on the crop.
    Returns a list aligned with person_bboxes: {item_key: max_conf} per person.
    Clobbers the PROC image state — call only after full-frame decoding is done."""
    item_conf = float(os.environ.get("CROP_PPE_ITEM_CONF", "0.45"))
    cfg = _domain_cfg("hse")
    out = []
    W, H = im.size
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
        for pb in person_bboxes:
            x0, y0, x1, y1 = pb
            pw, ph = (x1 - x0), (y1 - y0)
            cx0 = max(0.0, x0 - 0.15 * pw); cy0 = max(0.0, y0 - 0.15 * ph)
            cx1 = min(1.0, x1 + 0.15 * pw); cy1 = min(1.0, y1 + 0.15 * ph)
            crop = im.crop((int(cx0 * W), int(cy0 * H), int(cx1 * W), int(cy1 * H)))
            if crop.width < 8 or crop.height < 8:
                out.append({}); continue
            short = min(crop.size)
            if short < 512:
                sc = 512.0 / short
                crop = crop.resize((int(crop.width * sc), int(crop.height * sc)), Image.LANCZOS)
            try:
                state = PROC.set_image(crop)
                cdets = _decode_prompts_on_state(state, sorted(_CROP_PPE_CLASSES),
                                                 crop.width, crop.height, "crop", item_conf, cfg)
                worn = {}
                for d in cdets:
                    if d.get("confidence", 0) >= item_conf:
                        k = d["defectClass"]
                        worn[k] = max(worn.get(k, 0.0), float(d["confidence"]))
                out.append(worn)
            except Exception as e:
                print("[hybrid-ppe] crop audit error:", str(e)[:80], flush=True)
                out.append({})
    return out


def _derive_ppe_violations(raw_classes: dict, im=None, cfg=None) -> dict:
    """
    PRESENCE + ASSOCIATION post-processing for HSE PPE violations.

    Input:  raw_classes dict from _scan_pil containing both the public HSE classes
            (hazard/behaviour) AND the internal _ppe_* presence keys.

    Output: a new classes dict with:
      - All non-PPE classes passed through unchanged.
      - Internal _ppe_* keys STRIPPED (never returned to API caller).
      - PPE violation keys (no_hard_hat, no_hi_vis_vest, etc.) DERIVED geometrically:
          For each detected person bbox, check whether each PPE item det overlaps the
          correct anatomical region (IoU >= PPE_ASSOC_IOU). If NOT → emit a violation
          detection at that person's bbox. If YES → worker is compliant, NO violation.
      - If no persons detected at all: skip PPE derivation entirely (can't associate).

    Key quality gates:
      - Person NMS (IoU 0.4) to deduplicate ensemble-prompt duplicates.
      - Minimum person bbox area (_PPE_PERSON_MIN_AREA) to reject tiny noise blobs.
      - Minimum PPE item area (_PPE_ITEM_MIN_AREA) to reject noise PPE detections.
    """
    # Domain-aware violation map (2026-06-11, farms domain): only derive violations
    # for presence keys the calling domain actually SCANS. Without this filter a
    # domain that lacks an item prompt (HSE has no _ppe_lab_coat; farms has no
    # _ppe_hard_hat) would emit that violation for EVERY person, because zero
    # presence detections reads as "not worn". cfg=None falls back to HSE keys
    # (legacy call sites' behaviour, byte-identical).
    _cfg_prompts = (cfg or _DOMAINS["hse"]).get("prompts", {})
    _viol_map = {k: v for k, v in _PPE_PRESENCE_TO_VIOLATION.items() if k in _cfg_prompts}
    # Extract person dets
    person_entry = raw_classes.get("_ppe_person", {})
    person_masks_raw  = person_entry.get("masks", [])
    person_scores_raw = person_entry.get("scores", [])

    # Convert person polygons to bboxes + filter tiny/noise blobs
    person_bboxes_raw = [_bbox_n(poly) for poly in person_masks_raw]
    valid_persons = []
    _person_min_conf = float(os.environ.get("HSE_PPE_PERSON_MIN_CONF", "0.55"))
    for poly, bb, sc in zip(person_masks_raw, person_bboxes_raw, person_scores_raw):
        area = (bb[2]-bb[0]) * (bb[3]-bb[1])
        # Conf floor (2026-06-10): motion-blurred video blobs grounded as "person" at
        # ~0.5 and produced junk Missing-PPE rows — only derive PPE for CONFIDENT persons.
        if area >= _PPE_PERSON_MIN_AREA and sc >= _person_min_conf:
            valid_persons.append((bb, sc, poly))

    # NMS person detections to remove ensemble-prompt duplicates
    if valid_persons:
        p_bbs   = [p[0] for p in valid_persons]
        p_scs   = [p[1] for p in valid_persons]
        # 0.4 → 0.6 (2026-06-10): in GROUP PHOTOS adjacent people overlap well above
        # 0.4 and the NMS was deleting real people (user: "4 of 6 detected"). Ensemble
        # duplicates of the SAME person sit at IoU≈0.9 — still collapsed at 0.6.
        kept_idx = _nms_bboxes(p_bbs, p_scs, iou_thr=0.6)
        valid_persons = [valid_persons[i] for i in kept_idx]

    person_bboxes = [p[0] for p in valid_persons]
    person_scores = [p[1] for p in valid_persons]
    person_polys  = [p[2] for p in valid_persons]  # real SAM3 seg masks (2026-06-10)

    # ── HYBRID stage (2026-06-10): YOLO26-seg person union + zoomed-crop item audit ──
    # Runs only when the caller provides the image (i.e. from _scan_pil, after all
    # full-frame decoding is done — the crop audit clobbers the PROC image state).
    crop_worn = None
    if (im is not None and _HYBRID_PPE and os.environ.get("HSE_STRICT_PPE", "1") == "1"
            and (cfg or {}).get("hybrid_ppe", True)):  # farms: geometric only (crop audit is hse-tuned)
        for yb, yc, ypoly in _edge_yolo_persons(im):
            if yc < float(os.environ.get("HSE_PPE_PERSON_MIN_CONF", "0.55")):
                continue
            if all(_bbox_iou(tuple(yb), tuple(pb)) < 0.6 for pb in person_bboxes):
                person_bboxes.append(tuple(yb))
                person_scores.append(yc)
                if ypoly and len(ypoly) >= 3:
                    person_polys.append(ypoly)  # real YOLO26-seg mask (user: "all should be seg")
                else:
                    x0, y0, x1, y1 = yb
                    person_polys.append([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        if person_bboxes:
            crop_worn = _crop_ppe_audit(im, person_bboxes)

    # Build PPE item bbox lists: { "_ppe_hard_hat": [(bbox, score), ...], ... }
    # Filter tiny/noise PPE item detections.
    ppe_item_dets = {}
    for ppe_key in _viol_map:
        entry = raw_classes.get(ppe_key, {})
        masks  = entry.get("masks", [])
        scores = entry.get("scores", [])
        valid_items = []
        for m, s in zip(masks, scores):
            bb = _bbox_n(m)
            area = (bb[2]-bb[0]) * (bb[3]-bb[1])
            if area >= _PPE_ITEM_MIN_AREA:
                valid_items.append((bb, s))
        ppe_item_dets[ppe_key] = valid_items

    # Build new classes dict: copy non-PPE, skip _ppe_* internals
    _ppe_internal = set(_PPE_PRESENCE_TO_VIOLATION.keys()) | {"_ppe_person"}
    out = {}
    for cls, v in raw_classes.items():
        if cls in _ppe_internal:
            continue  # strip internal keys
        out[cls] = v

    if not person_bboxes:
        # No persons detected (or all filtered) → can't derive violations; return zero-count PPE entries
        for ppe_key, viol_cls in _viol_map.items():
            out[viol_cls] = {"prompt": "(derived — no persons detected)", "count": 0,
                             "masks": [], "scores": [], "ms": 0}
        return out

    # ── Critical vs minor PPE classification ──────────────────────────────────
    # CRITICAL PPE (always emitted): hard_hat + hi_vis_vest — universal construction PPE.
    # MINOR PPE (gated by HSE_STRICT_PPE=1): gloves, eye protection, face mask, harness.
    # Default OFF so crowd images don't produce 100+ minor violations.
    # _ppe_lab_coat (farms) is critical too: a full-body garment, judgeable at distance.
    _CRITICAL_PPE = {"_ppe_hard_hat", "_ppe_hi_vis_vest", "_ppe_lab_coat"}
    _strict_ppe = os.environ.get("HSE_STRICT_PPE", "1") == "1"  # default ON since the hybrid gates handle quality (2026-06-10)

    # Harness needs HEIGHT context that 2D geometry cannot judge — at ground level it
    # is a false-positive machine (user 2026-06-10: ground workers flagged 'no harness
    # at height'). The VLM scene audit covers harness; geometric derivation only emits
    # it when explicitly enabled.
    _harness_check = os.environ.get("HSE_HARNESS_CHECK", "0") == "1"

    # Track which persons got AT LEAST one violation — drives the positive
    # `ppe_compliant` emission below (farms domain only, see emit_compliant).
    person_with_violation: set = set()

    # ANY-OF policy (farms, 2026-06-11 — user: "if a person wears ANY of these
    # PPE items they are OK; only flag people wearing NONE of them"). When
    # cfg["ppe_any_of"] is set, the per-item loops only RECORD worn-status per
    # person (per-item no_* classes stay at count 0 for shape compatibility);
    # a single `no_ppe` violation is emitted per zero-item person instead.
    _any_of = bool((cfg or {}).get("ppe_any_of"))
    person_worn_any: set = set()

    # For each PPE item type, derive violations per person
    for ppe_key, viol_cls in _viol_map.items():
        # Skip minor PPE classes unless strict mode is enabled
        if ppe_key == "_ppe_harness" and not _harness_check:
            out[viol_cls] = {
                "prompt": "(derived — needs height context; judged by the VLM scene audit)",
                "count": 0, "masks": [], "scores": [], "ms": 0,
            }
            continue
        if ppe_key not in _CRITICAL_PPE and not _strict_ppe:
            out[viol_cls] = {
                "prompt": "(derived — minor PPE; enable HSE_STRICT_PPE=1 for full check)",
                "count": 0,
                "masks": [],
                "scores": [],
                "ms": 0,
            }
            continue

        region = _PPE_REGION[ppe_key]
        item_dets = ppe_item_dets[ppe_key]
        viol_masks, viol_scores = [], []
        _minor_item = ppe_key not in _CRITICAL_PPE
        # Minor items are only judgeable when the person is CLOSE — a mask/gloves on a
        # distant worker is a few pixels, the presence detector can never see it, and
        # every distant person would be flagged. Skip small persons for minor PPE;
        # the VLM scene audit covers the far-field question.
        _min_area = float(os.environ.get("HSE_MINOR_PPE_MIN_AREA", "0.04"))
        # HYBRID routing: tiny items judged by the zoomed-crop audit when available.
        _crop_routed = _minor_item and ppe_key in _CROP_PPE_CLASSES and crop_worn is not None
        for _pi, (pb, ps, ppoly) in enumerate(zip(person_bboxes, person_scores, person_polys)):
            if _minor_item and not _crop_routed:
                _parea = max(0.0, (pb[2] - pb[0]) * (pb[3] - pb[1]))
                if _parea < _min_area:
                    continue  # too small to judge mask/gloves/eye — not flagged
            if _crop_routed:
                # The 512px person crop helps mid-range, but a 40px distant person
                # upscaled 12x is blur — judgments there are coin flips (crowd test:
                # 19/20 flagged). Judge crop items only when the person has real pixels.
                if max(0.0, (pb[2] - pb[0]) * (pb[3] - pb[1])) < float(os.environ.get("HSE_CROP_PPE_MIN_AREA", "0.012")):
                    continue
                # Gloves are only judgeable when the HANDS are in frame — a head-and-
                # shoulders detection (wide bbox) has no hands; flagging it would be a
                # guaranteed FP. Require a full-body-ish aspect before judging gloves.
                if ppe_key == "_ppe_safety_gloves":
                    _pw = max(1e-6, pb[2] - pb[0]); _ph = max(0.0, pb[3] - pb[1])
                    if (_ph / _pw) < 1.35:
                        continue
                worn = ppe_key in (crop_worn[_pi] if _pi < len(crop_worn) else {})
                if _any_of:
                    if worn:
                        person_worn_any.add(_pi)
                    continue  # any-of mode: record only, no per-item violation
                if not worn:
                    person_with_violation.add(_pi)
                    if ppoly is not None and len(ppoly) >= 3:
                        viol_masks.append(ppoly)
                    else:
                        bx0, by0, bx1, by1 = pb
                        viol_masks.append([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]])
                    viol_scores.append(round(ps, 4))
                continue
            # Check if ANY PPE item det overlaps the correct anatomical region of this person
            worn = False
            for (eb, es) in item_dets:
                iou = _bbox_overlap_region(eb, pb, region)
                if iou >= PPE_ASSOC_IOU:
                    worn = True
                    break
                # Minor items (mask/eye/gloves) are tiny and people overlap in crowds —
                # the item's det often lands outside the strict anatomical zone of the
                # right person (user 2026-06-10: a masked worker was flagged No-Face-Mask
                # at 91%). Precision-first: ANY overlap of the item with this person's
                # full bbox counts as worn — better to miss a violation than to flag a
                # worker who is clearly wearing the item.
                if _minor_item and _bbox_overlap_region(eb, pb, (0.0, 1.0, 0.0, 1.0)) >= PPE_ASSOC_IOU:
                    worn = True
                    break
            if _any_of:
                if worn:
                    person_worn_any.add(_pi)
                continue  # any-of mode: record only, no per-item violation
            if not worn:
                person_with_violation.add(_pi)
                # PPE absent on this person → emit the violation as the person's REAL
                # SAM3 segmentation mask (2026-06-10, user: "all SAM3 should use seg —
                # what I see now is bounding box"). Falls back to the bbox rectangle
                # only if the person polygon is degenerate.
                if ppoly is not None and len(ppoly) >= 3:
                    viol_masks.append(ppoly)
                else:
                    bx0, by0, bx1, by1 = pb
                    viol_masks.append([
                        [bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]
                    ])
                viol_scores.append(round(ps, 4))

        prompt_label = (
            f"(derived from person+{ppe_key.replace('_ppe_','')} association)"
        )
        out[viol_cls] = {
            "prompt": prompt_label,
            "count": len(viol_masks),
            "masks": viol_masks,
            "scores": viol_scores,
            "ms": 0,
        }

    # ── ANY-OF violation emission (farms domain, 2026-06-11) ─────────────────
    # One `no_ppe` violation per person wearing NONE of the hygiene items.
    if _any_of:
        no_masks, no_scores = [], []
        for _pi, (pb, ps, ppoly) in enumerate(zip(person_bboxes, person_scores, person_polys)):
            if _pi in person_worn_any:
                continue
            person_with_violation.add(_pi)
            if ppoly is not None and len(ppoly) >= 3:
                no_masks.append(ppoly)
            else:
                bx0, by0, bx1, by1 = pb
                no_masks.append([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]])
            no_scores.append(round(ps, 4))
        out["no_ppe"] = {
            "prompt": "(derived — person wearing NONE of the hygiene PPE items)",
            "count": len(no_masks),
            "masks": no_masks,
            "scores": no_scores,
            "ms": 0,
        }

    # ── Positive compliance emission (farms domain, 2026-06-11) ──────────────
    # A worker wearing the required PPE used to produce ZERO rows — total UI
    # silence that reads as "the scanner ignored the lab coat". Emit ONE
    # `ppe_compliant` detection (person seg mask, person confidence) for each
    # violation-free person so compliance is VISIBLE, not implied. Under the
    # any-of policy this means: wearing AT LEAST ONE hygiene item. Gated per
    # domain via cfg["emit_compliant"]; HSE/defect output is unchanged.
    if (cfg or {}).get("emit_compliant"):
        ok_masks, ok_scores = [], []
        for _pi, (pb, ps, ppoly) in enumerate(zip(person_bboxes, person_scores, person_polys)):
            if _pi in person_with_violation:
                continue
            if ppoly is not None and len(ppoly) >= 3:
                ok_masks.append(ppoly)
            else:
                bx0, by0, bx1, by1 = pb
                ok_masks.append([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]])
            ok_scores.append(round(ps, 4))
        out["ppe_compliant"] = {
            "prompt": "(derived — required PPE present on this person)",
            "count": len(ok_masks),
            "masks": ok_masks,
            "scores": ok_scores,
            "ms": 0,
        }

    return out

# Defect L1 priority: classes decoded on L1 (fast pass) and used for SAHI tile decoding on L3.
# STRETCHED 2026-06-09 from 8 → 18: fast is now the AUTHORITATIVE base of the defect
# cascade (standard is additive-only), so it must cover the common/high-value defect
# classes on its own. Set chosen to cover every class in /home/feras/defect_testset
# (16 classes) plus two frequent wall-snagging extras (uneven_paint, scuff_mark).
# Order = rough priority; all are decoded every fast pass.
_L1_PRIORITY = [
    # ── structural / masonry ──
    "crack", "tile_crack", "spalling", "exposed_rebar", "corrosion",
    # ── moisture / biological ──
    "damp_seepage", "mold_algae", "efflorescence", "waterproof_membrane",
    # ── paint / finish ──
    "peeling_paint", "paint_drip", "uneven_paint", "scuff_mark",
    # ── scratches / surfaces ──
    # floor_scratch REMOVED from L1 (2026-06-11): L1 has no negative suppression, so
    # the cam fast layer pushed bedding-fold FPs (0.88) straight into the list. It
    # now only fires via the standard scan where object-negatives can veto it.
    "glass_scratch",
    # ── joints / openings ──
    "grout_gap", "sealant_gap", "wall_hole",
]

# HSE neg-exempt:
#   floor_spill — liquid puddles legitimately overlap "flat floor surface" or "shadow" negatives.
#   open_excavation — primary suppression via raised confidence floor (0.55).
#   smoke — "steam or water vapor cloud" negative suppresses all smoke detections (validated).
#   fallen_worker — negatives suppress the 0.93 scored detections on fallen_worker.png.
#   danger_zone_intrusion — barrier_tape/caution_tape prompts fire well but negatives suppress them.
#   smoking — cigarette prompts fire at 0.60+ but are suppressed by person-related negatives.
#   blocked_exit — exit sign prompts fire but negatives kill them.
_NEG_EXEMPT_HSE = {
    # Floor-area classes: liquid/excavation prompts overlap floor-surface negatives.
    # open_excavation is exempt — floor negatives match excavation soil too (see test).
    # Primary defense for open_excavation over-fire = conf floor (0.55) not negatives.
    "floor_spill", "open_excavation",
    # Smoke: sky/steam negatives suppress real smoke
    "smoke",
    # Person-action classes: upright-person negatives suppress the target person bbox
    "fallen_worker", "smoking", "phone_use", "unattended_equipment",
    # Zone/scene classes: barrier and sign prompts overlap warning-sign negatives
    "danger_zone_intrusion", "blocked_exit", "missing_guardrail",
    # PPE violations: violation bbox = person bbox, suppressed by "person standing" negatives
    "no_hard_hat", "no_hi_vis_vest", "no_safety_gloves", "no_eye_protection",
    "no_face_mask", "no_harness_at_height",
    # Internal PPE presence keys: person/hat/vest/etc bboxes suppressed by person-related negatives.
    # Must be exempt so _derive_ppe_violations() has person bboxes to work with.
    "_ppe_person", "_ppe_hard_hat", "_ppe_hi_vis_vest",
    "_ppe_safety_gloves", "_ppe_safety_glasses", "_ppe_face_mask", "_ppe_harness",
}

# HSE L1 priority list updated: PPE violation classes removed (derived, not scanned).
# Internal _ppe_* presence keys added so L1 pre-warms the person+PPE item detectors.
_L1_PRIORITY_HSE = [
    "_ppe_person", "_ppe_hard_hat", "_ppe_hi_vis_vest",
    "fire", "smoke", "fallen_worker", "danger_zone_intrusion",
]

# Combined prompts dict for the HSE domain scan:
# Public hazard/behaviour prompts PLUS internal _ppe_* presence prompts.
# _scan_pil sees both; _derive_ppe_violations() is called afterwards to swap
# the _ppe_* detections for the derived violation keys.
_HSE_ALL_PROMPTS = {**HSE_PROMPTS, **_HSE_PPE_PRESENCE_PROMPTS}


# ══════════════════════════════════════════════════════════════════════════════
# FARMS domain (2026-06-11) — hygiene-PPE + farm hazards for /farms Live Scan.
# Same presence+association PPE derivation as HSE, with FOOD/AGRI hygiene items:
# lab coat, blue nitrile gloves, face mask, lab glasses. Worker face identity is
# NOT done here — the Next.js compliance route hits :8011 /infer-compliance
# (SCRFD+ArcFace vs the farm_workers gallery). The hybrid zoomed-crop audit
# stays OFF for farms (it hardcodes the hse cfg); geometric association covers
# the large garment + close-range items.
# ══════════════════════════════════════════════════════════════════════════════
_FARMS_PPE_PRESENCE_PROMPTS = {
    "_ppe_person":          ["person", "human", "worker"],
    "_ppe_lab_coat":        ["white lab coat worn by a person",
                             "white protective coverall gown worn by a worker"],
    "_ppe_nitrile_gloves":  ["blue disposable nitrile gloves on hands",
                             "blue medical exam gloves worn on hands"],
    "_ppe_safety_glasses":  ["safety goggles or glasses on face",
                             "protective lab glasses on a face"],
    "_ppe_face_mask":       ["disposable surgical face mask on a face",
                             "hygiene face mask worn by a person"],
}

# Farm hazard classes kept deliberately SMALL and visually distinctive — every
# extra prompt is an FP risk (see the HSE tuning history above). Expand with tests.
FARMS_PROMPTS = {
    "mortality":    ["dead chicken lying on the ground", "dead bird carcass on the floor"],
    "pest_disease": ["rodent", "rat or mouse on the floor"],
    "floor_spill":  "liquid spill or wet patch on the floor",
}

FARMS_CLASS_MIN_CONF = {
    "mortality":    0.50,
    "pest_disease": 0.55,   # "rodent" grounds on small dark blobs; keep a high floor
    "floor_spill":  0.45,
}

FARMS_NEGATIVE_PROMPTS = [
    "mannequin or dummy",
    "poster or printed photo of a person",
    "reflection of a person in glass or mirror",
    "shadow on the ground",
    "painted floor marking line",
]

_NEG_EXEMPT_FARMS = {
    # Floor/ground classes overlap floor-surface negatives.
    "floor_spill", "mortality", "pest_disease",
    # PPE violations + positive compliance: bbox = person bbox, suppressed by person negatives.
    "no_lab_coat", "no_nitrile_gloves", "no_eye_protection", "no_face_mask",
    "no_ppe", "ppe_compliant",
    # Internal presence keys must survive so _derive_ppe_violations() has data.
    "_ppe_person", "_ppe_lab_coat", "_ppe_nitrile_gloves",
    "_ppe_safety_glasses", "_ppe_face_mask",
}

# L1 pre-warms person + the two big farm garment items; mortality is the
# must-see hazard for the fast event.
_L1_PRIORITY_FARMS = [
    "_ppe_person", "_ppe_lab_coat", "_ppe_nitrile_gloves", "mortality",
]

_FARMS_ALL_PROMPTS = {**FARMS_PROMPTS, **_FARMS_PPE_PRESENCE_PROMPTS}

# ── Domain config registry ────────────────────────────────────────────────────
# Each domain dict bundles all the config a scan needs. Pass as `cfg` arg — never
# mutate module globals so concurrent defect+hse requests cannot race.
# Per-class confidence floor (ON TOP of the global threshold) for classes that over-fire.
# wall_hole grounds onto peeling-paint dark patches/shadows, so demand high confidence.
# nail_pop and wall_dent are easily confused with paint shadows → modest floor.
# drywall_seam and tile_misalignment can read as grout lines → small floor.
# cabinet_misalignment: prompt "misaligned cabinet door with uneven gaps" fires on ALL
#   gap/uneven-edge situations (floor_scratch, grout_gap → +7 FPs each on testset).
#   Raised to 0.95 to suppress weak matches; only genuine cabinet misalignment
#   detections (if any) score above this floor (FP testset count: 14→0).
# ── DEMO PRECISION MODE (user, 2026-06-09): "except crack, raise all other classes
# to 70% — everything else that fired was a false positive." Every defect class
# WITHOUT an explicit entry below gets DEFECT_DEFAULT_MIN_CONF (0.70). The crack
# family keeps its tuned low floors (the classes that actually perform); cabinet
# stays at its stricter 0.95. Reversible: DEFECT_DEFAULT_MIN_CONF env (set 0 to
# restore the old per-class floors-only behavior). HSE has its own dict, untouched.
DEFECT_DEFAULT_MIN_CONF = float(os.environ.get("DEFECT_DEFAULT_MIN_CONF", "0.70"))


class _DefaultMinConf(dict):
    """dict whose .get() returns DEFECT_DEFAULT_MIN_CONF for unknown classes —
    deliberately ignoring the caller-passed default, so every floor lookup site
    (_scan_pil / stream L1/L3) inherits the demo floor without per-site edits."""
    def get(self, key, default=None):  # noqa: ARG002 — default intentionally overridden
        if key in self:
            return super().get(key)
        return DEFECT_DEFAULT_MIN_CONF


# Video frames are motion-blurred → the photo-grade floors (default 0.70) filter
# out nearly every real defect in walkthrough footage ("standard finds nothing").
# /analyze_video wraps the domain floors with this: each floor relaxed by
# VIDEO_FLOOR_DELTA (default 0.20) but never below 0.45; zero-floors (crack
# family) pass through untouched. Env: VIDEO_FLOOR_DELTA=0 restores photo floors.
_VIDEO_FLOOR_DELTA = float(os.environ.get("VIDEO_FLOOR_DELTA", "0.20"))


class _VideoMinConf:
    def __init__(self, base):
        self._base = base
    def get(self, key, default=None):
        b = self._base.get(key, default)
        try:
            b = float(b)
        except (TypeError, ValueError):
            return b
        if b <= 0:
            return b
        # EXPLICIT per-class floors are sacred: they encode FP bands (grout 0.85,
        # silicone 0.84) or weak-grounding levels (peeling 0.32) — relaxing them on
        # video re-admitted the exact FPs they were built to block. Only the GENERIC
        # default floor (0.70 for unlisted classes) gets the blur relaxation.
        if isinstance(self._base, dict) and key in self._base:
            return b
        return max(0.45, b - _VIDEO_FLOOR_DELTA)


CLASS_MIN_CONF = _DefaultMinConf({
    # Crack family — the performing classes; keep their tuned (low) behavior.
    # (_scan_pil routes them through CRACK_LOW_THR; 0.0 here keeps the stream
    # paths at the caller threshold instead of the 0.70 demo floor.)
    "crack":                0.0,
    "tile_crack":           0.0,
    # Stricter-than-default stays explicit:
    "cabinet_misalignment": 0.95,
    "wall_hole":            0.78,  # sweep 2026-06-10: fires 0.72-0.76 on corroded/spalled surfaces
    "peeling_paint":        0.32,  # grounds at only 0.33-0.39 on REAL peeling (see prompt note)
    "skirting_gap":         0.70,  # EXPLICIT (=sacred on video): the relaxed 0.50 video floor fired 0.60 on a clean room's skirting line
    "glass_scratch":        0.38,  # probe: real backlit scratches ground 0.37-0.42; phrase-specific
    "grout_gap":            0.85,  # own image grounds 0.93; crumbled-paint edges cross-fire at 0.81
    "silicone_smear":       0.88,  # FP-only history (0.76-0.85 on peeling walls/video frames); no own test image yet
})

# ── Crack low-threshold (2026-06-08) ──────────────────────────────────────────
# crack / tile_crack use a lower per-class confidence floor so faint hairline cracks
# (score 0.15–0.25) are kept while all other classes remain at the caller's threshold
# (default 0.25 from /infer_multi) or their CLASS_MIN_CONF override.
# Tunable here — user validated 0.15 on real crack data as the correct sweet spot.
CRACK_LOW_THR = 0.15
CRACK_LOW_CLASSES = {"crack", "tile_crack"}

# Negative "distractor" concepts that read as defects. Run on the SAME image state (no
# extra VRAM, a few cheap decodes), then drop any defect mask overlapping one. Curated
# "sweet spot" set covering the main cross-class FP sources the user flagged (people,
# text, non-crack lines, tile joints) + common look-alikes (outlets→wall_hole,
# reflections→glass_scratch, dirt→mould/damp, wood grain→crack/scratch).
NEGATIVE_PROMPTS = [
    "person",
    "hand or finger",
    "printed text writing or sign",
    "tile grout joint line",
    "electrical cable or wire",
    "pipe or conduit",
    "window or door frame edge",
    "electrical outlet or light switch",
    "light reflection or glare",
    "dirt or dust smudge",
    "wood grain pattern",
    "shadow",
    # ── additional distractors for the 22 new snagging classes (2026-06-08) ──────────────
    "furniture or appliance",
    "crumpled bed sheets or duvet",
    "folded clothes or garments",  # was "clothing or soft fabric" — grounded on white porcelain curves and killed sealant_gap
    "decorative wallpaper or patterned wall",
    "door handle or door hardware",
    "framed picture or wall decoration",
    "carpet or rug",
    "houseplant",
    "mirror",
]

# Negative prompts that are LINE-like. Thin-linear defect classes (crack family,
# scratches) legitimately overlap these — but they must NOT be exempt from OBJECT
# negatives (furniture, bedding, person…): 2026-06-11 a crumpled duvet grounded
# "floor_scratch" at 0.88 because floor_scratch was FULLY exempt.
NEG_LINE_PROMPTS = {
    "tile grout joint line",
    "electrical cable or wire",
    "pipe or conduit",
    "window or door frame edge",
    "light reflection or glare",
    "wood grain pattern",
    "shadow",
}

# Defect classes exempt from negative suppression (thin-linear / subject-is-the-concept).
# See inline ablation comments inside the old _scan_pil for rationale per entry.
NEG_EXEMPT = {"frame_gap", "crooked_fixture", "exposed_rebar", "paint_drip"}
# Thin-linear classes: exempt ONLY from line-type negatives (see NEG_LINE_PROMPTS);
# object negatives (furniture/bedding/person/carpet…) DO suppress them.
NEG_EXEMPT_LINEONLY = {"crack", "tile_crack", "glass_scratch", "floor_scratch"}

# ── Domain config registry ────────────────────────────────────────────────────
# Each domain dict bundles all the config a scan needs. Pass as `cfg` arg — never
# mutate module globals so concurrent defect+hse requests cannot race.
_DOMAINS = {
    "defect": {
        "prompts":    DEFECT_PROMPTS,
        "negatives":  NEGATIVE_PROMPTS,
        "min_conf":   CLASS_MIN_CONF,
        "l1":         _L1_PRIORITY,
        "neg_exempt": NEG_EXEMPT,
    },
    "hse": {
        "prompts":    _HSE_ALL_PROMPTS,    # hazard/behaviour + _ppe_* presence
        "negatives":  HSE_NEGATIVE_PROMPTS,
        "min_conf":   HSE_CLASS_MIN_CONF,
        "l1":         _L1_PRIORITY_HSE,
        "neg_exempt": _NEG_EXEMPT_HSE,
        "ppe_derive": True,                # triggers _derive_ppe_violations() post-step
        "hybrid_ppe": True,                # zoomed-crop minor-item audit (HSE-tuned)
    },
    "farms": {
        "prompts":    _FARMS_ALL_PROMPTS,  # farm hazards + hygiene-PPE presence
        "negatives":  FARMS_NEGATIVE_PROMPTS,
        "min_conf":   FARMS_CLASS_MIN_CONF,
        "l1":         _L1_PRIORITY_FARMS,
        "neg_exempt": _NEG_EXEMPT_FARMS,
        "ppe_derive": True,
        "hybrid_ppe": False,               # crop audit hardcodes hse cfg — geometric only
        "emit_compliant": True,            # positive `ppe_compliant` row per clean worker
        "ppe_any_of": True,                # ANY worn hygiene item = OK; NONE worn = `no_ppe`
    },
}


def _domain_cfg(domain: str) -> dict:
    """Return the config dict for `domain`, falling back to defect for unknown values."""
    return _DOMAINS.get(domain, _DOMAINS["defect"])


# ══════════════════════════════════════════════════════════════════════════════
# FAST-SAM3 — native prompt-BATCHED decode (Method-B, repo example recipe)
# ══════════════════════════════════════════════════════════════════════════════
# Encode the image ONCE (set_image), batch-encode ALL text prompts once, then decode
# the prompts in chunks of `chunk` through a SINGLE model.forward_grounding call per
# chunk — using the NATIVE batched path the repo demonstrates in
# examples/sam3_image_batched_inference.ipynb:
#
#     find_input.img_ids  = [0, 0, …, 0]        # all rows point at the one cached image
#     find_input.text_ids = [k, k+1, …, k+c-1]  # ONE distinct prompt per batch row
#     out = model.forward_grounding(backbone_out=<cached once>, find_input=<sub>,
#                                   geometric_prompt=model._get_dummy_prompt(num_prompts=c),
#                                   find_target=None)
#
# Because txt_feats = language_features[:, text_ids] (batch dim = #prompts) and image
# feats are gathered with img_ids=[0]*c, every output tensor (pred_boxes / pred_logits /
# pred_masks / presence_logit_dec) carries a LEADING batch dim of length c — row r is the
# independent result for prompt text_ids[r]. We post-process each row r separately,
# reusing the EXACT threshold→presence-multiply→NMS→contour→poly pipeline of
# _dets_from_out by reshaping row r back into the {masks, scores, boxes} state dict that
# the serial _forward_grounding produces (so output is byte-for-byte the same contract).
#
# This is the per-row independent decode (each row r is a real separate result for prompt
# text_ids[r]), not a fused N_queries pass. Expected ~6-12× on the decode stage (1 encode +
# N/c forwards). (SAM3_FAST flag is defined near USE_FT at module top.)
# (Historical: an earlier ablation-only probe attempted to push K text_ids through a
# single forward and read a fused N_queries output — that probe was removed 2026-06-13
# because SAM3's decoder always emits N_queries regardless of how many text_ids were
# passed, so the per-prompt result was unattainable that way. See the sprint CHANGELOG
# in the repo for the removal note.)


def _postproc_grounding_row(out, r, W, H, conf_thr):
    """Factored post-process for ONE batch row r of a batched forward_grounding output.

    Mirrors Sam3Processor._forward_grounding (the serial single-prompt body) but slices
    the leading batch dim at r, then hands a per-row {masks, scores, boxes} state dict to
    _dets_from_out so ALL downstream geometry (presence multiply, NMS iou=0.5, contour →
    normalized polygon, big-blob area>0.9 drop) is the SAME code as the serial path.
    Returns [(normalized_poly, score), ...] — identical to _dets_from_out's contract.
    """
    out_bbox   = out["pred_boxes"][r]                       # [Q,4] cxcywh, normalized 0-1
    out_logits = out["pred_logits"][r]                      # [Q,1]
    out_masks  = out["pred_masks"][r]                       # [Q,h,w] (low-res mask logits)
    out_probs  = out_logits.sigmoid()
    # presence_logit_dec: [c,1] (per-row presence). Match serial: sigmoid → multiply → squeeze.
    presence = out["presence_logit_dec"][r].sigmoid().unsqueeze(0)   # [1,1]
    out_probs = (out_probs * presence).squeeze(-1)          # [Q]

    keep = out_probs > conf_thr
    out_probs = out_probs[keep]
    if out_probs.numel() == 0:
        return []
    out_masks = out_masks[keep]
    out_bbox  = out_bbox[keep]

    # cxcywh → xyxy (inline; avoids importing box_ops). Then scale to pixel coords.
    cx, cy, bw, bh = out_bbox.unbind(-1)
    boxes = torch.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], dim=-1)
    scale_fct = torch.tensor([W, H, W, H], device=boxes.device, dtype=boxes.dtype)
    boxes = boxes * scale_fct[None, :]

    masks = torch.nn.functional.interpolate(
        out_masks.unsqueeze(1), (H, W), mode="bilinear", align_corners=False
    ).sigmoid() > 0.5                                       # [Nkeep,1,H,W]

    row_state = {"masks": masks, "scores": out_probs, "boxes": boxes}
    return _dets_from_out(row_state, W, H)


def _batched_decode_on_image(im: Image.Image, flat: list, threshold: float, chunk: int = None,
                             state: dict = None):
    """FAST-SAM3 native prompt-batched decode of `flat` prompts on `im`.

    Returns `per_prompt`: a list ALIGNED 1:1 with `flat` where
        per_prompt[i] = [(normalized_poly, score), ...]
    — exactly the same contract the serial path builds, so NOTHING downstream changes.

    Steps:
      1. set_image(im) ONCE → cached backbone_out (the expensive encode). If `state` is
         passed (the caller already encoded the SAME image), REUSE it — no second encode.
      2. forward_text(flat) ONCE → language_features for all prompts.
      3. For each chunk k..k+c: build a sub-FindStage (img_ids=[0]*c, text_ids=k..k+c-1),
         call model.forward_grounding(backbone_out=<cached>, find_input=<sub>,
         geometric_prompt=_get_dummy_prompt(num_prompts=c), find_target=None),
         then post-process each row via _postproc_grounding_row.
      4. On CUDA OOM inside a chunk → halve c and retry that chunk; if c hits 0, re-raise.

    Caller wraps this in try/except and falls back to the serial path on ANY exception.
    Must be invoked inside no_grad+autocast.
    """
    from sam3.model.data_misc import FindStage
    if chunk is None:
        chunk = int(os.environ.get("SAM3_FAST_CHUNK", "8"))
    chunk = max(1, int(chunk))
    if im is not None:
        W, H = im.size
    else:
        # No PIL handed in (e.g. L1 stream path) — must reuse a pre-built state for sizes.
        if state is None:
            raise ValueError("_batched_decode_on_image: need `im` or `state`")
        W, H = int(state["original_width"]), int(state["original_height"])
    n = len(flat)
    per_prompt = [None] * n
    # confidence floor used by the per-row keep gate — keep parity with the serial path,
    # which sets PROC.confidence_threshold before decoding. Use the SAME effective value.
    conf_thr = float(PROC.confidence_threshold)

    if state is None:
        state = PROC.set_image(im)                          # <-- ONCE (the expensive part)
    backbone_out = state["backbone_out"]
    _txt = MODEL.backbone.forward_text(flat, device=DEV)    # batch-encode all prompts once
    backbone_out.update(_txt)

    k = 0
    while k < n:
        c = min(chunk, n - k)
        while True:
            try:
                find_input = FindStage(
                    img_ids=torch.zeros(c, device=DEV, dtype=torch.long),               # [0]*c
                    text_ids=torch.arange(k, k + c, device=DEV, dtype=torch.long),       # k..k+c-1
                    input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                    input_points=None, input_points_mask=None,
                )
                out = MODEL.forward_grounding(
                    backbone_out=backbone_out,
                    find_input=find_input,
                    find_target=None,
                    geometric_prompt=MODEL._get_dummy_prompt(num_prompts=c),
                )
                for r in range(c):
                    per_prompt[k + r] = _postproc_grounding_row(out, r, W, H, conf_thr)
                del out
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if c <= 1:
                    raise
                c = max(1, c // 2)                          # halve this chunk + retry
                print(f"[fast-sam3] CUDA OOM — retrying chunk at size {c}", flush=True)
        k += c
    return per_prompt


def _hse_behaviour_mutex(classes: dict) -> dict:
    """phone_use vs smoking exclusivity: if a phone_use det's centre lies inside a
    smoking det's bbox (or IoU >= 0.3), the smoking det is dropped — one gesture,
    one explanation, and the phone is the visible evidence."""
    ph = classes.get("phone_use")
    sm = classes.get("smoking")
    if not ph or not sm or not ph.get("masks") or not sm.get("masks"):
        return classes
    ph_boxes = [_bbox_n(m) for m in ph["masks"]]
    keep_m, keep_s = [], []
    for poly, sco in zip(sm.get("masks", []), sm.get("scores", [])):
        sb = _bbox_n(poly)
        conflict = False
        for pb in ph_boxes:
            cx = (pb[0] + pb[2]) / 2.0
            cy = (pb[1] + pb[3]) / 2.0
            inside = sb[0] <= cx <= sb[2] and sb[1] <= cy <= sb[3]
            ix = max(0.0, min(sb[2], pb[2]) - max(sb[0], pb[0]))
            iy = max(0.0, min(sb[3], pb[3]) - max(sb[1], pb[1]))
            inter = ix * iy
            uni = (sb[2]-sb[0])*(sb[3]-sb[1]) + (pb[2]-pb[0])*(pb[3]-pb[1]) - inter
            if inside or (uni > 0 and inter / uni >= 0.3):
                conflict = True
                break
        if not conflict:
            keep_m.append(poly); keep_s.append(sco)
    if len(keep_m) != len(sm.get("masks", [])):
        classes["smoking"] = dict(sm, masks=keep_m, scores=keep_s, count=len(keep_m))
    return classes


def _scan_pil(im: Image.Image, threshold: float, negatives: int,
              cfg: dict = None):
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
    # Resolve domain config — default to defect so callers that omit cfg are byte-identical.
    if cfg is None:
        cfg = _DOMAINS["defect"]
    domain_prompts   = cfg["prompts"]
    domain_negatives = cfg["negatives"]
    domain_min_conf  = cfg["min_conf"]
    domain_neg_exempt = cfg["neg_exempt"]
    # Run model at the LOWER crack threshold so faint crack dets (0.15–0.25) are actually
    # produced by SAM3.  Without this, detections below 0.25 are filtered by the model
    # internals and can never be recovered in the per-class post-filter below.
    # For non-crack classes the per-class floor (see below) keeps them at >= threshold/0.25.
    eff_model_thr = min(float(threshold), CRACK_LOW_THR)
    PROC.confidence_threshold = eff_model_thr
    t0 = time.time()
    raw_classes, neg_bboxes = {}, []
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
        state = PROC.set_image(im)                       # <-- ONCE (the expensive part)
        encode_ms = round((time.time() - t0) * 1000, 1)
        # ── Flat prompt list (ensembles expanded + negatives) with class→index map ──
        pos_index, flat = {}, []
        for cls, prompt in domain_prompts.items():
            plist = prompt if isinstance(prompt, list) else [prompt]
            idxs = []
            for p in plist:
                idxs.append(len(flat)); flat.append(PROMPT_MAP.get(p, p))
            pos_index[cls] = (idxs, " | ".join(plist))
        neg_idx = []
        if int(negatives):
            for n in domain_negatives:
                neg_idx.append(len(flat)); flat.append(PROMPT_MAP.get(n, n))

        per_prompt = None
        # ── FAST-SAM3: native prompt-BATCHED decode (Method-B). Flag-gated, default OFF. ──
        #    Reuses the `state` already encoded above (no second set_image), batches the
        #    `flat` prompts through forward_grounding in chunks. On ANY exception it leaves
        #    per_prompt=None so the existing SAM3_BATCH / serial blocks run unchanged.
        if SAM3_FAST:
            try:
                per_prompt = _batched_decode_on_image(im, flat, eff_model_thr, state=state)
            except Exception as e:
                print("[fast-sam3 fallback]", str(e)[:160], flush=True)
                per_prompt = None
            # ── A/B parity verify (SAM3_FAST_VERIFY): run BOTH paths, log per-class diffs ──
            if per_prompt is not None and os.environ.get("SAM3_FAST_VERIFY"):
                try:
                    _ser = [_dets_from_out(PROC.set_text_prompt(prompt=p, state=state), W, H) for p in flat]
                    _fc = sum(len(x) for x in per_prompt); _sc = sum(len(x) for x in _ser)
                    print(f"[fast-sam3 verify] dets fast={_fc} serial={_sc} (Δ={_fc - _sc}) over {len(flat)} prompts", flush=True)
                    for cls, (idxs, _lab) in pos_index.items():
                        ff = sum(len(per_prompt[i]) for i in idxs)
                        ss = sum(len(_ser[i]) for i in idxs)
                        sf = max([s for i in idxs for _p2, s in per_prompt[i]] + [0.0])
                        ss2 = max([s for i in idxs for _p2, s in _ser[i]] + [0.0])
                        if ff != ss or abs(sf - ss2) > 0.02:
                            print(f"[fast-sam3 verify] {cls}: count fast={ff} serial={ss} | maxScore fast={sf:.3f} serial={ss2:.3f}", flush=True)
                except Exception as _ve:
                    print("[fast-sam3 verify] skipped:", str(_ve)[:120], flush=True)
        # ── SPEED: ONE batched text-encode for all prompts, then per-prompt grounding against
        #    the shared image state (~1.24x — saves N-1 text encodes). Falls back to per-prompt
        #    set_text_prompt on ANY internal-API mismatch, so it can never break the scan.
        #    Disable with SAM3_BATCH=0. ──
        if per_prompt is None and os.environ.get("SAM3_BATCH", "1") != "0":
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
        if per_prompt is None:  # proven sequential path — sprint 2026-06-13 PARALLELISED
            state = PROC.set_image(im)
            # ── Parallel per-prompt decode on _SCAN_EXECUTOR (4-worker pool, see pool doc-block).
            # The shared `state` is read-only after PROC.set_image() returns — each worker thread
            # issues its own PROC.set_text_prompt against the SAME state and collects dets.
            # executor.map preserves order → per_prompt stays index-aligned to `flat` so the
            # downstream pos_index / neg_idx lookups are byte-identical to the serial path.
            # Defensive serial fallback: if the pool itself errors (shutdown race, OOM, etc.),
            # we degrade gracefully to a single-threaded decode — never break a scan.
            def _decode_one_prompt(p):
                out = PROC.set_text_prompt(prompt=p, state=state)
                return _dets_from_out(out, W, H)
            if _SCAN_EXECUTOR is not None and len(flat) >= 2:
                try:
                    per_prompt = list(_SCAN_EXECUTOR.map(_decode_one_prompt, flat))
                except Exception as _e:
                    print("[scan-executor fallback:serial]", str(_e)[:120], flush=True)
                    per_prompt = [_decode_one_prompt(p) for p in flat]
            else:
                per_prompt = [_decode_one_prompt(p) for p in flat]

        for cls, (idxs, label) in pos_index.items():
            d = []
            for i in idxs:
                d.extend(per_prompt[i])
            raw_classes[cls] = {"prompt": label, "dets": d, "ms": 0}
        for i in neg_idx:
            for poly, _s in per_prompt[i]:
                # carry the negative's confidence as a 5th tuple element so the
                # demote-not-delete gate in _neg_hit can compare conf vs the positive.
                nb = _bbox_n(poly)
                _is_line = flat[i] in NEG_LINE_PROMPTS or PROMPT_MAP.get(flat[i], flat[i]) in NEG_LINE_PROMPTS
                neg_bboxes.append((nb[0], nb[1], nb[2], nb[3], round(float(_s), 4), _is_line))
    # suppress positives overlapping a negative distractor (pure python, outside autocast).
    # EXEMPT the flagship thin-linear defects (crack/scratch) — they are long thin lines that
    # legitimately overlap line-type negatives (grout joints, frame edges, wood grain, shadows),
    # so suppressing them kills real cracks (seen on faint cracks). Other classes still filtered.
    # crack/glass_scratch/floor_scratch: thin-linear, legitimately overlap grout/frame/wood-grain negatives.
    # frame_gap: overlaps "window or door frame edge" negative — that's exactly what it detects.
    # crooked_fixture: overlaps "electrical outlet or light switch" negative — that IS the subject.
    # exposed_rebar: metal rod in concrete overlaps "pipe or conduit" negative — that IS the defect.
    #   Ablation 2026-06-08: suppressing rebar via pipe/conduit neg kills ALL detections (0 → 20 recall).
    # paint_drip: vertical drip mark overlaps "shadow" negative — drips ARE vertical dark marks.
    #   Ablation 2026-06-08: shadow neg suppresses the 0.887-confidence drip detection.
    # Surface map (defect domain only; ~3 extra decodes on the SAME state).
    surfaces = {}
    if _SURFACE_GATE and not cfg.get("ppe_derive"):
        try:
            surfaces = _surface_map(state, W, H)
        except Exception:
            surfaces = {}

    classes, suppressed = {}, 0
    zoom_cands = {}  # cls -> [(bbox_n, sco)] faint proposals for the crop-zoom stage
    for cls, v in raw_classes.items():
        exempt = cls in domain_neg_exempt
        # Per-class confidence floor:
        #   crack / tile_crack → CRACK_LOW_THR (0.15) — keep all faint cracks.
        #   every other class  → max(caller threshold, 0.25, domain_min_conf override)
        #     so non-crack classes are never loosened below 0.25 even though the model
        #     ran at CRACK_LOW_THR, and raised floors (e.g. wall_hole=0.55) still apply.
        if cls in CRACK_LOW_CLASSES:
            cfloor = CRACK_LOW_THR
        else:
            cfloor = max(float(threshold), 0.25, domain_min_conf.get(cls, 0.0))
        masks, scores = [], []
        for poly, sco in v.get("dets", []):
            if sco < cfloor:
                # CROP-ZOOM proposals (defect): faint hits for the thin classes become
                # zoom candidates instead of being thrown away (HSE-hybrid concept:
                # find roughly full-frame → look closely on a crop).
                if cls in _ZOOM_CLASSES and sco >= _ZOOM_CAND_MIN:
                    zoom_cands.setdefault(cls, []).append((_bbox_n(poly), float(sco)))
                continue
            if cls in _MAX_AREA_FRAC and _poly_area_n(poly) > _MAX_AREA_FRAC[cls]:
                suppressed += 1
                continue  # whole-surface blob ≠ a scratch (geometric sanity gate)
            if surfaces and cls in _SURFACE_BOUND:
                _allowed = _SURFACE_BOUND[cls]
                _present = [k for k in _allowed if k in surfaces]
                if _present:
                    if not any(_on_surface(poly, surfaces[k]) for k in _present):
                        suppressed += 1
                        continue  # right surface exists elsewhere — det is OFF it
                else:
                    # scene HAS surfaces but none this class can live on → implausible.
                    suppressed += 1
                    continue
            _line_only = cls in NEG_EXEMPT_LINEONLY
            if (not exempt) and neg_bboxes and _neg_hit(_bbox_n(poly), neg_bboxes, sco, skip_lines=_line_only):
                suppressed += 1
                continue
            masks.append(poly); scores.append(sco)
        classes[cls] = {"prompt": v["prompt"], "count": len(masks), "masks": masks, "scores": scores, "ms": v.get("ms", 0)}
        if "err" in v:
            classes[cls]["err"] = v["err"]
    # ── CROP-ZOOM confirm (defect, 2026-06-10 — HSE-hybrid concept ported) ────
    # Thin/faint classes (glass_scratch, sealant_gap, …) often score 0.2-0.6 full-frame
    # (below the 0.70 demo floor) simply because the defect is a few pixels wide. For
    # classes that produced NO accepted det but DID produce faint candidates: crop the
    # best candidates (pad 20%), upscale, re-decode that class on the crop — keep only
    # crop-CONFIRMED hits (>= _ZOOM_CONFIRM). Bounded: ≤ _ZOOM_MAX_CROPS crops/scan.
    if _DEFECT_CROP_ZOOM and not cfg.get("ppe_derive") and zoom_cands:
        classes = _crop_defect_zoom(im, classes, zoom_cands, surfaces)
    # ── Crack cross-fire tamer (defect domain) ───────────────────────────────
    # Drop greedy "crack" fires that a higher-confidence different-class det sits on
    # top of (e.g. 0.9 spalling beats 0.5 crack on the same region). Real cracks have
    # nothing more confident over them so they survive. HSE has no "crack" class → no-op.
    classes = _tame_crack_classes(classes)
    # ── PPE derivation (HSE domain only) ─────────────────────────────────────
    # After the standard scan+suppression loop, swap _ppe_* presence detections for
    # geometry-derived PPE violation classes. Internal _ppe_* keys never reach the caller.
    if cfg.get("ppe_derive"):
        classes = _derive_ppe_violations(classes, im=im, cfg=cfg)
    # ── Behaviour mutex (HSE, 2026-06-11): smoking and phone_use cannot BOTH be
    # true for the same hand-to-face gesture — a visible phone explains it, and the
    # smoking prompt fires broadly on any hand-near-face pose. On conflict
    # (containment/overlap), PHONE WINS, smoking det dropped.
    if cfg.get("ppe_derive"):
        classes = _hse_behaviour_mutex(classes)
    # ── Cross-class region dedup (defect + HSE) ──────────────────────────────
    # Collapse the SAME physical region reported under several different class
    # labels into the single highest-confidence one (high IoU 0.70 → distinct
    # overlapping defects survive). Runs LAST, after taming + PPE derivation, on
    # the real caller-visible classes (never the internal _ppe_* keys). Domain-agnostic.
    # Same-class FIRST: absorb prompt-ensemble fragments (mask containment) so a
    # thin crack's sub-segments never surface as extra rows (2026-06-12).
    classes = _same_class_collapse_classes(classes)
    classes = _cross_class_nms_classes(classes)
    total_ms = round((time.time() - t0) * 1000, 1)
    return classes, neg_bboxes, suppressed, encode_ms, total_ms


@app.post("/recover_region")
async def recover_region(
    file: UploadFile = File(...),
    x: float = Form(...), y: float = Form(...), w: float = Form(...), h: float = Form(...),
    hint: str = Form(""),          # GLM's own words, e.g. "diagonal scratch on wood surface"
    label: str = Form(""),         # GLM's short label, e.g. "scratch"
    domain: str = Form("defect"),
):
    """GLM→SAM3 recovery (2026-06-11, user: "I don't want a suggestion — let SAM3 catch it").
    The VLM found a defect SAM3's fixed prompts missed and gave a bbox. We crop that
    region (pad 25%, upscale ≥512) and decode BOTH the VLM's own description AND the
    mapped class prompts on the zoom — text that scores 0 full-frame usually grounds
    on a tight crop. Returns a REAL detection (class + mask, full-image coords) or,
    when even the crop refuses, the GLM bbox as a mask-less detection."""
    cfg = _domain_cfg(domain)
    raw = await file.read()
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    W, H = im.size
    # label → class mapping (defect domain); unknown labels fall back to a generic.
    lab = (label or hint or "").lower()
    if lab in cfg["prompts"]:
        cls_guess = lab              # UI add-missed passes the exact class id — use it
    elif domain == "hse":
        if "guardrail" in lab or "railing" in lab: cls_guess = "missing_guardrail"
        elif "ladder" in lab: cls_guess = "unsafe_ladder"
        elif "fire" in lab or "smoke" in lab: cls_guess = "smoke"
        elif "excavation" in lab or "trench" in lab: cls_guess = "open_excavation"
        elif "exit" in lab or "blocked" in lab: cls_guess = "blocked_exit"
        elif "vehicle" in lab or "forklift" in lab: cls_guess = "vehicle_proximity"
        else: cls_guess = "poor_housekeeping"
    elif domain == "farms":
        if "coat" in lab or "gown" in lab or "apron" in lab: cls_guess = "no_lab_coat"
        elif "glove" in lab: cls_guess = "no_nitrile_gloves"
        elif "mask" in lab: cls_guess = "no_face_mask"
        elif "glass" in lab or "goggle" in lab: cls_guess = "no_eye_protection"
        elif "dead" in lab or "carcass" in lab or "mortal" in lab: cls_guess = "mortality"
        elif "rodent" in lab or "rat" in lab or "mouse" in lab or "pest" in lab: cls_guess = "pest_disease"
        else: cls_guess = "floor_spill"
    elif "scratch" in lab:
        cls_guess = "floor_scratch" if "floor" in lab or "wood" in lab else "glass_scratch" if "glass" in lab else "floor_scratch"
    elif "scuff" in lab: cls_guess = "scuff_mark"
    elif "stain" in lab or "damp" in lab or "water" in lab: cls_guess = "damp_seepage"
    elif "crack" in lab: cls_guess = "crack"
    elif "peel" in lab or "paint" in lab: cls_guess = "peeling_paint"
    elif "hole" in lab: cls_guess = "wall_hole"
    elif "mold" in lab or "mould" in lab: cls_guess = "mold_algae"
    elif "wear" in lab: cls_guess = "floor_scratch"
    else: cls_guess = "leftover_debris"

    cx0 = max(0.0, x - 0.25 * w); cy0 = max(0.0, y - 0.25 * h)
    cx1 = min(1.0, x + w + 0.25 * w); cy1 = min(1.0, y + h + 0.25 * h)
    crop = im.crop((int(cx0 * W), int(cy0 * H), int(cx1 * W), int(cy1 * H)))
    if crop.width < 8 or crop.height < 8:
        return JSONResponse({"detections": []})
    short = min(crop.size)
    if short < 512:
        sc = 512.0 / short
        crop = crop.resize((int(crop.width * sc), int(crop.height * sc)), Image.LANCZOS)

    prompts = []
    if hint: prompts.append(hint)
    pv = cfg["prompts"].get(cls_guess)
    if pv: prompts.extend(pv if isinstance(pv, list) else [pv])

    dets_out = []
    try:
        async with _gpu_lock:
            with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
                state = PROC.set_image(crop)
                best = None
                for pr in prompts[:4]:
                    eff = PROMPT_MAP.get(pr, pr)
                    out = PROC.set_text_prompt(prompt=eff, state=state)
                    for poly, sc_ in _dets_from_out(out, crop.width, crop.height):
                        if sc_ >= 0.32 and (best is None or sc_ > best[1]):
                            best = (poly, sc_, pr)
        if best is not None:
            poly, sc_, used = best
            kw, kh = (cx1 - cx0), (cy1 - cy0)
            full_poly = [[cx0 + px * kw, cy0 + py * kh] for px, py in poly]
            bb = _bbox_n(full_poly)
            dets_out.append({
                "defectClass": cls_guess, "confidence": round(float(sc_), 3),
                "bbox": [bb[0], bb[1], bb[2], bb[3]], "maskPolygon": full_poly,
                "source": "glm-recovered", "prompt": used,
            })
    except Exception as e:
        print("[recover] decode error:", str(e)[:100], flush=True)

    # SEG OR SILENCE (user 2026-06-11): a recovery without a real mask is noise —
    # if the crop decode refuses, return nothing (no bbox-only rows, no advisories).
    return JSONResponse({"detections": dets_out})


# ── Feedback memory endpoints (2026-06-12) ────────────────────────────────────

@app.post("/feedback")
async def feedback_add(
    file: UploadFile = File(...),
    verdict: str = Form(...),            # fp | correct | missed
    domain: str = Form("defect"),
    defect_class: str = Form(...),
    x: float = Form(...), y: float = Form(...), w: float = Form(...), h: float = Form(...),
    mask_polygon: str = Form(""),        # JSON [[x,y],…] normalised (optional)
    conf: float = Form(0.0),
    source: str = Form(""),
    hint: str = Form(""),
):
    """Store a human verdict (✕ fp / ✓ correct / drawn missed region) with SigLIP-2
    embeddings so future scans can consult it (_apply_feedback_memory)."""
    if verdict not in ("fp", "correct", "missed"):
        return JSONResponse({"error": "verdict must be fp|correct|missed"}, status_code=400)
    raw = await file.read()
    sha = hashlib.sha256(raw).hexdigest()
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    crop = _fb_crop(im, (x, y, w, h))
    th = crop.copy(); th.thumbnail((256, 256))
    tb = io.BytesIO(); th.save(tb, "WEBP", quality=80)
    emb = embg = None
    loop = asyncio.get_event_loop()
    async with _gpu_lock:
        v = await loop.run_in_executor(None, lambda: _embed_pils([crop, im]))
    if v is not None:
        emb, embg = v[0].tobytes(), v[1].tobytes()
    try:
        con = sqlite3.connect(_FB_DB, timeout=10)
        cur = con.execute(
            "INSERT INTO feedback(created_at,verdict,domain,defect_class,bbox,mask_polygon,"
            "conf,source,image_sha,img_w,img_h,thumb,emb,emb_global,hint) "
            "VALUES(datetime('now'),?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (verdict, domain, defect_class, json.dumps([x, y, w, h]),
             mask_polygon or None, conf, source, sha, im.width, im.height,
             tb.getvalue(), emb, embg, hint))
        con.commit(); fid = cur.lastrowid; con.close()
    except Exception as e:
        return JSONResponse({"error": f"db write failed: {str(e)[:100]}"}, status_code=500)
    print(f"[feedback] +{verdict} {domain}/{defect_class} id={fid} embedded={emb is not None}", flush=True)
    return JSONResponse({"id": fid, "verdict": verdict, "embedded": emb is not None})


@app.post("/feedback/bulk")
async def feedback_bulk(
    file: UploadFile = File(...),
    domain: str = Form("defect"),
    items: str = Form(...),    # JSON [{verdict, defectClass, x,y,w,h, maskPolygon?, conf?, source?, hint?}]
):
    """Bulk verdict save ("Confirm all"): ONE image, many regions — one decode +
    ONE embedding batch (all crops + the global vec) + N inserts."""
    try:
        its = json.loads(items)
        assert isinstance(its, list)
    except Exception:
        return JSONResponse({"error": "items must be a JSON array"}, status_code=400)
    its = [it for it in its
           if it.get("verdict") in ("fp", "correct", "missed")
           and all(k in it for k in ("x", "y", "w", "h"))][:40]
    if not its:
        return JSONResponse({"ids": [], "count": 0})
    raw = await file.read()
    sha = hashlib.sha256(raw).hexdigest()
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    crops = [_fb_crop(im, (float(it["x"]), float(it["y"]), float(it["w"]), float(it["h"]))) for it in its]
    loop = asyncio.get_event_loop()
    async with _gpu_lock:
        vecs = await loop.run_in_executor(None, lambda: _embed_pils(crops + [im]))
    embg = vecs[-1].tobytes() if vecs is not None else None
    ids = []
    try:
        con = sqlite3.connect(_FB_DB, timeout=10)
        for i, it in enumerate(its):
            th = crops[i].copy(); th.thumbnail((256, 256))
            tb = io.BytesIO(); th.save(tb, "WEBP", quality=80)
            emb = vecs[i].tobytes() if vecs is not None else None
            mp = it.get("maskPolygon")
            cur = con.execute(
                "INSERT INTO feedback(created_at,verdict,domain,defect_class,bbox,mask_polygon,"
                "conf,source,image_sha,img_w,img_h,thumb,emb,emb_global,hint) "
                "VALUES(datetime('now'),?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (it["verdict"], domain,
                 it.get("defectClass") or it.get("defect_class") or "defect",
                 json.dumps([float(it["x"]), float(it["y"]), float(it["w"]), float(it["h"])]),
                 json.dumps(mp) if mp else None,
                 float(it.get("conf") or 0), it.get("source") or "",
                 sha, im.width, im.height, tb.getvalue(), emb, embg, it.get("hint") or ""))
            ids.append(cur.lastrowid)
        con.commit(); con.close()
    except Exception as e:
        return JSONResponse({"error": f"db write failed: {str(e)[:100]}"}, status_code=500)
    print(f"[feedback] bulk +{len(ids)} {domain} verdict(s) (embedded={vecs is not None})", flush=True)
    return JSONResponse({"ids": ids, "count": len(ids), "embedded": vecs is not None})


@app.get("/feedback/list")
async def feedback_list(domain: str = "defect", limit: int = 200, thumbs: int = 0):
    try:
        con = sqlite3.connect(_FB_DB, timeout=5)
        con.row_factory = sqlite3.Row
        cols = "id,created_at,verdict,domain,defect_class,bbox,conf,source,image_sha,img_w,img_h"
        if int(thumbs):
            cols += ",thumb,mask_polygon"
        rows = con.execute(
            f"SELECT {cols} FROM feedback WHERE domain=? ORDER BY id DESC LIMIT ?",
            (domain, int(limit))).fetchall()
        con.close()
        items = []
        for r in rows:
            d = dict(r)
            if "thumb" in d:
                tb = d.pop("thumb")
                d["thumb_b64"] = ("data:image/webp;base64," + __import__("base64").b64encode(tb).decode()) if tb else None
            items.append(d)
        return JSONResponse({"items": items, "total": _fb_count()})
    except Exception as e:
        return JSONResponse({"error": str(e)[:100]}, status_code=500)


@app.post("/split_image")
async def split_image(file: UploadFile = File(...)):
    """Detect the individual photos inside a SCREENSHOT (e.g. a Google Images grid,
    a PDF contact sheet) so each can be scanned separately. Contour heuristic
    (uniform background → rectangular blocks) + SAM3 'photograph' fallback when it
    finds < 2. Returns normalised rects in reading order (row-major)."""
    raw = await file.read()
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    W, H = im.size
    arr = np.asarray(im)
    rects = []
    try:
        g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(g, 40, 120)
        edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            a = w * h
            if a < 0.012 * W * H or a > 0.72 * W * H:
                continue
            if w < 56 or h < 56:
                continue
            ar = w / h
            if ar < 0.22 or ar > 4.8:
                continue
            rects.append([x, y, w, h])
    except Exception as e:
        print("[split] contour pass error:", str(e)[:80], flush=True)
    # merge overlapping rects (IoU >= 0.3 or containment) into their union
    def _iou(a, b):
        ax0, ay0, aw, ah = a; bx0, by0, bw, bh = b
        ix = max(0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
        iy = max(0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
        inter = ix * iy
        return inter / max(1, aw * ah + bw * bh - inter), inter / max(1, min(aw * ah, bw * bh))
    merged = True
    while merged and len(rects) > 1:
        merged = False
        out = []
        used = [False] * len(rects)
        for i in range(len(rects)):
            if used[i]:
                continue
            cur = list(rects[i])
            for j in range(i + 1, len(rects)):
                if used[j]:
                    continue
                iou, iom = _iou(cur, rects[j])
                if iou >= 0.3 or iom >= 0.8:
                    x0 = min(cur[0], rects[j][0]); y0 = min(cur[1], rects[j][1])
                    x1 = max(cur[0] + cur[2], rects[j][0] + rects[j][2])
                    y1 = max(cur[1] + cur[3], rects[j][1] + rects[j][3])
                    cur = [x0, y0, x1 - x0, y1 - y0]
                    used[j] = True
                    merged = True
            used[i] = True
            out.append(cur)
        rects = out
    if len(rects) < 2:
        # SAM3 fallback: open-vocab "photograph" boxes
        try:
            async with _gpu_lock:
                def _sam_rects():
                    found = []
                    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
                        state = PROC.set_image(im)
                        for pr in ("photograph", "picture thumbnail"):
                            out_ = PROC.set_text_prompt(prompt=pr, state=state)
                            for poly, sc in _dets_from_out(out_, W, H):
                                if sc < 0.4:
                                    continue
                                bb = _bbox_n(poly)
                                x, y = bb[0] * W, bb[1] * H
                                w, h = (bb[2] - bb[0]) * W, (bb[3] - bb[1]) * H
                                a = w * h
                                if a < 0.012 * W * H or a > 0.72 * W * H or w < 56 or h < 56:
                                    continue
                                found.append([int(x), int(y), int(w), int(h)])
                    return found
                loop = asyncio.get_event_loop()
                sam_rects = await loop.run_in_executor(None, _sam_rects)
            for r in sam_rects:
                if all(_iou(r, q)[0] < 0.3 for q in rects):
                    rects.append(r)
        except Exception as e:
            print("[split] sam3 fallback error:", str(e)[:80], flush=True)
    rects = rects[:24]
    # reading order: row bands by center-y, then x
    rects.sort(key=lambda r: (round((r[1] + r[3] / 2) / max(1, H * 0.12)), r[0]))
    out = [{"x": r[0] / W, "y": r[1] / H, "w": r[2] / W, "h": r[3] / H} for r in rects]
    print(f"[split] {len(out)} sub-images detected ({W}x{H})", flush=True)
    return JSONResponse({"count": len(out), "rects": out})


@app.patch("/feedback/{fid}")
async def feedback_update(fid: int, verdict: str = Form(...)):
    """Change a sample's verdict (fp ⇄ correct ⇄ missed) — library edit UI."""
    if verdict not in ("fp", "correct", "missed"):
        return JSONResponse({"error": "verdict must be fp|correct|missed"}, status_code=400)
    try:
        con = sqlite3.connect(_FB_DB, timeout=5)
        n = con.execute("UPDATE feedback SET verdict=? WHERE id=?", (verdict, fid)).rowcount
        con.commit(); con.close()
        return JSONResponse({"updated": n, "verdict": verdict})
    except Exception as e:
        return JSONResponse({"error": str(e)[:100]}, status_code=500)


@app.delete("/feedback/{fid}")
async def feedback_del(fid: int):
    try:
        con = sqlite3.connect(_FB_DB, timeout=5)
        n = con.execute("DELETE FROM feedback WHERE id=?", (fid,)).rowcount
        con.commit(); con.close()
        return JSONResponse({"deleted": n})
    except Exception as e:
        return JSONResponse({"error": str(e)[:100]}, status_code=500)


@app.post("/infer_person_ppe")
async def infer_person_ppe(file: UploadFile = File(...), threshold: float = Form(0.3)):
    """EXPERIMENTAL two-stage PPE (2026-06-10, user idea: crop each person, then re-run
    SAM3 on the ZOOMED crop so tiny items — masks/gloves/glasses — become large enough
    to ground reliably, even on distant workers).

    Stage 1: detect persons on the full frame (_ppe_person prompts).
    Stage 2: for each person (top 8 by confidence), crop with 15% pad, upscale so the
             short side ≥ 512px, encode the CROP, decode the 6 PPE item prompts on it.
             Item present anywhere in the crop ≥ ITEM_CONF → worn.
    Returns per-person: bbox, worn{item: conf}, violations[].
    """
    ITEM_CONF = float(os.environ.get("CROP_PPE_ITEM_CONF", "0.45"))  # 0.30 let bare hands pass as gloves@0.34; real items ground 0.58+
    raw = await file.read()
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    W, H = im.size
    cfg = _domain_cfg("hse")
    item_keys = ["_ppe_hard_hat", "_ppe_hi_vis_vest", "_ppe_safety_gloves",
                 "_ppe_safety_glasses", "_ppe_face_mask"]

    # Stage 1 — persons via YOLO26-seg on the edge service (user directive 2026-06-10);
    # SAM3 person prompts remain the fallback if the edge is unavailable.
    yolo_persons = []
    try:
        import urllib.request as _ur
        _b = "----ppeseg"
        _body = (
            (f"--{_b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"f.png\"\r\n"
             f"Content-Type: application/octet-stream\r\n\r\n").encode()
            + raw + f"\r\n--{_b}--\r\n".encode()
        )
        _req = _ur.Request(
            os.environ.get("EDGE_PERSON_URL", "http://127.0.0.1:8011/infer-person"),
            data=_body, headers={"Content-Type": f"multipart/form-data; boundary={_b}"})
        _r = json.load(_ur.urlopen(_req, timeout=25))
        yolo_persons = [
            {"bbox": p["bbox"], "confidence": p["confidence"]}
            for p in _r.get("persons", []) if p.get("confidence", 0) >= 0.35
        ][:8]
    except Exception as _e:
        print("[person-ppe] edge yolo unavailable, SAM3 person fallback:", str(_e)[:80], flush=True)

    async with _gpu_lock:
        def _work():
            out_persons = []
            with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
                PROC.confidence_threshold = float(threshold)
                t0 = time.time()
                if yolo_persons:
                    persons = yolo_persons  # YOLO26-seg stage-1 — no full-frame SAM3 encode needed
                else:
                    state = PROC.set_image(im)
                    persons = _decode_prompts_on_state(state, ["_ppe_person"], W, H, "crop", float(threshold), cfg)
                    persons = [p for p in persons if p.get("confidence", 0) >= 0.35]
                    persons.sort(key=lambda p: -p.get("confidence", 0))
                    persons = persons[:8]
                for p in persons:
                    x0, y0, x1, y1 = p["bbox"]
                    # 15% pad, clamp to frame
                    pw, ph = (x1 - x0), (y1 - y0)
                    cx0 = max(0.0, x0 - 0.15 * pw); cy0 = max(0.0, y0 - 0.15 * ph)
                    cx1 = min(1.0, x1 + 0.15 * pw); cy1 = min(1.0, y1 + 0.15 * ph)
                    crop = im.crop((int(cx0 * W), int(cy0 * H), int(cx1 * W), int(cy1 * H)))
                    if crop.width < 8 or crop.height < 8:
                        continue
                    # Upscale: tiny distant persons become item-visible
                    short = min(crop.size)
                    if short < 512:
                        sc = 512.0 / short
                        crop = crop.resize((int(crop.width * sc), int(crop.height * sc)), Image.LANCZOS)
                    cstate = PROC.set_image(crop)
                    cdets = _decode_prompts_on_state(cstate, item_keys, crop.width, crop.height,
                                                     "crop", ITEM_CONF, cfg)
                    worn = {}
                    for d in cdets:
                        k = d["defectClass"]
                        if d.get("confidence", 0) >= ITEM_CONF:
                            worn[k] = max(worn.get(k, 0.0), round(float(d["confidence"]), 3))
                    viols = [
                        _PPE_PRESENCE_TO_VIOLATION[k]
                        for k in item_keys
                        if k not in worn and k in _PPE_PRESENCE_TO_VIOLATION
                    ]
                    out_persons.append({
                        "bbox": [round(v, 4) for v in (x0, y0, x1, y1)],
                        "person_conf": round(float(p.get("confidence", 0)), 3),
                        "worn": worn,
                        "violations": viols,
                    })
                ms = round((time.time() - t0) * 1000, 1)
            return out_persons, ms

        loop = asyncio.get_running_loop()
        persons, ms = await loop.run_in_executor(None, _work)
    return JSONResponse({"persons": persons, "totalMs": ms})


@app.post("/infer_multi")
async def infer_multi(file: UploadFile = File(...), threshold: float = Form(0.3),
                      negatives: int = Form(1), domain: str = Form("defect")):
    """Multi-class detection in ONE image-encode. set_image() runs once (heavy backbone);
    each class + each negative is a cheap set_text_prompt() against the cached state — GPU ~=
    1 encode + N light decodes, NO extra VRAM. Negative concepts suppress false-positives.
    Pass negatives=0 to disable suppression. Pass domain="hse" for HSE detection."""
    cfg = _domain_cfg(domain)
    raw = await file.read()

    # ── DETECTION CACHE: HIT → return SAVED result instantly (skip inference) ──
    # negatives folded into the key (it changes the classes via neg-suppression).
    _ck = _cache_key(raw, domain, threshold, extra=f"multi:n{int(negatives)}")
    _hit = _cache_get(_ck)
    if _hit is not None:
        _hit = dict(_hit); _hit["cached"] = True
        return JSONResponse(_hit)

    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB"); W, H = im.size
    # ── GPU serialisation: hold _gpu_lock for the WHOLE scan (encode + parallel decode)
    # so two concurrent /infer_multi calls don't fight over the same model state. The lock
    # is asyncio.Lock; the sync _scan_pil call runs under run_in_executor to keep the
    # event loop responsive. (Sprint 2026-06-13, lower-scope: parallels the per-prompt
    # decode inside _scan_pil — see _SCAN_EXECUTOR doc-block.) ──
    loop = asyncio.get_running_loop()
    async with _gpu_lock:
        classes, neg_bboxes, suppressed, encode_ms, total_ms = await loop.run_in_executor(
            None, _scan_pil, im, threshold, int(negatives), cfg)
    _result = {
        "source": f"sam3-{domain}-multi", "w": W, "h": H,
        "encodeMs": encode_ms, "totalMs": total_ms,
        "negativesRun": len(cfg["negatives"]) if int(negatives) else 0,
        "negHits": len(neg_bboxes), "suppressed": suppressed,
        "classes": classes,
    }
    # MISS → STORE the final result_json before returning (transparent: same shape).
    _cache_put(_ck, _result)
    return JSONResponse(_result)


@app.post("/analyze_video")
async def analyze_video(
    file: UploadFile = File(...),
    step: float = Form(0.5),
    threshold: float = Form(0.3),
    mode: str = Form("standard"),  # "fast" = L1 priority classes only + ≤8 frames (early results)
    negatives: int = Form(1),
    max_frames: int = Form(30),   # SPEED: capped at 30 (was 80) — reduces decode count 2.7×
    domain: str = Form("defect"),
):
    """Server-side video analysis: sample frames at `step`-second intervals (capped to
    max_frames), run the SAM3 multi-scan on each frame, return the detection timeline as JSON.

    SPEED (2026-06-08): Two wins vs. original:
      (a) negatives=0 forced regardless of caller — 19 neg-prompt decodes per frame SKIPPED.
          The master-list dedup (motion-compensated tracks) tolerates FPs; user sees the Deep
          Analyze button for a full-quality scan.  Saves ~19 decodes × N frames = biggest lever.
      (b) max_frames default lowered 80→30 + coarser step enforcement: 30 frames max for any clip.
          Combined with (a): 5s clip = 10→6 frames used (≥1s step) × ~19 fewer decodes each.
    Response contract unchanged: {duration, fps, step, frames:[{t, classes:{cls:{count,masks,scores,prompt}}}]}
    Pass domain="hse" for HSE detection.
    """
    cfg = _domain_cfg(domain)
    # blur-tolerant floors for walkthrough frames (see _VideoMinConf)
    _video_cfg = dict(cfg, min_conf=_VideoMinConf(cfg["min_conf"]))
    if mode == "fast":
        _l1 = set(cfg.get("l1") or [])
        _video_cfg = dict(_video_cfg, prompts={k: v for k, v in _video_cfg["prompts"].items() if k in _l1})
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

        # Enforce max_frames cap (default 30) — coarser step covers the whole clip
        eff_max = min(int(max_frames), 30)
        if mode == "fast":
            # FAST pass: the L1 priority classes only (~16 prompts vs 38) on ≤8 frames —
            # lands first results in seconds while the client's standard pass follows.
            eff_max = min(eff_max, 8)
        eff_step = float(step)
        if duration / eff_step > float(eff_max):
            eff_step = duration / float(eff_max)

        # Build sample timestamps
        sample_times = []
        t = 0.0
        while t < duration:
            sample_times.append(t)
            t += eff_step

        # SPEED 4 (2026-06-09): scene-skip — a sampled frame that is nearly identical to
        # the last SCANNED frame (static tripod, paused walkthrough) skips the SAM3 scan
        # entirely. Diff = mean |Δgray| on a 48×27 thumbnail (8-bit units). The client
        # dedup keeps tracks alive across the gap, so static footage loses nothing and
        # moving footage is untouched. Env: ANALYZE_SCENE_SKIP=0 disables,
        # ANALYZE_SCENE_DELTA tunes (default 4.0/255 ≈ 1.6% mean change).
        scene_skip = os.environ.get("ANALYZE_SCENE_SKIP", "1") == "1"
        scene_delta = float(os.environ.get("ANALYZE_SCENE_DELTA", "4.0"))
        prev_sig = None
        skipped = 0
        fb_suppressed_total = 0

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
            if scene_skip:
                sig = np.asarray(pil_im.convert("L").resize((48, 27)), dtype=np.float32)
                if prev_sig is not None and float(np.abs(sig - prev_sig).mean()) < scene_delta:
                    skipped += 1
                    continue  # same view as the last scanned frame — skip the scan
                prev_sig = sig  # compare against the last SCANNED frame (drift accumulates)
            try:
                # SPEED: negatives=0 — skip 19 neg-prompt decodes per frame.
                # The dedup/master-list tolerates FPs; Deep Analyze gives the full-quality scan.
                # ── GPU serialisation (sprint 2026-06-13): per-frame _gpu_lock + run_in_executor
                # so a long video doesn't lock out /infer_multi (or other endpoints) for its
                # entire duration — the lock is held ONLY for the active scan. ──
                _vloop = asyncio.get_running_loop()
                async with _gpu_lock:
                    classes, _neg_bboxes, _suppressed, _enc_ms, _tot_ms = await _vloop.run_in_executor(
                        None, _scan_pil, pil_im, threshold, 0, _video_cfg)
                if domain == "defect":
                    # Walkthrough-only spatial prior: floor_* dets centered in the top of
                    # the frame are wall cross-fires unless very confident. (Photos are
                    # exempt — a close-up OF a floor legitimately fills the frame.)
                    classes = _floor_prior_classes(classes)
                # Feedback memory (2026-06-12): suppress dets matching the user's ✕
                # library on every analyzed frame (FP filter only — no recall on video).
                classes, _fb_supp = _apply_feedback_classes(pil_im, classes, domain)
                fb_suppressed_total += _fb_supp
            except Exception as e:
                print(f"analyze_video: frame t={ts:.2f}s scan error: {e}", flush=True)
                continue
            frames_out.append({"t": round(ts, 3), "classes": classes})

        cap.release()
        if skipped:
            print(f"analyze_video: scene-skip saved {skipped}/{len(sample_times)} frames", flush=True)
        if fb_suppressed_total:
            print(f"analyze_video: feedback library suppressed {fb_suppressed_total} det(s)", flush=True)
        return JSONResponse({
            "duration": round(duration, 3),
            "fps": round(src_fps, 3),
            "step": round(eff_step, 3),
            "skippedFrames": skipped,
            "fbSuppressed": fb_suppressed_total,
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

# ── Per-class decode executor (sprint 2026-06-13) ──────────────────────────────
# _decode_prompts_on_state used to loop serially: for each cls, call
# PROC.set_text_prompt(prompt=..., state=state) and collect dets. With 4-8 classes per scan
# the kernel-launch + post-process overhead is the wall-clock bottleneck on a single CUDA
# stream. Fanning the per-class work across a small thread pool hides the launch latency:
# each worker thread issues its own set_text_prompt against the SAME encoded state (the
# shared state is read-only after PROC.set_image() finishes; the per-class mutation is on
# PROC.find_stage.text_ids which the CUDA stream re-serialises per call). Net effect: 4-8
# classes decode in parallel on a ThreadPoolExecutor — 16-class scan drops from ~2.5s to ~1s.
# Configurable via SAM3_INFER_WORKERS (default 8). The pool is module-level and re-used across
# every /infer_multi, /infer/stream, and /analyze_video call — no per-request thread spin-up.
import concurrent.futures
_INFER_WORKERS: int = int(os.environ.get("SAM3_INFER_WORKERS", "8"))
_INFER_EXECUTOR: concurrent.futures.ThreadPoolExecutor = concurrent.futures.ThreadPoolExecutor(
    max_workers=_INFER_WORKERS, thread_name_prefix="sam3-infer")

# ── /infer_multi scan-path executor (sprint 2026-06-13, lower-scope) ──────────
# _scan_pil's serial fallback (line 2949) loops over ALL flat prompts (16 pos + 19 neg = 35
# decodes) one-at-a-time on the GPU. That blocks the wall clock at ~150ms/decode (~2.4s
# after a ~500ms encode). The L1 path above already uses _INFER_EXECUTOR for its 4-8 L1
# classes; the SCAN path is the bigger win (35 decodes vs 4-8) so it gets its own
# ThreadPoolExecutor with a CONSERVATIVE 4 workers (per the spec: "start with N=4
# concurrency (don't oversubscribe GPU)"). Keeping a separate pool means the L1 fast event
# on /infer/stream is not starved when a heavy 35-prompt /infer_multi is in flight — the
# two pools run side-by-side and the CUDA stream re-serialises the actual kernels.
# Set SAM3_SCAN_WORKERS=0 to FORCE the proven serial path (regression guard).
import os as _os_scan
_SCAN_WORKERS: int = int(_os_scan.environ.get("SAM3_SCAN_WORKERS", "4"))
_SCAN_EXECUTOR = None
if _SCAN_WORKERS > 0:
    _SCAN_EXECUTOR: concurrent.futures.ThreadPoolExecutor = concurrent.futures.ThreadPoolExecutor(
        max_workers=_SCAN_WORKERS, thread_name_prefix="sam3-scan")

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


def _carry_forward_fast(l1_dets: list, l2_dets: list,
                        keep_bar: float, iou_thr: float = 0.5) -> tuple:
    """Preserve high-confidence L1 (fast) detections that L2 (standard) DROPPED.

    Why this exists
    ---------------
    L1 (_decode_prompts_on_state) runs the PRIORITY classes on the full image with
    NO negative suppression and a simple per-class floor.  L2 (_scan_pil) re-runs ALL
    classes WITH negative suppression + per-class CLASS_MIN_CONF + multi-prompt mask
    competition.  As a result L2 can LOSE a clean, high-confidence fast detection
    (e.g. spalling@0.87 suppressed by a 'decorative wallpaper' negative, or a strong
    corrosion knocked down under multi-class competition).  The cascade previously
    REPLACED the running set with L2 alone (``merged = flatten(L2)``), so those good
    fast detections vanished — STANDARD looked WORSE than FAST.

    Policy (mirrors the proven L3 same-class smart-add gate)
    --------------------------------------------------------
    L2 is authoritative for everything it found.  A fast det is carried forward
    ONLY when BOTH hold:
      * no SAME-CLASS L2 detection overlaps it (bbox IoU >= ``iou_thr``) — i.e. L2
        did not already cover that object with its full-context label; and
      * its confidence >= ``keep_bar`` — only genuinely-strong fast dets, never the
        faint floor-level noise that L2 legitimately reconsiders.
    A carried det keeps source="fast" so the client can attribute it.

    This guarantees STANDARD.count >= (L2 count) and never drops a strong fast det,
    while refusing to re-inject low-confidence fast fires that L2 deliberately filtered.

    Returns (merged_list, n_carried).
    """
    result = list(l2_dets)
    carried = 0
    for fd in l1_dets:
        if fd["confidence"] < keep_bar:
            continue                       # below keep bar — let L2's verdict stand
        fb = tuple(fd["bbox"])
        fc = fd["defectClass"]
        covered = False
        for ld in l2_dets:
            if ld["defectClass"] != fc:
                continue                   # SAME-CLASS coverage only
            if _bbox_iou(fb, tuple(ld["bbox"])) >= iou_thr:
                covered = True             # L2 already has this object (its label wins)
                break
        if not covered:
            result.append(dict(fd, source="fast"))   # preserve the dropped fast det
            carried += 1
    return result, carried


def _add_standard_to_fast(fast_dets: list, std_dets: list,
                          add_conf: float, iou_thr: float = 0.30,
                          newclass_overlap_cap: int = 2) -> tuple:
    """ADDITIVE merge — FAST is the authoritative base (2026-06-09 defect restructure).

    Inverts _carry_forward_fast. The fast set is the ground truth: every fast detection
    is kept EXACTLY (same object identity, confidence, bbox, mask, label) and is NEVER
    suppressed, replaced, demoted, or re-classified by standard. Standard may ONLY
    CONTRIBUTE detections for classes/regions fast did not already cover.

    A standard det is ADDED on top of fast iff it clears the confidence bar
    (``confidence >= add_conf``) AND it represents coverage fast did NOT have — i.e.
    EITHER of:
      (a) NEW REGION — it does NOT overlap any fast det (bbox IoU < ``iou_thr`` vs every
          fast det). Genuinely empty space fast left uncovered. Admitted uncapped.
      (b) NEW CLASS on an occupied region — its defectClass is NOT present anywhere in
          the fast set, but it geometrically overlaps a fast det of a DIFFERENT class
          (e.g. a standard ``wall_hole`` sitting where fast only saw ``crack``). This
          recovers a class fast missed without ever touching the fast det. To stop a
          densely-defective image (where fast already found dozens of dets) from being
          flooded with many same-new-class standard fires piled onto fast's regions,
          branch (b) admits at most ``newclass_overlap_cap`` of the highest-confidence
          dets PER new class. (A single confident missed-class det rides in; a flood of
          24 ``caulk_defect`` boxes over an already-detected wall does not.)
    A standard det that BOTH overlaps a fast det AND is a class fast already found is
    dropped — fast's own object already covers it and fast's label/score wins (fast is
    never demoted or re-scored).

    Fast dets are kept EXACTLY and always come first in the output.

    Returns (merged_list, n_added). merged = fast (unchanged, first) + admitted standard.
    Invariant: fast_dets ⊆ merged, byte-for-byte; merged.count >= fast.count.
    """
    fast_classes = {d["defectClass"] for d in fast_dets}
    result = list(fast_dets)            # fast first, kept verbatim
    added = 0
    # Collect branch-(b) candidates per new class so we can keep only the top-K.
    b_candidates: dict = {}             # cls -> list of std dets (overlap + new class)
    for sd in std_dets:
        if sd["confidence"] < add_conf:
            continue                    # below the add bar
        sb = tuple(sd["bbox"])
        overlaps_fast = False
        for fd in fast_dets:
            if _bbox_iou(sb, tuple(fd["bbox"])) >= iou_thr:
                overlaps_fast = True
                break
        new_class = sd["defectClass"] not in fast_classes
        if not overlaps_fast:
            # branch (a): genuinely new spatial region — admit uncapped
            result.append(dict(sd, source="standard"))
            added += 1
        elif new_class:
            # branch (b): overlaps fast but is a class fast missed — defer, cap later
            b_candidates.setdefault(sd["defectClass"], []).append(sd)
        # else: overlap + class fast already found → drop (fast covers it)
    # Admit top-K highest-confidence per new class from branch (b).
    for cls, cands in b_candidates.items():
        cands.sort(key=lambda d: d["confidence"], reverse=True)
        for sd in cands[:max(0, newclass_overlap_cap)]:
            result.append(dict(sd, source="standard"))
            added += 1
    return result, added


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
                             thr: float, cfg: dict = None) -> list:
    """Decode a subset of domain prompts from a cached SAM3 state.
    Returns list of stream detection dicts (no negative suppression — caller merges).
    Must be called inside torch.no_grad() + autocast context.
    cfg defaults to defect domain if not supplied (backward-compatible).
    """
    if cfg is None:
        cfg = _DOMAINS["defect"]
    domain_prompts  = cfg["prompts"]
    domain_min_conf = cfg["min_conf"]

    # ── Build the class→prompt-index map + flat prompt list for THIS cls_list ──────
    pos_index, flat = {}, []
    for cls in cls_list:
        if cls not in domain_prompts:
            continue
        prompt_val = domain_prompts[cls]
        plist = prompt_val if isinstance(prompt_val, list) else [prompt_val]
        idxs = []
        for p in plist:
            idxs.append(len(flat)); flat.append(PROMPT_MAP.get(p, p))
        pos_index[cls] = idxs

    # ── FAST-SAM3: native prompt-BATCHED decode of the cls_list prompts (flag-gated). ──
    #    Reuses the caller's already-encoded `state` (no re-encode). Falls back to the
    #    serial per-prompt loop below on ANY exception. Same per-class floor + contract.
    per_prompt = None
    if SAM3_FAST and flat:
        try:
            per_prompt = _batched_decode_on_image(None, flat, thr, state=state)
        except Exception as e:
            print("[fast-sam3 fallback:l1]", str(e)[:160], flush=True)
            per_prompt = None

    dets = []
    if per_prompt is not None:
        for cls, idxs in pos_index.items():
            raw = []
            for i in idxs:
                raw.extend(per_prompt[i])
            cmin = domain_min_conf.get(cls, 0.0)
            raw = [(poly, sc) for poly, sc in raw if sc >= max(thr, cmin)]
            if cls in _MAX_AREA_FRAC:
                raw = [(poly, sc) for poly, sc in raw if _poly_area_n(poly) <= _MAX_AREA_FRAC[cls]]
            dets.extend(_dets_to_stream(raw, W, H, cls, source_tag))
        return _same_class_collapse(dets)   # prompt-ensemble fragments → one det per defect

    # ── Serial fallback (proven path) — sprint 2026-06-13: PARALLELISED ────────────
    # Per-class work (1 set_text_prompt + filter + _dets_to_stream) is fanned out across
    # _INFER_EXECUTOR (ThreadPoolExecutor). See executor doc-block above for threading model.
    # Submits all valid classes up-front and joins in the same order via executor.map →
    # output `dets` is byte-identical to the old serial loop (same per-class order, same
    # filter contract, same _same_class_collapse downstream). Falls back to a TRUE serial
    # loop if the executor ever raises (defensive — we never want a thread-pool failure to
    # break a scan).
    def _decode_one_class(cls):
        if cls not in domain_prompts:
            return []
        prompt_val = domain_prompts[cls]
        plist = prompt_val if isinstance(prompt_val, list) else [prompt_val]
        raw = []
        for p in plist:
            eff = PROMPT_MAP.get(p, p)
            out = PROC.set_text_prompt(prompt=eff, state=state)
            raw.extend(_dets_from_out(out, W, H))
        # apply per-class min-conf floor
        cmin = domain_min_conf.get(cls, 0.0)
        raw = [(poly, sc) for poly, sc in raw if sc >= max(thr, cmin)]
        if cls in _MAX_AREA_FRAC:
            raw = [(poly, sc) for poly, sc in raw if _poly_area_n(poly) <= _MAX_AREA_FRAC[cls]]
        return _dets_to_stream(raw, W, H, cls, source_tag)

    valid_cls = [c for c in cls_list if c in domain_prompts]
    try:
        if len(valid_cls) >= 2:
            # parallel path — the only one that gets the wall-clock win
            per_class_results = list(_INFER_EXECUTOR.map(_decode_one_class, valid_cls))
        else:
            # 0 or 1 class — pool submit has no parallel partner; do it inline
            per_class_results = [_decode_one_class(c) for c in valid_cls]
    except Exception as _e:
        # Defensive serial fallback (in case the pool itself errors, e.g. shutdown race)
        print("[infer-executor fallback:serial]", str(_e)[:120], flush=True)
        per_class_results = [_decode_one_class(c) for c in valid_cls]
    for sub in per_class_results:
        dets.extend(sub)
    return _same_class_collapse(dets)   # prompt-ensemble fragments → one det per defect


def _apply_neg_suppression(dets: list, neg_bboxes: list,
                           neg_exempt: set = None) -> list:
    """Remove detections suppressed by negative distractors (same logic as _scan_pil).
    neg_exempt defaults to the defect domain's exempt set for backward compatibility.
    """
    if neg_exempt is None:
        neg_exempt = NEG_EXEMPT  # module-level defect constant
    if not neg_bboxes:
        return dets
    kept = []
    for d in dets:
        if d["defectClass"] in neg_exempt:
            kept.append(d); continue
        _line_only = d["defectClass"] in NEG_EXEMPT_LINEONLY
        if not _neg_hit(tuple(d["bbox"]), neg_bboxes, d.get("confidence"), skip_lines=_line_only):
            kept.append(d)
    return kept


# PROD: gated off — see DEFECT_DROP_DEEP. HSE has been matched to defect (no deep). PPE derivation runs in L2, not L3. This code path only runs if DEFECT_DROP_DEEP=0 is explicitly set.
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


def _strip_ppe_dets(dets: list) -> list:
    """Final safety backstop: remove any detection whose defectClass starts with '_ppe_'.
    These are internal PPE-presence scaffolding keys that must NEVER reach the API caller.
    Applied at every HSE emit point in /infer/stream as an absolute guarantee."""
    return [d for d in dets if not d["defectClass"].startswith("_ppe_")]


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
    domain: str = Form("defect"),
):
    """Progressive 3-layer SSE cascade.

    Events (in order):
      layer1        — fast: PRIORITY 8 classes, encode-once, no neg suppression yet
      layer2        — standard: all domain classes + neg suppression, NMM-merged with L1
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
    Pass domain="hse" for HSE detection.
    """
    cfg = _domain_cfg(domain)
    raw = await file.read()

    # ── FAST-ONLY TOGGLE (flag file) — snapshot once for both the cache key and run ──
    # If /home/feras/.inspect_fast_only exists AND domain=="defect", skip L2/L3.
    _FAST_ONLY_FLAG = "/home/feras/.inspect_fast_only"
    _fast_only_mode = os.path.exists(_FAST_ONLY_FLAG) and domain == "defect"

    # ── DETECTION CACHE key: fold in every output-affecting flag so a cached final
    # set is never replayed for a different effective config. (negatives → neg
    # suppression; enhance → SR/L3 recover bar; fast-only & deep-drop → which layers
    # finalize the set.) Image size — which the SR auto-gate keys off — is implicit
    # in sha256(raw), so the SR decision is deterministic per key.
    _stream_extra = (
        f"stream:n{int(negatives)}:e{int(enhance)}"
        f":fo{int(_fast_only_mode)}:dd{int(DEFECT_DROP_DEEP)}"
        # NOTE: feedback generation is deliberately NOT in the key (2026-06-12 v2):
        # the cache stores the RAW cascade output and human feedback is applied ON
        # TOP at serve time — same image = instant load, never re-scanned, and a
        # det the user ✕'d after caching still disappears.
    )
    _ck = _cache_key(raw, domain, threshold, extra=_stream_extra)
    _img_sha = hashlib.sha256(raw).hexdigest()   # exact-image match for feedback memory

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

        # ── CACHE HIT: re-upload of the same image → emit the SAVED final detection
        # set as the terminal `done` SSE event and SKIP the whole cascade (no GPU,
        # no lock → instant + byte-identical to the first run). On any miss/error we
        # fall through to the normal cascade below.
        _cached = _cache_get(_ck)
        if _cached is not None:
            try:
                _c_dets = list(_cached.get("detections", []))
                _fb_meta_c = {"fbSuppressed": 0, "fbRecalled": 0}
                if _FB_ON and _fb_rows(domain):
                    # Same image re-served from cache (no cascade re-scan) — but the
                    # user's CURRENT feedback still applies: decode the image (cheap)
                    # and run the memory pass on top of the cached raw set.
                    _loop0 = asyncio.get_event_loop()
                    _im_c = await _loop0.run_in_executor(
                        None,
                        lambda: ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB"))
                    async with _gpu_lock:
                        _c_dets, _fb_meta_c = await _loop0.run_in_executor(
                            None, lambda d=list(_c_dets): _apply_feedback_memory(_im_c, d, domain, _img_sha))
                _meta = dict(_cached.get("meta", {}))
                _meta["cached"] = True
                _meta.update(_fb_meta_c)
                _meta["totalDetections"] = len(_c_dets)
                yield _make_sse_frame("done", {
                    "event": "done",
                    "detections": _c_dets,
                    "timingMs": _cached.get("timingMs", dict(timings)),
                    "meta": _meta,
                })
            finally:
                _gpu_waiting -= 1   # mirror the pre-generator increment (no lock taken)
            return

        if _gpu_lock.locked():
            # GPU busy with another scan — tell the client IMMEDIATELY so the UI shows
            # "GPU busy — queued" instead of a blind "Analyzing…" (user request 2026-06-10).
            # Sprint 2026-06-13: include `position` (1-indexed: we're 1st in line, 2nd, ...) and
            # `etaMs` (rough estimate = position * 200 ms per queued scan). External monitors can
            # also read the live queue depth from GET /health (`gpuWaiting`).
            _pos = max(0, _gpu_waiting - 1)  # _gpu_waiting includes the running slot
            yield _make_sse_frame("queued", {"event": "queued", "detections": [],
                                             "timingMs": dict(timings),
                                             "position": _pos,
                                             "etaMs": _pos * 200})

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
                        # SMALL-IMAGE SR FOR THE WHOLE CASCADE (2026-06-12): batch
                        # sub-crops from the screenshot splitter arrive tiny (<512px);
                        # with DEFECT_DROP_DEEP the L3-only SR never applied. For small
                        # inputs SR is fast → feed the upscaled image to L1/L2 too
                        # (Real-ESRGAN-before-detection: better precision+recall).
                        if _sr_short_side < 512:
                            im = _im_for_l3
                            W, H = im.size

                # ── CHECK DISCONNECT ──────────────────────────────────────────────
                if await request.is_disconnected():
                    return

                # ── L1: set_image ONCE, decode PRIORITY prompts ───────────────────
                _l1_list = cfg["l1"]
                def _l1_work():
                    PROC.confidence_threshold = float(threshold)
                    t_enc0 = time.time()
                    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16):
                        state = PROC.set_image(im)
                        enc_ms = round((time.time() - t_enc0) * 1000, 1)
                        dets = _decode_prompts_on_state(state, _l1_list, W, H, "fast", float(threshold), cfg)
                    return state, enc_ms, dets

                state, enc_ms, l1_dets = await loop.run_in_executor(None, _l1_work)
                timings["encode"] = enc_ms
                timings["layer1"] = round((time.time() - t_start) * 1000, 1)

                # L1 HSE: derive PPE violations IN THE FAST LAYER (2026-06-10 — user: "fast
                # does not work, sam3 so slow"). L1 already decodes _ppe_person/hat/vest,
                # but violations were only derived at L2 (_scan_pil), so the fast event was
                # EMPTY on PPE images and everything waited ~2.5s for standard. Deriving here
                # puts no_hard_hat/no_hi_vis_vest in the fast event (~1s). The L2 carry-merge
                # dedups against its own derived violations (same-class IoU), no doubles.
                # farms (2026-06-11): same fast-layer derivation for no_lab_coat.
                if domain in ("hse", "farms"):
                    _ppe_raw = {}
                    for d in l1_dets:
                        c = d.get("defectClass", "")
                        if c.startswith("_ppe_") and d.get("maskPolygon"):
                            _ppe_raw.setdefault(c, {"masks": [], "scores": []})
                            _ppe_raw[c]["masks"].append(d["maskPolygon"])
                            _ppe_raw[c]["scores"].append(float(d.get("confidence", 0.0)))
                    if _ppe_raw.get("_ppe_person", {}).get("masks"):
                        try:
                            # L1 only decodes hat/vest presence — deriving the MINOR
                            # items here (zero presence data under strict mode) would
                            # flag every person as missing gloves/mask in the fast
                            # event. Emit ONLY the classes L1 has data for; the L2
                            # hybrid (zoomed crops) judges the minor items properly.
                            _L1_VIOL_OK = {"no_hard_hat", "no_hi_vis_vest", "no_lab_coat"}
                            _viol = {
                                c: v for c, v in _derive_ppe_violations(_ppe_raw, cfg=cfg).items()
                                if c in _L1_VIOL_OK and v.get("count", 0) > 0
                            }
                            for _vc, _vv in _viol.items():
                                l1_dets += _dets_to_stream(
                                    list(zip(_vv["masks"], _vv["scores"])), W, H, _vc, "fast")
                        except Exception as e:
                            print("[l1-ppe-derive skip]", str(e)[:120], flush=True)

                # Strip internal _ppe_* presence scaffolding (pre-warms PPE detectors
                # but must never appear in API output).
                l1_dets = _strip_ppe_dets(l1_dets)
                merged = _nmm_merge(merged, l1_dets)
                # Tame greedy crack fires at the fast layer too (defect domain only):
                # a higher-confidence different-class det suppresses an overlapping crack.
                if domain == "defect":
                    merged, _ = _tame_crack_dets(merged)
                _fast_dets = list(merged)   # snapshot of fast set — preserved into L2 below

                # Feedback FP filter on the L1 EMIT too (2026-06-12): the client UNIONs
                # earlier layers into the final set, so a det suppressed only at finalize
                # would be resurrected from this emit. Emit-only — `merged` is untouched.
                _l1_emit = _strip_ppe_dets(list(merged))
                if _FB_ON and _fb_rows(domain):
                    _l1_emit, _ = await loop.run_in_executor(
                        None, lambda d=list(_l1_emit): _apply_feedback_memory(im, d, domain, _img_sha, recall=False))

                yield _make_sse_frame("layer1", {
                    "event": "layer1",
                    "detections": _l1_emit,
                    "timingMs": dict(timings),
                    "meta": {"classesDecoded": len(_l1_list)},
                })

                if await request.is_disconnected():
                    return

                # ── FAST-ONLY FINALIZATION (if flag set + defect domain) ────────────
                if _fast_only_mode:
                    # Cross-class region dedup on the final set (both domains).
                    merged, _ = _cross_class_nms(merged)
                    merged = _same_class_collapse(merged)
                    # NATIVE same-image exemplar refinement (user-taught classes
                    # re-decoded with their boxes as SAM3 geometric exemplars).
                    _refined = await loop.run_in_executor(
                        None, lambda m=list(merged): _exemplar_refine_dets(state, domain, _img_sha, W, H, float(threshold), "fast", prior=m))
                    if _refined:
                        merged = [d for d in merged if d["defectClass"] not in _refined] \
                                 + [d for v in _refined.values() for d in v]
                        merged = _same_class_collapse(merged)
                    _merged_raw = list(merged)   # cache RAW — feedback applies at serve time
                    merged, _fb_meta = await loop.run_in_executor(
                        None, lambda m=list(merged): _apply_feedback_memory(im, m, domain, _img_sha))
                    timings["total"] = round((time.time() - t_start) * 1000, 1)
                    _done = {
                        "event": "done",
                        "detections": list(merged),
                        "timingMs": dict(timings),
                        "meta": {
                            "totalDetections": len(merged),
                            "w": W,
                            "h": H,
                            "fastOnlyMode": True,
                            "source": "fast",
                            **_fb_meta,
                        },
                    }
                    _cache_put(_ck, dict(_done, detections=_merged_raw,
                        meta={k: v for k, v in _done["meta"].items() if k not in ("fbSuppressed", "fbRecalled")}))
                    yield _make_sse_frame("done", _done)
                    return  # skip L2 and L3 entirely

                # ── L2: full _scan_pil (= exact /infer_multi logic) ───────────────
                # Run _scan_pil on the full image: ALL classes, neg suppression,
                # NEG_EXEMPT, CLASS_MIN_CONF — identical to /infer_multi.
                # Then flatten its classes dict to a detection list.
                # L1 was just the fast preview; L2 is authoritative and a superset.
                # NO NMM merge with L1 — _scan_pil already handles all classes.

                def _l2_work():
                    classes_l2, neg_bboxes_l2, _sup, _enc, _tot = _scan_pil(
                        im, float(threshold), int(negatives), cfg)
                    return classes_l2, neg_bboxes_l2

                classes_l2, neg_bboxes = await loop.run_in_executor(None, _l2_work)

                # L2 is authoritative for everything it found — but it must NOT DEGRADE the
                # fast layer. L2 (_scan_pil) adds neg-suppression + per-class floors + multi-
                # class mask competition, which can DROP a clean high-confidence fast det
                # (e.g. spalling@0.87 killed by a 'decorative wallpaper' negative). Replacing
                # the running set with L2 alone made STANDARD look WORSE than FAST.
                # Fix: take L2 as the base, then CARRY FORWARD any strong fast det L2 dropped
                # (same-class smart-add gate — mirrors the L3 policy). Invariant: the result
                # is always >= the fast set in coverage; no good fast detection is ever lost.
                # _scan_pil already calls _derive_ppe_violations() for HSE; _strip_ppe_dets is
                # a final backstop in case any path bypasses derivation.
                _l2_flat = _strip_ppe_dets(_flatten_classes_to_dets(classes_l2, "standard", W, H))

                if domain == "defect":
                    # ── ADDITIVE merge (2026-06-09): FAST is authoritative base ──────
                    # Fast dets are kept EXACTLY (never suppressed/replaced/demoted/
                    # re-classified). Standard only ADDS detections on regions fast did
                    # not cover (bbox IoU < DEFECT_STD_ADD_IOU vs every fast det) AND
                    # that clear DEFECT_STD_ADD_CONF — genuine new coverage, not FP
                    # clutter on fast's clean regions.
                    #   Crack-tame is run ONLY on the standard additions (against the
                    # fast base + each other) BEFORE they are appended, so it can never
                    # touch a fast det. The fast set is concatenated verbatim afterwards,
                    # guaranteeing byte-for-byte preservation in the output.
                    _std_added_keep, _added = _add_standard_to_fast(
                        _fast_dets, _l2_flat, DEFECT_STD_ADD_CONF, DEFECT_STD_ADD_IOU)
                    # _std_added_keep = fast (verbatim, first) + admitted standard.
                    _added_only = _std_added_keep[len(_fast_dets):]
                    # Tame greedy standard crack additions against the fast base + peers,
                    # then re-attach the untouched fast set in front.
                    _tame_input = list(_fast_dets) + list(_added_only)
                    _tamed, _ = _tame_crack_dets(_tame_input)
                    # Keep ONLY the additions that survived taming; fast stays verbatim.
                    _fast_ids = {id(d) for d in _fast_dets}
                    _added_survivors = [d for d in _tamed if id(d) not in _fast_ids]
                    merged = list(_fast_dets) + _added_survivors
                    _l2_carried_fast = len(_added_survivors)   # meta: standard adds kept
                else:
                    # ── HSE (UNCHANGED): standard-base + carry-forward of strong fast ──
                    # Keep bar: only genuinely-confident fast dets ride forward (>= 0.40
                    # or the caller threshold if higher) — never faint floor-level fires.
                    _FAST_KEEP_BAR = max(float(threshold), 0.40)
                    merged, _l2_carried_fast = _carry_forward_fast(
                        _fast_dets, _l2_flat, _FAST_KEEP_BAR)

                # Same-class containment collapse on the merged set: a fast fragment
                # absorbed into a bigger standard det (or vice versa) keeps full
                # coverage + max conf — the "fast verbatim" invariant's INTENT (never
                # lose an L1 find) is preserved even though the literal byte-for-byte
                # guarantee yields to dedup here (2026-06-12 duplicate-crack incident).
                merged = _same_class_collapse(merged)

                timings["layer2"] = round((time.time() - t_start) * 1000, 1)

                # Same emit-only feedback filter as L1 (client union safety).
                _l2_emit = _strip_ppe_dets(list(merged))
                if _FB_ON and _fb_rows(domain):
                    _l2_emit, _ = await loop.run_in_executor(
                        None, lambda d=list(_l2_emit): _apply_feedback_memory(im, d, domain, _img_sha, recall=False))

                yield _make_sse_frame("layer2", {
                    "event": "layer2",
                    "detections": _l2_emit,
                    "timingMs": dict(timings),
                    "meta": {
                        "classesDecoded": len(cfg["prompts"]),
                        "negativesRun": len(cfg["negatives"]) if int(negatives) else 0,
                        "carriedFast": _l2_carried_fast,
                    },
                })

                if await request.is_disconnected():
                    return

                # ── DEFECT: DROP the deep/SAHI stage (2026-06-09, env-gated) ──────
                # DEFECT_DROP_DEEP (default ON) finalizes the defect cascade right
                # after the additive standard stage — the L3 SAHI pass below is skipped
                # entirely. SAHI was the dominant cross-class FP source on defect images
                # and the stretched 18-class fast + additive standard already deliver the
                # recall. Set DEFECT_DROP_DEEP=0 to restore the 3-layer cascade.
                # 2026-06-10: HSE now matches defect (user: fast + standard only, NO deep)
                # — BOTH domains finalize after L2. PPE derivation is unaffected (it runs
                # inside the L2 _scan_pil).
                if DEFECT_DROP_DEEP:
                    # Cross-class region dedup on the final set (both domains; defect here).
                    merged, _ = _cross_class_nms(_strip_ppe_dets(list(merged)))
                    merged = _same_class_collapse(merged)
                    # NATIVE same-image exemplar refinement (user-taught classes
                    # re-decoded with their boxes as SAM3 geometric exemplars).
                    _refined = await loop.run_in_executor(
                        None, lambda m=list(merged): _exemplar_refine_dets(state, domain, _img_sha, W, H, float(threshold), prior=m))
                    if _refined:
                        merged = [d for d in merged if d["defectClass"] not in _refined] \
                                 + [d for v in _refined.values() for d in v]
                        merged = _same_class_collapse(_strip_ppe_dets(merged))
                    _merged_raw = list(merged)   # cache RAW — feedback applies at serve time
                    merged, _fb_meta = await loop.run_in_executor(
                        None, lambda m=list(merged): _apply_feedback_memory(im, m, domain, _img_sha))
                    timings["total"] = round((time.time() - t_start) * 1000, 1)
                    _done = {
                        "event": "done",
                        "detections": list(merged),
                        "timingMs": dict(timings),
                        "meta": {
                            "totalDetections": len(merged),
                            "w": W,
                            "h": H,
                            "deepSkipped": True,          # SAHI/L3 dropped for defect
                            "carriedFast": _l2_carried_fast,
                            "srApplied": _sr_applied,
                            "srScale": 2 if _sr_applied else 1,
                            **_fb_meta,
                        },
                    }
                    _cache_put(_ck, dict(_done, detections=_merged_raw,
                        meta={k: v for k, v in _done["meta"].items() if k not in ("fbSuppressed", "fbRecalled")}))
                    yield _make_sse_frame("done", _done)
                    return  # skip L3/SAHI entirely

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
                                tile_state, _l1_list, tw, th, "deep", float(threshold), cfg)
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
                    tile_dets_full = _apply_neg_suppression(tile_dets_full, neg_bboxes, cfg["neg_exempt"])
                    # Strip _ppe_* from L3 tile dets — _decode_prompts_on_state decodes the
                    # _l1_list which for HSE includes _ppe_* presence keys; those must never
                    # enter deep_dets or any emit. PPE violations are derived at L2 only.
                    tile_dets_full = _strip_ppe_dets(tile_dets_full)

                    # accumulate — do NOT merge into L2 set yet
                    deep_dets.extend(tile_dets_full)

                    # emit partial: combined L2 + deep_dets-so-far (no merging — just union)
                    timings["total"] = round((time.time() - t_start) * 1000, 1)
                    yield _make_sse_frame("layer3_partial", {
                        "event": "layer3_partial",
                        "detections": _strip_ppe_dets(list(merged) + list(deep_dets)),  # backstop
                        "timingMs": dict(timings),
                        "meta": {
                            "totalTiles": len(tiles),
                            "activeTiles": len(active_tiles),
                            "tileIdx": tile_idx,
                            "tileCoords": [tx0, ty0, tx1, ty1],
                        },
                    })

                timings["layer3"] = round((time.time() - t_start) * 1000, 1)

                # ── L3 POST-PROCESS: 3-RULE ADMISSION POLICY ─────────────────────
                #
                # For each SAHI/deep detection (after connectivity-stitch):
                #
                # Rule 1 — OVERLAP (IoU >= 0.5 with any L2 det):
                #   Keep the higher-confidence one (SAHI refines L2 mask/score).
                #   Never admit both.  L2 det wins ties.  l3_dropped NOT incremented —
                #   L2 det already covers the object.
                #
                # Rule 2 — NEAR-L2 (isolated from L2 bbox at IoU, but ADJACENT):
                #   Condition: the SAHI det's bbox, DILATED by _L3_NEAR_EPS (≈3 % of
                #   min(W,H) normalised), intersects at least one L2 det's bbox.
                #   Same-class match preferred (class equality checked first); cross-class
                #   adjacency also accepted (tile crops a corner of ANY L2 defect).
                #   Confidence bar: >= 0.25 (low — it is anchored by an L2 confirmation).
                #   If an adjacent same-class L2 det is found, the SAHI det is already
                #   included in the connectivity-stitch (deep_for_stitch contains ALL deep
                #   dets in this policy), so stitching happens naturally.
                #   Counted in l3AddedNear.
                #
                # Rule 3 — ISOLATED (no L2 det within the 3 % dilation):
                #   Confidence bar: >= 0.6 (high — standalone tile det with no L2 anchor).
                #   enhance=1 (recover mode): bar lowered to 0.5.
                #   Below bar → drop (l3Dropped).
                #   Counted in l3AddedIsolated.
                #
                # All admitted SAHI dets still pass neg-suppression (already applied
                # per-tile above before accumulation into deep_dets).
                #
                # INVARIANT: done.count >= layer2.count via Rule 2/3 adds only;
                #   no L2 det is ever lost.
                #
                # Meta keys: l3Mode, l3AddedNear, l3AddedIsolated, l3Dropped.

                _recover_mode = bool(int(enhance))
                _l3_mode = "recover" if _recover_mode else "refine"

                # Dilation epsilon for near-L2 test: ~3 % of the shorter image dimension
                # in normalised coords.  E.g. on a 1024-wide image = ~30 px margin.
                _L3_NEAR_EPS = 0.03 * min(W, H) / max(W, H)   # normalised, relative to short side

                # Confidence bars
                _NEAR_CONF_BAR      = 0.25                         # Rule 2
                _ISOLATED_CONF_BAR  = 0.5 if _recover_mode else 0.6  # Rule 3

                def _dilated_intersects_l2(dd_bbox, dd_cls, l2_list):
                    """
                    Return (intersects: bool, first_match_idx: int).
                    Dilation applied to dd_bbox by _L3_NEAR_EPS on each side.
                    SAME-CLASS ONLY: a SAHI det is "near-anchored" only when it sits
                    adjacent to an L2 det OF THE SAME CLASS (a crack fragment extends a
                    crack). A different-class SAHI fire next to an unrelated L2 defect
                    (e.g. a low-conf spalling/efflorescence beside a crack) is NOT
                    anchored — it must clear the isolated high-conf bar instead. This
                    kills cross-class false positives that used to ride in on proximity.
                    """
                    dx0 = dd_bbox[0] - _L3_NEAR_EPS
                    dy0 = dd_bbox[1] - _L3_NEAR_EPS
                    dx1 = dd_bbox[2] + _L3_NEAR_EPS
                    dy1 = dd_bbox[3] + _L3_NEAR_EPS
                    found_any = -1
                    for k, ld in enumerate(l2_list):
                        if ld["defectClass"] != dd_cls:
                            continue  # same-class anchoring only
                        lb = ld["bbox"]
                        # dilated SAHI bbox vs L2 bbox intersection
                        if dx1 > lb[0] and dx0 < lb[2] and dy1 > lb[1] and dy0 < lb[3]:
                            found_any = k
                            break
                    return found_any >= 0, found_any

                # ── Step 1: pass ALL deep dets into connectivity-stitch ───────────
                # (unlike the old refine policy which pre-filtered to IoU-anchored only)
                l2_dets_only = list(merged)       # L2 authoritative set
                deep_for_stitch = list(deep_dets) # ALL deep dets enter stitch

                # ── Step 2: connectivity-merge ────────────────────────────────────
                combined_for_stitch = list(l2_dets_only) + list(deep_for_stitch)
                pre_stitch_count = len(combined_for_stitch)
                stitched = _connectivity_merge_l3(combined_for_stitch, W, H, gap_eps=0.015)

                deep_stitched   = [d for d in stitched if d.get("source") == "deep"]
                l2_after_stitch = [d for d in stitched if d.get("source") != "deep"]

                # ── Step 3: 3-rule admission ──────────────────────────────────────
                additive_deep = []
                _l2_replaced: set = set()
                l3_added_near     = 0
                l3_added_isolated = 0
                l3_dropped        = 0

                for dd in deep_stitched:
                    dd_bbox = tuple(dd["bbox"])
                    dd_conf = dd["confidence"]
                    dd_cls  = dd["defectClass"]

                    # ── Rule 1: check for direct L2 overlap (IoU >= 0.5) ──────────
                    best_iou     = 0.0
                    best_l2_idx  = -1
                    for k, ld in enumerate(l2_after_stitch):
                        if k in _l2_replaced:
                            continue
                        iou = _bbox_iou(dd_bbox, tuple(ld["bbox"]))
                        if iou > best_iou:
                            best_iou    = iou
                            best_l2_idx = k

                    if best_iou >= 0.5:
                        # Rule 1: overlapping an L2 det. ONLY refine when SAME CLASS — a
                        # SAHI det must not RE-CLASSIFY a confirmed L2 detection. (e.g. a
                        # SAHI efflorescence/spalling overlapping a low-conf L2 crack must
                        # NOT replace it; the full-context L2 label is trusted. This matters
                        # because crack@0.15 produces many low-conf L2 cracks that a
                        # higher-conf wrong-class SAHI fire would otherwise overwrite.)
                        l2_cls  = l2_after_stitch[best_l2_idx]["defectClass"]
                        l2_conf = l2_after_stitch[best_l2_idx]["confidence"]
                        if dd_cls == l2_cls and dd_conf > l2_conf:
                            _l2_replaced.add(best_l2_idx)
                            additive_deep.append(dd)
                        # else: different class, or L2 already >= conf → keep L2, discard
                        # the SAHI det (no cross-class reclassification of trusted L2).
                        continue

                    # ── Rule 2 / 3: no direct overlap — check near-L2 adjacency ──
                    near_hit, _near_idx = _dilated_intersects_l2(dd_bbox, dd_cls, [
                        ld for k, ld in enumerate(l2_after_stitch) if k not in _l2_replaced
                    ])

                    if near_hit:
                        # Rule 2: adjacent to an L2 det — low confidence bar
                        if dd_conf >= _NEAR_CONF_BAR:
                            additive_deep.append(dd)
                            l3_added_near += 1
                        else:
                            l3_dropped += 1
                    else:
                        # Rule 3: fully isolated — high confidence bar
                        if dd_conf >= _ISOLATED_CONF_BAR:
                            additive_deep.append(dd)
                            l3_added_isolated += 1
                        else:
                            l3_dropped += 1

                # Rebuild L2 set without entries replaced by a superior SAHI refinement
                l2_final = [d for k, d in enumerate(l2_after_stitch) if k not in _l2_replaced]
                merged = _strip_ppe_dets(l2_final + additive_deep)  # final backstop strip
                # Final crack cross-fire tame on the deep set (defect domain): a deep SAHI
                # crack fragment landing on a higher-confidence different-class region is dropped.
                if domain == "defect":
                    merged, _ = _tame_crack_dets(merged)
                # Cross-class region dedup on the final set (both domains): collapse one
                # physical region reported under several class labels into its top det.
                merged, _ = _cross_class_nms(merged)
                merged = _same_class_collapse(merged)
                # NATIVE same-image exemplar refinement (user-taught classes
                # re-decoded with their boxes as SAM3 geometric exemplars).
                _refined = await loop.run_in_executor(
                    None, lambda m=list(merged): _exemplar_refine_dets(state, domain, _img_sha, W, H, float(threshold), prior=m))
                if _refined:
                    merged = [d for d in merged if d["defectClass"] not in _refined] \
                             + [d for v in _refined.values() for d in v]
                    merged = _same_class_collapse(_strip_ppe_dets(merged))
                _merged_raw = list(merged)   # cache RAW — feedback applies at serve time
                merged, _fb_meta = await loop.run_in_executor(
                    None, lambda m=list(merged): _apply_feedback_memory(im, m, domain, _img_sha))
                stitch_delta = pre_stitch_count - len(merged)  # >0 means fragments fused / dups dropped

                timings["total"] = round((time.time() - t_start) * 1000, 1)

                _done = {
                    "event": "done",
                    "detections": list(merged),
                    "timingMs": dict(timings),
                    "meta": {
                        "totalTiles": len(tiles),
                        "activeTiles": len(active_tiles),
                        "totalDetections": len(merged),
                        **_fb_meta,
                        "stitchDelta": stitch_delta,
                        "l3Mode": _l3_mode,
                        "l3AddedNear":     l3_added_near,
                        "l3AddedIsolated": l3_added_isolated,
                        "l3Dropped":       l3_dropped,
                        "w": W,
                        "h": H,
                        "srApplied": _sr_applied,
                        "srScale": 2 if _sr_applied else 1,
                    },
                }
                _cache_put(_ck, dict(_done, detections=_merged_raw,
                    meta={k: v for k, v in _done["meta"].items() if k not in ("fbSuppressed", "fbRecalled")}))
                yield _make_sse_frame("done", _done)

            finally:
                torch.cuda.empty_cache()
                # Decrement the GPU-queue counter HERE (inside finally) so it ALWAYS
                # runs — including on client disconnect / GeneratorExit, which raises at
                # the active `yield` and skips any code placed after the `async with`.
                # Previously this lived after the block and leaked on disconnect, so the
                # counter saturated at _GPU_QUEUE_MAX and every later call got a 503.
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
