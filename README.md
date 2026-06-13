# condemo-sam3-server

SAM3 foundation-model inference for ConDemo. Two FastAPI services:

- `sam3_server.py` — :8012 — stock facebook/sam3 with text-prompt open-vocab detection across 3 domains (defect, hse, farms). 3-layer SSE cascade (L1 fast / L2 standard / L3 SAHI). Detection cache (sqlite).
- `sam3_hse_server.py` — :8013 — re-domained to HSE PPE + safety events (22 classes, text-prompted).

## Running

```
# :8012
python -m uvicorn sam3_server:app --host 0.0.0.0 --port 8012
# :8013
python -m uvicorn sam3_hse_server:app --host 0.0.0.0 --port 8013
```

Systemd units: `condemo-sam3.service`, `condemo-sam3-hse.service`.

## Env

- `CRACK_TRUST_CONF`, `CRACK_DOMINATE_MARGIN` — crack cross-fire tamer (server.py only)
- `CROSS_CLASS_NMS`, `CROSS_CLASS_NMS_IOU` — cross-class dedup
- `FLOOR_PRIOR`, `FLOOR_TOP_FRAC`, `FLOOR_TOP_MIN_CONF` — video walkthrough floor prior
- `SAM3_FAST` — try native batched text-prompt decode (experimental)
- `SAM3_USE_31` — use facebook/sam3.1 (multiplex) checkpoint; falls back to stock
- `DEFECT_DROP_DEEP` — skip L3/SAHI on defect scans (default ON in prod)
- `ANALYZE_VIDEO_SCENE_SKIP`, `ANALYZE_VIDEO_SCENE_DELTA` — video walkthrough static-frame skip
