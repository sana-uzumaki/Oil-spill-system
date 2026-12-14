from pathlib import Path
import asyncio
import io
import logging
import os
from datetime import datetime, timezone

from PIL import Image, UnidentifiedImageError
from fastapi import Body, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .model import analyze_image, analyze_records, MODEL_ID, DEVICE

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
INFERENCE_LOCK = asyncio.Lock()
PER_USER_DAILY_LIMIT = int(os.getenv("PER_USER_DAILY_LIMIT", "3"))
GLOBAL_DAILY_LIMIT = int(os.getenv("GLOBAL_DAILY_LIMIT", "10"))
DAILY_USAGE = {}
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("oiltrace.api")

allowed_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if origin.strip()
]
app = FastAPI(title="OILTRACE API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _day_key():
    return datetime.now(timezone.utc).date().isoformat()


def _client_id(request: Request):
    # Use the peer address, not an arbitrary user-supplied X-Forwarded-For header.
    return request.client.host if request.client else "unknown"


def _reserve_daily_quota(request: Request):
    day = _day_key()
    # In-memory counters are suitable only for the single-instance prototype.
    # They reset on process restart; use durable shared storage before public launch.
    for key in list(DAILY_USAGE):
        if key[0] != day:
            DAILY_USAGE.pop(key, None)
    user_key = (day, _client_id(request))
    global_key = (day, "__global__")
    user_count = DAILY_USAGE.get(user_key, 0)
    global_count = DAILY_USAGE.get(global_key, 0)
    if user_count >= PER_USER_DAILY_LIMIT:
        raise HTTPException(status_code=429, detail=f"Daily analysis limit reached ({PER_USER_DAILY_LIMIT} per user). Resets at 00:00 UTC.")
    if global_count >= GLOBAL_DAILY_LIMIT:
        raise HTTPException(status_code=429, detail=f"Daily system limit reached ({GLOBAL_DAILY_LIMIT} analyses). Try again after 00:00 UTC.")
    DAILY_USAGE[user_key] = user_count + 1
    DAILY_USAGE[global_key] = global_count + 1


@app.get("/")
def root():
    return {"name": "OILTRACE API", "status": "online", "health": "/api/health", "docs": "/docs"}


@app.head("/")
def root_head():
    # Render and uptime probes commonly issue HEAD /; keep the root probe healthy.
    return Response(status_code=200)


@app.get("/api")
def api_index():
    return {
        "name": "OILTRACE API",
        "version": app.version,
        "endpoints": {
            "health": "GET /api/health",
            "image_analysis": "POST /api/analyze (also POST /api/analysis)",
            "ais_features": "GET /api/ais/features",
            "ais_scoring": "POST /api/ais/score-track",
            "trajectory": "POST /api/trajectory/predict",
            "docs": "GET /docs",
        },
    }


@app.get("/api/analysis")
def analysis_route_info():
    # Explain the supported POST operation instead of returning a confusing 404.
    return {
        "endpoint": "POST /api/analysis",
        "canonical_endpoint": "POST /api/analyze",
        "method": "POST",
        "upload_field": "file",
    }


@app.get("/api/health")
def health():
    configured = bool(os.getenv("CLOUDFLARE_ACCOUNT_ID") and os.getenv("CLOUDFLARE_API_TOKEN"))
    return {
        "status": "ok" if configured else "degraded",
        "provider": "Cloudflare Workers AI",
        "model": MODEL_ID,
        "provider_configured": configured,
        "max_concurrent_inference": 1,
        "inference_busy": INFERENCE_LOCK.locked(),
        "per_user_daily_limit": PER_USER_DAILY_LIMIT,
        "global_daily_limit": GLOBAL_DAILY_LIMIT,
        "quota_storage": "in_memory_single_instance_prototype",
    }


async def _run_guarded(request, operation):
    if INFERENCE_LOCK.locked():
        raise HTTPException(status_code=429, detail="Another analysis is running. Please wait and retry.", headers={"Retry-After": "5"})
    _reserve_daily_quota(request)
    await INFERENCE_LOCK.acquire()
    try:
        return await operation()
    except RuntimeError as exc:
        logger.warning("Cloud AI error: %s", exc)
        message = str(exc)
        if "not configured" in message.lower():
            raise HTTPException(status_code=503, detail="Cloudflare Workers AI credentials are not configured.") from exc
        if "quota" in message.lower() or "rate limit" in message.lower():
            raise HTTPException(status_code=429, detail="Cloud AI provider quota/rate limit reached. Please retry after its reset.") from exc
        raise HTTPException(status_code=502, detail="Cloud AI analysis failed. Please retry later.") from exc
    finally:
        INFERENCE_LOCK.release()


@app.post("/api/analyze")
@app.post("/api/analysis", include_in_schema=False)
async def analyze(request: Request, file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a satellite image.")
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 8 MB.")
    try:
        with Image.open(io.BytesIO(raw)) as source:
            source.verify()
        with Image.open(io.BytesIO(raw)) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image dimensions exceed 16 megapixels.")
            image = source.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
    except HTTPException:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid or unsupported image.")
    result = await _run_guarded(request, lambda: analyze_image(image))
    return {
        "job_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S"),
        "oil_detected": result["classification"] == "possible_oil_slick",
        "oil_confidence": result["confidence_percent"],
        "estimated_area_km2": None,
        "area_status": "not_available_without_georeferenced_segmentation",
        "origin": None,
        "origin_status": "not_estimated",
        "drift_track": [],
        "vessels": [],
        "ais_status": "not_assessed",
        "analysis": result,
        "model": result["model"],
        "provider": result["provider"],
    }


@app.get("/api/ais/features")
def ais_features():
    return {"note": "AIS inputs are analysed by the cloud language model; this is not a trained anomaly detector."}


@app.post("/api/ais/score-track")
async def ais_score_track(request: Request, payload: dict = Body(...)):
    if not isinstance(payload, dict) or not (payload.get("pings") or payload.get("features")):
        raise HTTPException(status_code=400, detail="Provide pings or features.")
    return await _run_guarded(request, lambda: analyze_records("AIS track anomaly screening", payload))


@app.post("/api/trajectory/predict")
async def trajectory_predict(request: Request, payload: dict = Body(...)):
    history = payload.get("history") if isinstance(payload, dict) else None
    if not isinstance(history, list) or len(history) < 2 or len(history) > 100:
        raise HTTPException(status_code=400, detail="Provide between 2 and 100 chronological AIS records.")
    return await _run_guarded(request, lambda: analyze_records("AIS trajectory and behaviour review", payload))


@app.get("/api/vessels")
def vessels():
    return {"status": "not_available_without_live_AIS_feed", "vessels": []}


@app.get("/api/drift")
def drift():
    return {"status": "not_available_without_georeferenced_spill_and_ocean_current_data", "origin": None, "track": []}
