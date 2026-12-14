from pathlib import Path
import asyncio
import io
import logging
import os
import uuid

import numpy as np
from PIL import Image, ImageDraw, UnidentifiedImageError
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .model import predict, score_ais, predict_trajectory, CLASS_NAMES, MODEL_SIZE, DEVICE
from .services import vessel_candidates, drift_track

BASE = Path(__file__).resolve().parent.parent
OUTPUTS = BASE / "outputs"
OUTPUTS.mkdir(exist_ok=True)

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
# One process-wide inference slot shared by every model route.
INFERENCE_LOCK = asyncio.Lock()
DEFAULT_ORIGIN = {"lat": 10.50, "lon": 72.50}
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("oiltrace.api")

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

app = FastAPI(title="OILTRACE API", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)
app.mount("/media", StaticFiles(directory=str(OUTPUTS)), name="media")


@app.get("/")
def root():
    return {
        "name": "OILTRACE API",
        "status": "online",
        "health": "/api/health",
        "docs": "/docs",
    }


@app.get("/api/health")
def health():
    configured = bool(os.getenv("HF_ENDPOINT_URL") and os.getenv("HF_TOKEN"))
    return {
        "status": "ok" if configured else "degraded",
        "inference": "huggingface_endpoint",
        "endpoint_configured": configured,
        "device": str(DEVICE),
        "model": "POSEatSea cloud segmentation endpoint",
        "max_concurrent_inference": 1,
        "inference_busy": INFERENCE_LOCK.locked(),
        "runtime": "lightweight_cloud_proxy",
    }


def create_visuals(original: Image.Image, labels: np.ndarray, job_id: str):
    base = original.convert("RGB").resize(
        (MODEL_SIZE, MODEL_SIZE), Image.Resampling.BILINEAR
    )
    mask = (labels == 1).astype(np.uint8) * 255
    mask_img = Image.fromarray(mask, mode="L")

    overlay = base.convert("RGBA")
    red = Image.new("RGBA", overlay.size, (255, 70, 55, 0))
    red.putalpha(Image.fromarray((mask * 0.58).astype(np.uint8), mode="L"))
    overlay = Image.alpha_composite(overlay, red).convert("RGB")

    ys, xs = np.where(mask > 0)
    if len(xs):
        ImageDraw.Draw(overlay).rectangle(
            [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            outline=(255, 255, 0),
            width=3,
        )

    mask_path = OUTPUTS / f"{job_id}_mask.png"
    overlay_path = OUTPUTS / f"{job_id}_overlay.jpg"
    mask_img.save(mask_path)
    overlay.save(overlay_path, quality=92)
    return mask_path, overlay_path


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    # Reject overlapping runs rather than allowing concurrent RAM/CPU spikes.
    if INFERENCE_LOCK.locked():
        raise HTTPException(
            status_code=429,
            detail="Another model run is already in progress. Please wait and retry.",
            headers={"Retry-After": "5"},
        )
    await INFERENCE_LOCK.acquire()
    try:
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
                    raise HTTPException(status_code=413, detail="Image dimensions are too large. Maximum is 16 megapixels.")
                # The trained SAR interface consumes 512x512; downsample before forwarding.
                image = source.convert("RGB").resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.BILINEAR)
        except HTTPException:
            raise
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
            raise HTTPException(status_code=400, detail="The uploaded file is not a valid, supported image.")

        job_id = uuid.uuid4().hex[:10]
        try:
            labels, oil_probs, oil_mask = await predict(image)
        except RuntimeError as exc:
            logger.exception("Cloud inference configuration/upstream error for job %s", job_id)
            missing_config = "not configured" in str(exc).lower()
            raise HTTPException(
                status_code=503 if missing_config else 502,
                detail="Cloud inference is not configured." if missing_config
                else f"Cloud inference provider failed (reference: {job_id}).",
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected inference error for job %s", job_id)
            raise HTTPException(status_code=500, detail=f"Unexpected analysis error (reference: {job_id}).") from exc

        mask_path, overlay_path = create_visuals(image, labels, job_id)
        total_pixels = int(oil_mask.size)
        oil_pixels = int(oil_mask.sum())
        oil_ratio = oil_pixels / max(total_pixels, 1)
        class_distribution = {
            name: round(float((labels == idx).mean() * 100), 3)
            for idx, name in enumerate(CLASS_NAMES)
        }
        confidence = float(oil_probs[oil_mask].mean()) if oil_pixels else float(oil_probs.mean())
        origin = DEFAULT_ORIGIN
        return {
            "job_id": job_id,
            "model": "POSEatSea cloud segmentation endpoint",
            "device": str(DEVICE),
            "input_size": [MODEL_SIZE, MODEL_SIZE],
            "oil_detected": bool(oil_ratio > 0.005),
            "oil_confidence": round(confidence * 100, 2),
            "oil_pixel_ratio": round(oil_ratio * 100, 3),
            "estimated_area_km2": None,
            "area_status": "unavailable_without_georeferencing",
            "class_distribution": class_distribution,
            "origin": origin,
            "origin_status": "demonstration_coordinate_not_image_derived",
            "drift_track": drift_track(origin["lat"], origin["lon"]),
            "vessels": vessel_candidates(origin["lat"], origin["lon"]),
            "ais_status": "synthetic_demonstration_data",
            "mask_url": f"/media/{mask_path.name}",
            "overlay_url": f"/media/{overlay_path.name}",
        }
    finally:
        INFERENCE_LOCK.release()


@app.get("/api/ais/features")
def ais_features():
    return {
        "feature_order": [
            "speed", "course", "rot", "msg_type", "status", "accuracy",
            "course_diff", "rot_diff", "speed_diff", "lat_diff", "long_diff",
        ],
        "note": "Raw AIS pings are accepted by /api/ais/score-track; differences are derived per MMSI and the matching StandardScaler is applied in the cloud.",
    }


@app.post("/api/ais/score-track")
async def ais_score_track(payload: dict = Body(...)):
    pings = payload.get("pings")
    features = payload.get("features")
    if not pings and features is None:
        raise HTTPException(status_code=400, detail="Provide raw pings or an 11-feature matrix.")
    if INFERENCE_LOCK.locked():
        raise HTTPException(
            status_code=429,
            detail="Another model run is already in progress. Please wait and retry.",
            headers={"Retry-After": "5"},
        )
    await INFERENCE_LOCK.acquire()
    try:
        result = await score_ais(features if features is not None else {"pings": pings})
        return result
    except RuntimeError as exc:
        logger.exception("Cloud AIS inference failed")
        raise HTTPException(status_code=502, detail="Cloud AIS inference failed.") from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        INFERENCE_LOCK.release()


@app.post("/api/trajectory/predict")
async def trajectory_predict(payload: dict = Body(...)):
    history = payload.get("history")
    if not isinstance(history, list) or len(history) != 8:
        raise HTTPException(status_code=400, detail="Provide exactly 8 chronological AIS pings.")
    if INFERENCE_LOCK.locked():
        raise HTTPException(
            status_code=429,
            detail="Another model run is already in progress. Please wait and retry.",
            headers={"Retry-After": "5"},
        )
    await INFERENCE_LOCK.acquire()
    try:
        return await predict_trajectory(history, payload.get("actual_next"))
    except RuntimeError as exc:
        logger.exception("Cloud trajectory inference failed")
        raise HTTPException(status_code=502, detail="Cloud trajectory inference failed.") from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        INFERENCE_LOCK.release()


@app.get("/api/vessels")
def vessels():
    return {
        "status": "synthetic_demonstration_data",
        "vessels": vessel_candidates(DEFAULT_ORIGIN["lat"], DEFAULT_ORIGIN["lon"]),
    }


@app.get("/api/drift")
def drift():
    return {
        "status": "demonstration_track_not_scientific_hindcast",
        "origin": DEFAULT_ORIGIN,
        "track": drift_track(DEFAULT_ORIGIN["lat"], DEFAULT_ORIGIN["lon"]),
    }
