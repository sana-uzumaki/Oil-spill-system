"""Cloud inference adapter for a Hugging Face Inference Endpoint.

Endpoint request: JSON with a base64 PNG in the inputs field.
Endpoint JSON response:
{
  "mask_png_base64": "<grayscale PNG; non-zero pixels indicate oil>",
  "confidence_png_base64": "<optional grayscale PNG, 0..255>"
}
"""
import base64
import io
import os
from functools import lru_cache
import httpx
import numpy as np
from PIL import Image

MODEL_SIZE = 512
CLASS_NAMES = ["background", "oil_spill"]
DEVICE = "cloud"

def _endpoint_config():
    url = os.getenv("HF_ENDPOINT_URL", "").strip()
    token = os.getenv("HF_TOKEN", "").strip()
    if not url:
        raise RuntimeError("HF_ENDPOINT_URL is not configured.")
    if not url.startswith("https://"):
        raise RuntimeError("HF_ENDPOINT_URL must use HTTPS.")
    if not token:
        raise RuntimeError("HF_TOKEN is not configured.")
    return url, token

@lru_cache(maxsize=1)
def _client():
    return httpx.AsyncClient(
        timeout=httpx.Timeout(90.0, connect=15.0),
        limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
        follow_redirects=True,
    )

def _decode_png(value: str, field: str) -> np.ndarray:
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"Cloud model response is missing {field}.")
    try:
        raw = base64.b64decode(value, validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            return np.asarray(image.convert("L"), dtype=np.uint8)
    except Exception as exc:
        raise RuntimeError(f"Cloud model returned an invalid {field} PNG.") from exc

async def _call_endpoint(payload: dict) -> dict:
    endpoint, token = _endpoint_config()
    try:
        response = await _client().post(
            endpoint,
            json=payload,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
    except httpx.HTTPError as exc:
        raise RuntimeError("Hugging Face endpoint request failed or timed out.") from exc
    if response.status_code >= 400:
        excerpt = response.text[:500].replace("\n", " ")
        raise RuntimeError(f"Hugging Face endpoint returned HTTP {response.status_code}: {excerpt}")
    try:
        result = response.json()
    except ValueError as exc:
        raise RuntimeError("Hugging Face endpoint did not return JSON.") from exc
    if not isinstance(result, dict):
        raise RuntimeError("Unexpected cloud model response format.")
    return result


async def predict(image: Image.Image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    image_payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    payload = await _call_endpoint({"task": "sar", "inputs": image_payload})
    mask = _decode_png(payload.get("mask_png_base64"), "mask_png_base64")
    if "confidence_png_base64" in payload:
        confidence = _decode_png(payload["confidence_png_base64"], "confidence_png_base64")
        oil_probs = confidence.astype(np.float32) / 255.0
    else:
        oil_probs = (mask > 0).astype(np.float32)
    if mask.shape != (MODEL_SIZE, MODEL_SIZE):
        mask = np.asarray(Image.fromarray(mask).resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.NEAREST), dtype=np.uint8)
    if oil_probs.shape != (MODEL_SIZE, MODEL_SIZE):
        confidence_img = Image.fromarray(np.clip(oil_probs * 255, 0, 255).astype(np.uint8))
        oil_probs = np.asarray(confidence_img.resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    oil_mask = mask > 0
    labels = oil_mask.astype(np.uint8)
    return labels, oil_probs, oil_mask


async def score_ais(features=None, pings=None):
    """Send either raw AIS pings or an engineered N×11 matrix."""
    payload = {"task": "ais"}
    if features is not None:
        payload["features"] = features
    else:
        payload["pings"] = pings
    return await _call_endpoint(payload)


async def predict_trajectory(history, actual_next=None):
    payload = {"task": "trajectory", "history": history}
    if actual_next is not None:
        payload["actual_next"] = actual_next
    return await _call_endpoint(payload)
