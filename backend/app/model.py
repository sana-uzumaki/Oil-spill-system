"""Cloudflare Workers AI adapter: hosted vision model; no model weights on Render."""
import base64
import json
import os

import httpx
import numpy as np
from PIL import Image
import io

MODEL_ID = "@cf/meta/llama-3.2-11b-vision-instruct"
DEVICE = "cloudflare_workers_ai"
MODEL_SIZE = 512
CLASS_NAMES = ["not_assessed", "possible_oil_slick"]


def _config():
    account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if not account or not token:
        raise RuntimeError("Cloudflare Workers AI is not configured.")
    return account, token


async def _run(messages, image_data=None, max_tokens=700):
    account, token = _config()
    url = (
        f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/"
        f"{MODEL_ID}"
    )
    payload = {"messages": messages, "max_tokens": max_tokens, "temperature": 0.1}
    if image_data:
        payload["image"] = image_data
    timeout = httpx.Timeout(75.0, connect=10.0)
    limits = httpx.Limits(max_connections=1, max_keepalive_connections=1)
    try:
        async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
            response = await client.post(
                url,
                json=payload,
                headers={"Authorization": f"Bearer {token}"},
            )
    except httpx.HTTPError as exc:
        raise RuntimeError("Cloudflare Workers AI request failed or timed out.") from exc
    if response.status_code == 429:
        raise RuntimeError("Cloudflare free AI quota/rate limit reached. Try after reset.")
    if response.status_code >= 400:
        excerpt = response.text[:300].replace("\n", " ")
        raise RuntimeError(f"Cloudflare Workers AI returned HTTP {response.status_code}: {excerpt}")
    try:
        body = response.json()
        result = body.get("result", {})
        text = result.get("response") if isinstance(result, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Missing result.response")
        return text.strip()
    except (ValueError, AttributeError) as exc:
        raise RuntimeError("Cloudflare Workers AI returned an unexpected response.") from exc


def _json_from_text(text):
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise RuntimeError("AI response did not contain valid JSON.")
    try:
        return json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError as exc:
        raise RuntimeError("AI response JSON could not be parsed.") from exc


async def analyze_image(image: Image.Image):
    image = image.convert("RGB").resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.BILINEAR)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=82, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    instruction = (
        "Assess this uploaded satellite image for visual evidence consistent with an oil slick. "
        "Do not claim certainty: dark patches may be look-alikes such as low wind, currents, "
        "rain cells, biogenic films, or sensor artefacts. Do not infer coordinates, area, vessel "
        "identity, source, or causation. Return ONLY JSON with keys: "
        "classification (one of possible_oil_slick, no_clear_visual_evidence, inconclusive), "
        "confidence_percent (integer 0-100, visual confidence only), "
        "visual_observations (array of short strings), "
        "look_alikes_and_uncertainties (array of strings), "
        "recommended_validation (array of strings), "
        "operational_warning (string). Treat this as screening, not a scientific detection."
    )
    messages = [
        {"role": "system", "content": "You are a cautious remote-sensing screening assistant. Never invent evidence."},
        {"role": "user", "content": instruction},
    ]
    raw = await _run(messages, image_data=f"data:image/jpeg;base64,{encoded}", max_tokens=650)
    result = _json_from_text(raw)
    allowed = {"possible_oil_slick", "no_clear_visual_evidence", "inconclusive"}
    classification = result.get("classification")
    if classification not in allowed:
        classification = "inconclusive"
    confidence = result.get("confidence_percent", 0)
    try:
        confidence = max(0, min(100, int(confidence)))
    except (ValueError, TypeError):
        confidence = 0
    return {
        "classification": classification,
        "confidence_percent": confidence,
        "visual_observations": result.get("visual_observations", [])[:8],
        "look_alikes_and_uncertainties": result.get("look_alikes_and_uncertainties", [])[:8],
        "recommended_validation": result.get("recommended_validation", [])[:8],
        "operational_warning": str(result.get("operational_warning", "AI screening only; independent validation required."))[:700],
        "model": MODEL_ID,
        "provider": "Cloudflare Workers AI",
        "analysis_type": "vision_language_screening_not_pixel_segmentation",
    }


async def analyze_records(task, payload):
    safe_payload = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    prompt = (
        f"Task: {task}. Analyze the supplied maritime data conservatively. "
        "Do not invent vessel identities, spill coordinates, causal links, or missing measurements. "
        "Separate observations, hypotheses, uncertainty, and recommended validation. "
        "Return concise JSON with keys observations (array), anomalies (array), "
        "uncertainties (array), recommended_checks (array), conclusion (string). "
        f"Input data: {safe_payload}"
    )
    raw = await _run([
        {"role": "system", "content": "You are a cautious maritime data analyst. Never infer culpability from proximity alone."},
        {"role": "user", "content": prompt},
    ], max_tokens=650)
    return {
        "analysis": _json_from_text(raw),
        "model": MODEL_ID,
        "provider": "Cloudflare Workers AI",
    }
