"""Cloudflare Workers AI adapter: hosted vision model; no model weights on Render."""
import base64
import json
import os
import io
import logging
import re

import httpx
from PIL import Image

MODEL_ID = "@cf/meta/llama-3.2-11b-vision-instruct"
DEVICE = "cloudflare_workers_ai"
MODEL_SIZE = 512
logger = logging.getLogger("oiltrace.model")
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
    except ValueError as exc:
        raise RuntimeError("Cloudflare Workers AI returned a non-JSON HTTP response.") from exc

    result = body.get("result")
    generated = None
    if isinstance(result, dict):
        # Cloudflare model adapters do not all use the same output envelope.
        generated = result.get("response")
        if not isinstance(generated, str) or not generated.strip():
            choices = result.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                generated = choices[0].get("text")
                if not isinstance(generated, str) or not generated.strip():
                    message = choices[0].get("message")
                    if isinstance(message, dict):
                        generated = message.get("content")
    if not isinstance(generated, str) or not generated.strip():
        # Avoid logging credentials, image payloads, or the full provider response.
        result_keys = sorted(result.keys()) if isinstance(result, dict) else []
        raise RuntimeError(
            "Cloudflare Workers AI response had no supported text field "
            f"(result keys: {', '.join(result_keys) or 'none'})."
        )
    return generated.strip()


def _json_from_text(text):
    """Extract the first complete JSON object and tolerate trailing commas."""
    cleaned = text.strip().lstrip("\ufeff")
    cleaned = re.sub(r"^\s*\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60\s*$", "", cleaned, flags=re.IGNORECASE)
    decoder = json.JSONDecoder()
    for start, char in enumerate(cleaned):
        if char != "{":
            continue
        candidate = cleaned[start:]
        for attempt in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
            try:
                parsed, _ = decoder.raw_decode(attempt)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
    raise RuntimeError("AI response did not contain a complete valid JSON object.")


async def _parse_or_repair(raw, schema_description):
    """Repair malformed output once; provider failures propagate to the API."""
    try:
        return _json_from_text(raw)
    except RuntimeError:
        logger.warning("Unparseable model output (first 600 chars): %s", raw[:600].replace("\n", " "))
        repair_prompt = (
            "Convert the source into exactly one valid JSON object. "
            "Do not add facts or explanations. Do not use markdown. "
            f"Required schema: {schema_description}\nSOURCE:\n{raw[:5000]}"
        )
        repaired = await _run([
            {"role": "system", "content": "Return exactly one valid JSON object and nothing else."},
            {"role": "user", "content": repair_prompt},
        ], max_tokens=700)
        try:
            return _json_from_text(repaired)
        except RuntimeError as exc:
            logger.warning("JSON repair also failed (first 600 chars): %s", repaired[:600].replace("\n", " "))
            raise RuntimeError("Cloud AI returned output that could not be parsed, including after repair.") from exc


def _string_list(value, limit=8):
    if not isinstance(value, list):
        return []
    return [str(item)[:300] for item in value[:limit] if isinstance(item, (str, int, float))]


async def analyze_image(image: Image.Image):
    image = image.convert("RGB").resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.BILINEAR)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=82, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    instruction = (
        "Assess this uploaded satellite image for visual evidence consistent with an oil slick. "
        "Be cautious: dark patches may be look-alikes such as low wind, currents, rain cells, "
        "biogenic films, or sensor artefacts. Do not infer coordinates, area, vessel identity, "
        "source, or causation. Output exactly one JSON object, with no preamble or markdown, "
        "Return these fields: classification, confidence_percent, visual_observations, "
        "look_alikes_and_uncertainties, recommended_validation, operational_warning. "
        "classification must be one of possible_oil_slick, no_clear_visual_evidence, inconclusive. "
        "confidence_percent must be an integer from 0 to 100 and represents visual confidence only. "
        "Treat this as screening, not a scientific detection."
    )
    messages = [
        {"role": "system", "content": "You are a cautious remote-sensing screening assistant. Never invent evidence. Return valid JSON only."},
        {"role": "user", "content": instruction},
    ]
    raw = await _run(messages, image_data=f"data:image/jpeg;base64,{encoded}", max_tokens=900)
    schema = (
        '{"classification":"possible_oil_slick|no_clear_visual_evidence|inconclusive",'
        '"confidence_percent":0,"visual_observations":[],"look_alikes_and_uncertainties":[],'
        '"recommended_validation":[],"operational_warning":"..."}'
    )
    result = await _parse_or_repair(raw, schema)

    allowed = {"possible_oil_slick", "no_clear_visual_evidence", "inconclusive"}
    raw_classification = str(result.get("classification", "inconclusive")).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "possible_oil_slick": "possible_oil_slick",
        "possible_slick": "possible_oil_slick",
        "oil_slick": "possible_oil_slick",
        "no_clear_visual_evidence": "no_clear_visual_evidence",
        "no_oil_detected": "no_clear_visual_evidence",
        "inconclusive": "inconclusive",
    }
    classification = aliases.get(raw_classification, "inconclusive")
    confidence = result.get("confidence_percent", 0)
    try:
        if isinstance(confidence, str):
            confidence = confidence.strip().replace("%", "")
        confidence = max(0, min(100, int(float(confidence))))
    except (ValueError, TypeError):
        confidence = 0
    return {
        "classification": classification,
        "confidence_percent": confidence,
        "visual_observations": _string_list(result.get("visual_observations")),
        "look_alikes_and_uncertainties": _string_list(result.get("look_alikes_and_uncertainties")),
        "recommended_validation": _string_list(result.get("recommended_validation")),
        "operational_warning": str(result.get("operational_warning", "AI screening only; independent validation required."))[:700],
        "model": MODEL_ID,
        "provider": "Cloudflare Workers AI",
        "analysis_type": "vision_language_screening_not_pixel_segmentation",
    }


async def analyze_records(task, payload):
    safe_payload = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    schema = (
        '{"observations":[],"anomalies":[],"uncertainties":[],'
        '"recommended_checks":[],"conclusion":"..."}'
    )
    prompt = (
        f"Task: {task}. Analyze the supplied maritime data conservatively. "
        "Do not invent vessel identities, spill coordinates, causal links, or missing measurements. "
        "Separate observations, hypotheses, uncertainty, and recommended validation. "
        f"Return exactly one valid JSON object matching this schema: {schema}. "
        f"Input data: {safe_payload}"
    )
    raw = await _run([
        {"role": "system", "content": "You are a cautious maritime data analyst. Never infer culpability from proximity alone. Output valid JSON only."},
        {"role": "user", "content": prompt},
    ], max_tokens=650)
    analysis = await _parse_or_repair(raw, schema)
    return {
        "analysis": analysis,
        "model": MODEL_ID,
        "provider": "Cloudflare Workers AI",
    }
