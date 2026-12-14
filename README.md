# OILTRACE — Oil Spill Intelligence Console

React + FastAPI prototype for satellite-image oil-spill analysis and maritime investigation.

## 512 MB Render architecture

- React/Vite frontend.
- Lightweight FastAPI gateway on Render.
- One Hugging Face custom Inference Endpoint hosts the three trained POSEatSea models.
- Render never imports PyTorch, scikit-learn, timm, or model checkpoints.
- Render and the cloud handler each enforce a single active inference at a time.
- The cloud handler lazily loads only the requested model and unloads the previous model before switching tasks.

The Render API validates inputs, downsamples SAR images, forwards JSON to Hugging Face, and renders the returned mask. Uploads are capped at 8 MB and 16 megapixels. Concurrent analysis requests receive HTTP 429 with a retry hint; they are not queued and cannot build up in memory.

## Model source

Model code and checkpoints originate from [23f2003521/SIH2026](https://github.com/23f2003521/SIH2026). The cloud model repository is [23f2003521/poseatsea-weights](https://huggingface.co/23f2003521/poseatsea-weights).

The custom endpoint supports three task names:

| Task | Checkpoint files | Input |
|---|---|---|
| SAR segmentation | `best_sar_model.pth` | Base64 PNG, resized to 512×512 |
| AIS anomaly | `ais_phase1_autoencoder.pth` + `ais_phase1_scaler.joblib` | Raw AIS pings or an N×11 feature matrix |
| Trajectory | `trajectory_lstm_baseline.pth` | Exactly 8 chronological pings |

The AIS scaler is mandatory. The AIS feature order is `speed, course, rot, msg_type, status, accuracy, course_diff, rot_diff, speed_diff, lat_diff, long_diff`. The trajectory model is restricted to its Mauritius AOI and its documented operating envelope.

## Hugging Face endpoint setup

1. Verify that the model repository contains all four checkpoint artefacts listed above at its root. The source repository's `deploy/upload_weights.py` uploads them from `models/` if any are missing.
2. Copy `huggingface_endpoint/handler.py` and `huggingface_endpoint/requirements.txt` from this repository into the root of `23f2003521/poseatsea-weights`.
3. Create or update a Hugging Face Inference Endpoint using the custom handler option. Use a single replica (no scale-out) to preserve the one-at-a-time restriction.
4. Set these Render environment variables:
   - `HF_ENDPOINT_URL`: HTTPS URL of the deployed endpoint.
   - `HF_TOKEN`: Hugging Face token with permission to call the endpoint.
   - `CORS_ORIGINS`: comma-separated exact frontend origins.
5. Never put `HF_TOKEN` in frontend code or commit it to Git.

The cloud handler holds only one model in memory at a time. It switches models on demand, applies strict checkpoint loading, and rejects overlapping requests. Start with a 2 GB CPU endpoint for the cloud worker; this is a conservative deployment target, not a measured minimum for the new lazy-loading handler. The 512 MB limit applies to Render, not to the Hugging Face machine. Hugging Face endpoint compute may incur charges.

## Local development

Backend:

    cd backend
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    uvicorn app.main:app --reload --port 8000

Frontend:

    cd frontend
    npm install
    npm run dev

Set `VITE_API_BASE_URL=http://localhost:8000` in the frontend environment for local development.

## API

- `GET /` — service information.
- `GET /api/health` — endpoint configuration and single-slot status.
- `POST /api/analyze` — multipart SAR image upload, field name `file`.
- `GET /api/ais/features` — exact AIS feature order.
- `POST /api/ais/score-track` — JSON body with `pings` (raw rows) or `features` (N×11).
- `POST /api/trajectory/predict` — JSON body with `history` containing exactly 8 chronological pings; optional `actual_next`.

Example AIS body (timestamps should be ISO-8601; include all raw fields):

```json
{
  "pings": [
    {
      "mmsi": "123456789",
      "timestamp": "2020-07-25T15:26:22Z",
      "latitude": -20.44,
      "longitude": 57.74,
      "speed": 1.7,
      "course": 246,
      "rot": 0,
      "msg_type": 1,
      "status": 0,
      "accuracy": 1
    }
  ]
}
```

Example trajectory body: send exactly eight chronological records with `latitude`, `longitude`, `speed`, `course`, `rot`, and optionally `timestamp` in each record. The model refuses coordinates outside its Mauritius AOI.
- `GET /api/vessels` and `GET /api/drift` — synthetic demonstration data only.

Every model route shares the same Render lock. If another model run is active, the API returns HTTP 429. The current React screen is wired to SAR upload; AIS and trajectory are exposed as backend API routes but still need their live-data UI workflow.

## Deployment

Render start command:

    uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1

Set the Render health check path to `/api/health`. Keep the Render service at one instance and one worker: the lock is process-local, so multiple Render instances would create independent slots. Keep the Hugging Face endpoint at one replica as well.

The Render requirements intentionally contain only FastAPI, Uvicorn, multipart parsing, Pillow, NumPy and HTTPX. All model frameworks and checkpoints stay on the cloud inference machine.

## Important limitations

- The model outputs are analytical signals, not proof of an oil spill or vessel responsibility.
- The API does not estimate square kilometres without georeferencing and ground sampling distance.
- The current frontend still displays demonstration origin, drift and vessel candidates; these are not derived from SAR imagery or live AIS.
- AIS performance is precision-heavy (reported precision 0.930, recall 0.408). A flag nominates a ping for review; an unflagged ping is not an all-clear.
- The trajectory model is regional: predictions outside its Mauritius AOI are refused.
- Grok is not wired into this deployment yet. If added, it will only explain completed model outputs for analysts; it must never replace the trained segmentation, anomaly or trajectory checkpoints.

## SAR checkpoint validation warning

The source repository contains conflicting SAR checkpoint notes: `deploy/DEPLOY.md` describes an untrained decoder/head, while `deploy/upload_weights.py` says a later checkpoint is trained through and reports 0.81 oil IoU. Validate the exact checkpoint currently hosted on Hugging Face against the repository's reference scenes before relying on it. The custom handler uses the documented 0–1 input scaling and strict state-dict loading, so architecture mismatches fail instead of silently running.
