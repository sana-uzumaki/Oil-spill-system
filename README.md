# OILTRACE — Oil Spill Intelligence Console

React + FastAPI prototype. Render is a lightweight API mediator; all AI inference is performed by Cloudflare Workers AI.

## Cloud model

- Provider: Cloudflare Workers AI.
- Model: `@cf/meta/llama-3.2-11b-vision-instruct` (vision-language model).
- Render does not load PyTorch, model checkpoints, segmentation networks, or local LLMs.
- The same hosted model reviews satellite imagery and text-based AIS/trajectory payloads.
- One inference at a time per Render process.
- Initial app-level limits: 3 analyses per client IP per UTC day and 10 analyses globally per UTC day. Configure with `PER_USER_DAILY_LIMIT` and `GLOBAL_DAILY_LIMIT`.

Cloudflare Workers AI documents a 10,000-Neuron/day free allocation on Workers Free, shared across models and reset at 00:00 UTC. Provider quotas and model availability can change; Cloudflare enforces its own limit independently. The app limits are additional conservative safeguards, not a guarantee that every request fits within the provider allowance.

## Configure Render

Set these environment variables in the Render service:

- `CLOUDFLARE_ACCOUNT_ID`: your Cloudflare account ID.
- `CLOUDFLARE_API_TOKEN`: API token with permission to run Workers AI models.
- `CORS_ORIGINS`: comma-separated exact frontend origins.
- Optional: `PER_USER_DAILY_LIMIT=3`
- Optional: `GLOBAL_DAILY_LIMIT=10`

Never put the Cloudflare token in frontend code or commit it to Git. Before first use, accept Meta's license for `@cf/meta/llama-3.2-11b-vision-instruct` by making the documented initial request with prompt `agree` from your Cloudflare account. See the official model documentation.

## API

- `GET /` — service information.
- `GET /api/health` — provider configuration, model, limits, and lock state.
- `POST /api/analyze` — multipart image upload, field name `file`; returns a visual screening report.
- `GET /api/ais/features` — explains the current AI screening approach.
- `POST /api/ais/score-track` — JSON containing AIS `pings` or `features`.
- `POST /api/trajectory/predict` — JSON containing 2–100 chronological records under `history`.

## Quotas and concurrency

The API rejects overlapping inference requests with HTTP 429. It applies per-client-IP and global daily counters. **These counters are in memory** and reset if the Render process restarts or redeploys; IP-based identity can also group multiple people behind the same network. Keep one Render instance and one Uvicorn worker. For a real public launch, replace these counters with durable shared storage (for example, Cloudflare KV or D1) and use authenticated user IDs rather than IP addresses.

Cloudflare's own account-level free quota is the final provider-side enforcement. HTTP 429 responses are returned when the provider quota/rate limit is reached.

## Important scientific limitations

This is now a general-purpose vision-language screening workflow, not the original trained POSEatSea segmentation pipeline.

- The model produces text observations, not a pixel-level oil mask.
- No spill area in km² is calculated.
- No spill origin or drift track is generated.
- No vessel is identified or attributed.
- AIS and trajectory routes provide cautious language-model analysis, not trained anomaly scores or validated trajectory predictions.
- Dark SAR features have many look-alikes. Treat every output as a hypothesis requiring expert review and independent validation.

Do not use this prototype output as the sole basis for maritime enforcement, emergency response, or claims against a vessel.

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

## Deployment

Render start command:

    uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1

Set Render health check path to `/api/health`. Keep one Render instance and one worker because the inference lock and prototype quota counters are process-local.
