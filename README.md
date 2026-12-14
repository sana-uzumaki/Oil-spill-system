# OILTRACE — Oil Spill Intelligence Console

React + FastAPI prototype for satellite-image oil-spill analysis and maritime investigation.

## Architecture
- React/Vite frontend.
- Small FastAPI API on Render.
- Cloud inference through a private Hugging Face Inference Endpoint.
- No PyTorch, torchvision, segmentation-models-pytorch, or model checkpoint is loaded on Render.

The API forwards uploaded image bytes to the configured Hugging Face endpoint. The endpoint must run the trained oil-spill segmentation model and return the mask contract below. Model RAM and inference compute stay off the 512 MB Render service.

## Hugging Face endpoint setup
1. Open the Hugging Face model repository that contains best_sar_model.pth (currently 23f2003521/poseatsea-weights).
2. Copy huggingface_endpoint/handler.py and huggingface_endpoint/requirements.txt from this GitHub repository into the root of that Hugging Face model repository, alongside best_sar_model.pth. Keep the checkpoint file name unchanged.
3. Create a Hugging Face Inference Endpoint from that model repository and select the custom handler deployment option. The handler accepts JSON with a base64 PNG in the inputs field and returns JSON with:
   - mask_png_base64: base64-encoded grayscale PNG; non-zero pixels indicate oil.
   - confidence_png_base64: optional base64-encoded grayscale PNG; 0–255 represents oil confidence.
4. Set these Render environment variables:
   - HF_ENDPOINT_URL: HTTPS URL of the deployed endpoint.
   - HF_TOKEN: Hugging Face token with permission to call the endpoint.
   - CORS_ORIGINS: comma-separated exact frontend origins.
5. Never put HF_TOKEN in frontend code or commit it to Git.

A live endpoint and valid token are required for analysis. The backend returns a clear configuration error if endpoint settings are missing.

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

Set VITE_API_BASE_URL=http://localhost:8000 in the frontend environment for local development.

## API
- GET / — service information.
- GET /api/health — health and inference configuration status.
- POST /api/analyze — multipart upload with field name file.
- GET /api/vessels — synthetic demonstration AIS candidates.
- GET /api/drift — synthetic demonstration drift path.

## Deployment
Render start command:

    uvicorn app.main:app --host 0.0.0.0 --port $PORT

Set the Render health check path to /api/health.

The Render API only handles image validation, HTTPS forwarding, and mask rendering. Cloud endpoint cost, availability, latency, and cold starts depend on the Hugging Face endpoint plan and hardware.

## Important limitations
- The endpoint model must be trained and validated for the actual input imagery (for example, Sentinel-1 VV/VH SAR). An ordinary vision/chat model such as Grok can describe an image but does not replace pixel-level segmentation.
- The API does not estimate square kilometres without georeferencing and ground sampling distance.
- Origin, drift and vessel candidates remain demonstration data; they are not derived from the image or live AIS.
- Predictions require human review and are not proof of an oil spill or vessel responsibility.
