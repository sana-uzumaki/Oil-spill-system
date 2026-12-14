"""Custom Hugging Face Inference Endpoint handler for POSEatSea SAR weights.

Copy this file and requirements.txt into the HF model repository alongside
best_sar_model.pth, then deploy that repository as a custom Inference Endpoint.
"""
import base64
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import segmentation_models_pytorch as smp

MODEL_SIZE = 512

class EndpointHandler:
    def __init__(self, path=""):
        model_path = Path(path) / "best_sar_model.pth"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {model_path}")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = smp.Unet(
            encoder_name="mit_b2",
            encoder_weights=None,
            in_channels=3,
            classes=5,
        )
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, dict):
            state = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint))
        else:
            state = checkpoint
        cleaned = {}
        for key, value in state.items():
            if not hasattr(value, "shape"):
                continue
            name = key.removeprefix("module.").removeprefix("model.")
            cleaned[name] = value
        missing, unexpected = self.model.load_state_dict(cleaned, strict=False)
        if len(missing) > 20:
            raise RuntimeError(f"Checkpoint architecture mismatch: {len(missing)} missing tensors")
        self.model.to(self.device).eval()
        print(f"POSEatSea loaded on {self.device}; missing={len(missing)}, unexpected={len(unexpected)}")

    def __call__(self, data):
        if not isinstance(data, dict) or not isinstance(data.get("inputs"), str):
            raise ValueError("Expected JSON body with base64 image in the inputs field.")
        image_bytes = base64.b64decode(data["inputs"], validate=True)
        with Image.open(io.BytesIO(image_bytes)) as source:
            image = source.convert("RGB").resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        array = (array - mean) / std
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]
        labels = probabilities.argmax(dim=0).cpu().numpy().astype(np.uint8)
        oil_probability = probabilities[1].cpu().numpy()
        oil_mask = (labels == 1).astype(np.uint8) * 255
        confidence = np.clip(oil_probability * 255.0, 0, 255).astype(np.uint8)
        mask_buffer = io.BytesIO()
        confidence_buffer = io.BytesIO()
        Image.fromarray(oil_mask, mode="L").save(mask_buffer, format="PNG")
        Image.fromarray(confidence, mode="L").save(confidence_buffer, format="PNG")
        return {
            "mask_png_base64": base64.b64encode(mask_buffer.getvalue()).decode("ascii"),
            "confidence_png_base64": base64.b64encode(confidence_buffer.getvalue()).decode("ascii"),
        }
