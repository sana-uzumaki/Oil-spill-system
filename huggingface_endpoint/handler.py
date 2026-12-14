"""Single-slot POSEatSea cloud inference handler.

Supported tasks: sar, ais, trajectory. Only one task/model is resident at a
time; concurrent calls are rejected. Checkpoints are loaded lazily and swapped.
"""
import base64
import gc
import io
import math
import threading
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import segmentation_models_pytorch as smp

MODEL_SIZE = 512
FEATURE_ORDER = [
    "speed", "course", "rot", "msg_type", "status", "accuracy",
    "course_diff", "rot_diff", "speed_diff", "lat_diff", "long_diff",
]
AE_THRESHOLD = 1.104481
MAX_AIS_ROWS = 30000
LAT_MIN, LAT_MAX = -20.565386666666665, -20.05773333333333
LON_MIN, LON_MAX = 57.725333333333325, 58.37872
SPEED_MAX = 19.3
RELIABLE_COURSE_BANDS = ((200.0, 290.0), (20.0, 110.0))


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(11, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(),
            nn.Linear(8, 4),
        )
        self.decoder = nn.Sequential(
            nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 16), nn.ReLU(),
            nn.Linear(16, 11),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class LSTMTrajectoryModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(6, 128, 2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(128, 2)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class EndpointHandler:
    def __init__(self, path=""):
        self.root = Path(path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._slot = threading.Lock()
        self._active_task = None
        self._active_model = None
        print("POSEatSea endpoint ready; models load one at a time.")

    def _state(self, filename):
        p = self.root / filename
        if not p.is_file():
            raise FileNotFoundError(f"Missing model artefact: {filename}")
        state = torch.load(p, map_location="cpu", weights_only=True)
        if isinstance(state, dict):
            state = state.get("state_dict", state.get("model_state_dict", state))
        cleaned = {}
        for key, value in state.items():
            if hasattr(value, "shape"):
                name = key.removeprefix("module.").removeprefix("model.")
                cleaned[name] = value
        return cleaned

    def _unload(self):
        self._active_model = None
        self._active_task = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _activate(self, task):
        if self._active_task == task and self._active_model is not None:
            return self._active_model
        self._unload()

        if task == "sar":
            model = smp.Unet(
                encoder_name="mit_b2", encoder_weights=None,
                in_channels=3, classes=5,
            )
            model.load_state_dict(self._state("best_sar_model.pth"), strict=True)
            model.to(self.device).eval()
        elif task == "ais":
            model = Autoencoder()
            model.load_state_dict(self._state("ais_phase1_autoencoder.pth"), strict=True)
            model.to(self.device).eval()
            scaler = joblib.load(self.root / "ais_phase1_scaler.joblib")
            if getattr(scaler, "n_features_in_", 11) != 11:
                raise ValueError("AIS StandardScaler must have exactly 11 features.")
            model = (model, scaler)
        elif task == "trajectory":
            model = LSTMTrajectoryModel()
            model.load_state_dict(self._state("trajectory_lstm_baseline.pth"), strict=True)
            model.to(self.device).eval()
        else:
            raise ValueError("task must be one of: sar, ais, trajectory")

        self._active_task = task
        self._active_model = model
        return model

    def __call__(self, data):
        if not isinstance(data, dict):
            raise ValueError("Request body must be a JSON object.")
        task = data.get("task", "sar")
        if not self._slot.acquire(blocking=False):
            raise RuntimeError("Model endpoint is busy; only one inference may run at a time.")
        try:
            model = self._activate(task)
            if task == "sar":
                return self._sar(model, data)
            if task == "ais":
                return self._ais(model, data)
            if task == "trajectory":
                return self._trajectory(model, data)
            raise ValueError("Unsupported task.")
        finally:
            self._slot.release()

    def _sar(self, model, data):
        encoded = data.get("inputs")
        if not isinstance(encoded, str):
            raise ValueError("SAR task requires base64 PNG in 'inputs'.")
        raw = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(raw)) as source:
            image = source.convert("RGB").resize(
                (MODEL_SIZE, MODEL_SIZE), Image.Resampling.BILINEAR
            )
        # Training interface: RGB float32 in [0, 1], no ImageNet normalization.
        arr = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probs = torch.softmax(model(tensor), dim=1)[0]
        labels = probs.argmax(dim=0).cpu().numpy().astype(np.uint8)
        oil_mask = (labels == 1).astype(np.uint8) * 255
        confidence = np.clip(probs[1].cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
        mask_buf, conf_buf = io.BytesIO(), io.BytesIO()
        Image.fromarray(oil_mask, mode="L").save(mask_buf, format="PNG")
        Image.fromarray(confidence, mode="L").save(conf_buf, format="PNG")
        return {
            "mask_png_base64": base64.b64encode(mask_buf.getvalue()).decode("ascii"),
            "confidence_png_base64": base64.b64encode(conf_buf.getvalue()).decode("ascii"),
        }

    def _ais(self, bundle, data):
        if data.get("features") is not None:
            features = np.asarray(data["features"], dtype=np.float64)
            if features.ndim == 1:
                features = features.reshape(1, -1)
        else:
            pings = data.get("pings")
            if not isinstance(pings, list) or not pings:
                raise ValueError("AIS requires either an N×11 features matrix or a non-empty raw pings list.")
            if len(pings) > MAX_AIS_ROWS:
                raise ValueError(f"AIS request exceeds the {MAX_AIS_ROWS}-ping safety limit.")
            indexed = sorted(
                enumerate(pings),
                key=lambda pair: (str(pair[1].get("mmsi", "0")), str(pair[1].get("timestamp", ""))),
            )
            rows = [None] * len(pings)
            previous = {}
            for original_index, ping in indexed:
                required = ("speed", "course", "rot", "msg_type", "status", "accuracy", "latitude", "longitude")
                if any(k not in ping for k in required):
                    raise ValueError("Raw AIS pings require speed, course, rot, msg_type, status, accuracy, latitude and longitude.")
                vessel = str(ping.get("mmsi", "0"))
                current = {k: float(ping[k]) for k in required}
                prior = previous.get(vessel)
                if prior is None:
                    diffs = [0.0] * 5
                else:
                    diffs = [
                        current["course"] - prior["course"],
                        current["rot"] - prior["rot"],
                        current["speed"] - prior["speed"],
                        current["latitude"] - prior["latitude"],
                        current["longitude"] - prior["longitude"],
                    ]
                diffs[0] = ((diffs[0] + 180.0) % 360.0) - 180.0
                rows[original_index] = [
                    current["speed"], current["course"], current["rot"],
                    current["msg_type"], current["status"], current["accuracy"],
                    *diffs,
                ]
                previous[vessel] = current
            features = np.asarray(rows, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != 11 or not len(features):
            raise ValueError("AIS input must produce a non-empty matrix with 11 columns in documented FEATURE_ORDER.")
        if len(features) > MAX_AIS_ROWS or not np.isfinite(features).all():
            raise ValueError("AIS input exceeds the row limit or contains non-finite values.")
        model, scaler = bundle
        scaled = scaler.transform(features)
        x = torch.as_tensor(scaled, dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            recon = model(x).cpu().numpy()
        errors = (scaled - recon) ** 2
        scores = errors.mean(axis=1)
        results = []
        for i, score in enumerate(scores):
            flagged = bool(score >= AE_THRESHOLD)
            ratio = float(score / AE_THRESHOLD)
            severity = "normal" if not flagged else ("critical" if ratio >= 5 else "high" if ratio >= 2 else "elevated")
            top = int(errors[i].argmax())
            results.append({
                "ping_index": i,
                "score": round(float(score), 6),
                "is_anomaly": flagged,
                "severity": severity,
                "threshold": AE_THRESHOLD,
                "top_feature": FEATURE_ORDER[top],
            })
        return {
            "count": len(results),
            "flagged": sum(1 for x in results if x["is_anomaly"]),
            "results": results,
            "feature_order": FEATURE_ORDER,
            "guidance": "Flags nominate pings for review; the detector has 0.93 precision and 0.408 recall. An unflagged ping is not an all-clear.",
        }

    @staticmethod
    def _haversine(lat1, lon1, lat2, lon2):
        p1, p2 = math.radians(lat1), math.radians(lat2)
        dp, dl = math.radians(lat2-lat1), math.radians(lon2-lon1)
        a = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
        return 6371.0 * 2 * math.asin(math.sqrt(a))

    def _trajectory(self, model, data):
        history = data.get("history")
        if not isinstance(history, list) or len(history) != 8:
            raise ValueError("Trajectory task requires exactly 8 chronological pings.")
        required = ("latitude", "longitude", "speed", "course", "rot")
        rows = []
        for p in history:
            if not isinstance(p, dict) or any(k not in p for k in required):
                raise ValueError("Each trajectory ping requires latitude, longitude, speed, course and rot.")
            rows.append([float(p[k]) for k in required])

        seq = np.asarray(rows, dtype=np.float64)
        if not np.isfinite(seq).all():
            raise ValueError("Trajectory history contains non-finite values.")
        lat, lon, speed, course, rot = [seq[:, i] for i in range(5)]
        outside = [
            i for i, (la, lo) in enumerate(zip(lat, lon))
            if not (LAT_MIN <= la <= LAT_MAX and LON_MIN <= lo <= LON_MAX)
        ]
        if outside:
            raise ValueError("Trajectory input is outside the model's Mauritius AOI; prediction refused.")

        warnings = []
        if all(p.get("timestamp") for p in history):
            from datetime import datetime
            stamps = [datetime.fromisoformat(str(p["timestamp"]).replace("Z", "+00:00")) for p in history]
            if any(stamps[i] <= stamps[i-1] for i in range(1, len(stamps))):
                raise ValueError("Trajectory timestamps must be strictly chronological.")
            gaps = sorted((stamps[i] - stamps[i-1]).total_seconds() for i in range(1, len(stamps)))
            median_gap = gaps[len(gaps)//2]
            if median_gap > 150:
                warnings.append(f"Median ping gap {median_gap:.0f}s exceeds the model's ~60s training cadence.")
        mean_course = float(np.mean(course[-3:])) % 360
        if not any(lo <= mean_course <= hi for lo, hi in RELIABLE_COURSE_BANDS):
            warnings.append("Recent heading is outside the model's reliable NE-SW course bands.")
        if float(np.mean(speed)) < 0.5:
            warnings.append("Vessel is nearly stationary; next-position prediction is degraded.")
        if float(np.max(speed)) > SPEED_MAX:
            warnings.append("Speed exceeds the training ceiling and is clipped.")

        norm = seq.astype(np.float32).copy()
        norm[:, 0] = (lat - LAT_MIN) / (LAT_MAX - LAT_MIN + 1e-9)
        norm[:, 1] = (lon - LON_MIN) / (LON_MAX - LON_MIN + 1e-9)
        norm[:, 2] = np.clip(speed, 0, SPEED_MAX) / SPEED_MAX
        radians = np.radians(course)
        sin_c, cos_c = np.sin(radians), np.cos(radians)
        norm[:, 4] = np.clip(rot, -128, 128) / 128.0
        x = np.concatenate([norm[:, :3], sin_c[:, None], cos_c[:, None], norm[:, 4:5]], axis=1)
        tensor = torch.as_tensor(x[None, ...], dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            pred = model(tensor).cpu().numpy()[0]
        pred_lat = float(pred[0] * (LAT_MAX - LAT_MIN) + LAT_MIN)
        pred_lon = float(pred[1] * (LON_MAX - LON_MIN) + LON_MIN)
        step = self._haversine(float(lat[-1]), float(lon[-1]), pred_lat, pred_lon)
        result = {
            "predicted": {"lat": pred_lat, "lon": pred_lon},
            "last_known": {"lat": float(lat[-1]), "lon": float(lon[-1])},
            "step_km": round(step, 4),
            "assessment": {
                "usable": True,
                "confidence": "degraded" if warnings else "nominal",
                "warnings": warnings,
                "blockers": [],
            },
        }
        actual = data.get("actual_next")
        if isinstance(actual, dict) and "latitude" in actual and "longitude" in actual:
            deviation = self._haversine(pred_lat, pred_lon, float(actual["latitude"]), float(actual["longitude"]))
            result["deviation_km"] = round(deviation, 4)
        else:
            result["deviation_km"] = None
        return result
