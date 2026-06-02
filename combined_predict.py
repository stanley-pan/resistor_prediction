"""
combined_predict.py
-------------------
Unified resistance prediction with a confidence-gated ensemble:

  1. Your Stage 2 ResistorClassifier (EfficientNet-B0 + MCDropout) runs first.
     → If softmax confidence >= CONFIDENCE_THRESHOLD, return that prediction.

  2. Fallback: Stanley's band-color YOLO detects individual band colors on
     the same crop, then decodes them to an ohm value via IEC standard.

Usage:
    from combined_predict import load_models, predict_resistance

    models = load_models(
        stage2_pth  = "models/stage2_best.pth",
        class_map   = "models/stage2_class_map.json",
        band_pt     = "models/stanley_band_detector.pt",
    )
    ohm_value, method, confidence = predict_resistance(crop_bgr, models)
"""

import json
import sys
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
from torchvision import models as tv_models

# ── Inline ResistorClassifier (mirrors src/models/stage2_model.py exactly) ──
# Defined here so combined_predict.py has zero imports from src/
class _MCDropout(nn.Dropout):
    def forward(self, x):
        return F.dropout(x, self.p, training=True, inplace=self.inplace)

class _ResistorClassifier(nn.Module):
    def __init__(self, num_classes: int, dropout_p: float = 0.3):
        super().__init__()
        backbone = tv_models.efficientnet_b0(weights=None)
        self.features = backbone.features
        self.pool  = nn.AdaptiveAvgPool2d(1)
        self.drop1 = _MCDropout(dropout_p)
        self.fc1   = nn.Linear(1280, 512)
        self.drop2 = _MCDropout(dropout_p)
        self.fc2   = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        x = self.drop1(x)
        x = F.relu(self.fc1(x))
        x = self.drop2(x)
        return self.fc2(x)

# ── Stanley's canonical color list ──────────────────────────────────────────
CANONICAL_CLASSES = [
    'black', 'blue', 'brown', 'gold', 'gray', 'green',
    'orange', 'red', 'violet', 'white', 'yellow'
]

COLOR_DIGIT = {
    'black': 0, 'brown': 1, 'red': 2, 'orange': 3, 'yellow': 4,
    'green': 5, 'blue': 6, 'violet': 7, 'gray': 8, 'white': 9,
}
COLOR_MULTIPLIER = {
    'black': 1, 'brown': 10, 'red': 100, 'orange': 1_000,
    'yellow': 10_000, 'green': 100_000, 'blue': 1_000_000,
    'gold': 0.1, 'silver': 0.01, 'white': 1_000_000_000,
}

CONFIDENCE_THRESHOLD = 0.85


# ──────────────────────────────────────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────────────────────────────────────

def load_models(
    stage2_pth: str = "models/stage2_best.pth",
    class_map:  str = "models/stage2_class_map.json",
    band_pt:    str = "models/stanley_band_detector.pt",
    device:     str = "auto",
) -> Dict[str, Any]:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    # ── Load class map ───────────────────────────────────────────────────────
    with open(class_map) as f:
        class_map_data = json.load(f)

    # handles {ohm_str: idx} or {idx_str: ohm_str}
    first_key = list(class_map_data.keys())[0]
    if first_key.lstrip('-').isdigit() and isinstance(list(class_map_data.values())[0], (int, float)):
        idx2ohm = {int(k): float(v) for k, v in class_map_data.items()}
    else:
        idx2ohm = {int(v): float(k) for k, v in class_map_data.items()}

    # ── Infer num_classes from the checkpoint itself (avoids size mismatch) ──
    ckpt = torch.load(stage2_pth, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    num_classes = state["fc2.weight"].shape[0]
    print(f"[combined_predict] Checkpoint has {num_classes} classes")

    # ── Build model with correct size and load weights ───────────────────────
    classifier = _ResistorClassifier(num_classes=num_classes)
    classifier.load_state_dict(state)
    classifier.to(device).eval()
    print(f"[combined_predict] ResistorClassifier loaded, device={device}")

    # ── Stanley's band detector ──────────────────────────────────────────────
    band_model = None
    if band_pt and Path(band_pt).exists():
        from ultralytics import YOLO
        band_model = YOLO(str(band_pt))
        print(f"[combined_predict] Band detector loaded from {band_pt}")
    else:
        print(f"[combined_predict] WARNING: band_pt '{band_pt}' not found — fallback disabled")

    return {
        "classifier": classifier,
        "idx2ohm":    idx2ohm,
        "band_model": band_model,
        "device":     device,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Inference helpers
# ──────────────────────────────────────────────────────────────────────────────

_TRANSFORM = T.Compose([
    T.ToPILImage(),
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _classifier_predict(crop_bgr: np.ndarray, models: Dict) -> Tuple[float, float]:
    """Run ResistorClassifier on a BGR crop. Returns (ohm_value, confidence)."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    x = _TRANSFORM(rgb).unsqueeze(0).to(models["device"])
    with torch.no_grad():
        logits = models["classifier"](x)
        probs  = torch.softmax(logits, dim=1)[0]
        top_idx    = int(probs.argmax())
        confidence = float(probs[top_idx])
    ohm_value = models["idx2ohm"].get(top_idx, 0.0)
    return ohm_value, confidence


def _decode_bands_to_ohms(band_colors: list) -> Optional[float]:
    """Decode ordered color name list → ohm value. Supports 4-band and 5-band."""
    significant = [b for b in band_colors if b in COLOR_DIGIT]
    multiplier_band = None
    for b in reversed(band_colors):
        if b in COLOR_MULTIPLIER:
            multiplier_band = b
            break
    if len(significant) < 2 or multiplier_band is None:
        return None
    try:
        if len(significant) >= 3:
            value = (COLOR_DIGIT[significant[0]] * 100
                     + COLOR_DIGIT[significant[1]] * 10
                     + COLOR_DIGIT[significant[2]]) * COLOR_MULTIPLIER[multiplier_band]
        else:
            value = (COLOR_DIGIT[significant[0]] * 10
                     + COLOR_DIGIT[significant[1]]) * COLOR_MULTIPLIER[multiplier_band]
        return float(value)
    except (KeyError, IndexError):
        return None


def _band_detector_predict(crop_bgr: np.ndarray, models: Dict) -> Optional[float]:
    """Run Stanley's band YOLO, sort left→right, decode to ohms."""
    band_model = models.get("band_model")
    if band_model is None:
        return None
    results = band_model(crop_bgr, verbose=False)
    if not results or len(results[0].boxes) == 0:
        return None
    boxes     = results[0].boxes
    cls_ids   = boxes.cls.cpu().numpy().astype(int)
    x_centers = boxes.xywh[:, 0].cpu().numpy()
    order     = np.argsort(x_centers)
    band_colors = [CANONICAL_CLASSES[cls_ids[i]] for i in order]
    return _decode_bands_to_ohms(band_colors)


# ──────────────────────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────────────────────

def predict_resistance(
    crop_bgr:  np.ndarray,
    models:    Dict,
    threshold: float = CONFIDENCE_THRESHOLD,
) -> Tuple[Optional[float], str, Optional[float]]:
    """
    Predict resistance from a BGR crop.
    Returns (ohm_value, method, confidence).
    method: 'efficientnet' | 'band_detector' | 'efficientnet_low_conf' | 'failed'
    """
    # Primary: ResistorClassifier
    try:
        ohms, conf = _classifier_predict(crop_bgr, models)
        if conf >= threshold:
            return ohms, "efficientnet", conf
    except Exception as e:
        print(f"[combined_predict] Classifier error: {e}")
        conf, ohms = 0.0, None

    # Fallback: Stanley's band detector
    try:
        band_ohms = _band_detector_predict(crop_bgr, models)
        if band_ohms is not None:
            return band_ohms, "band_detector", None
    except Exception as e:
        print(f"[combined_predict] Band detector error: {e}")

    # Last resort: return low-conf EfficientNet result anyway
    if ohms is not None:
        return ohms, "efficientnet_low_conf", conf

    return None, "failed", None


if __name__ == "__main__":
    image_path = sys.argv[1] if len(sys.argv) > 1 else None
    loaded = load_models()
    if image_path:
        crop = cv2.imread(image_path)
        ohms, method, conf = predict_resistance(crop, loaded)
        conf_str = f"{conf:.3f}" if conf is not None else "N/A"
        print(f"\nResult: {ohms} Ω  |  method={method}  |  confidence={conf_str}")
    else:
        print("Models loaded OK. Pass an image path as argument to test inference.")