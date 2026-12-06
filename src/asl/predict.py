"""Saved model + single-frame prediction for the live demo (Mustafa).

A saved model is one joblib file holding the fitted sklearn pipeline together with the
settings it was trained with (preprocessing variant, feature mode, flip-x), so the demo
cannot accidentally pair a model with the wrong preprocessing or features.

    from asl.predict import Predictor
    predictor = Predictor()                     # loads models/asl_classifier.joblib
    out = predictor.predict(frame_bgr)          # frame from cv2.VideoCapture
    out["label"]        # "A".."Y", or None when no hand was found
    out["detected"]     # bool
    out["result"]       # LandmarkResult, for asl.landmarks.draw_landmarks(frame, out["result"])
"""
from pathlib import Path

import joblib
import pandas as pd

from asl.config import LANDMARK_COLS, ROOT
from asl.feature_modes import build_features

DEFAULT_MODEL_PATH = ROOT / "models" / "asl_classifier.joblib"


def save_model(model, path=DEFAULT_MODEL_PATH, *, variant: str, features: str, classifier: str,
               flip_x: bool = False, **info) -> Path:
    """Write the fitted pipeline plus its settings to one joblib file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "variant": variant, "features": features,
                 "classifier": classifier, "flip_x": bool(flip_x), **info}, path)
    return path


def load_model(path=DEFAULT_MODEL_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run scripts/export_model.py first")
    return joblib.load(path)


def predict_landmarks(bundle: dict, landmarks, flip_x: bool | None = None) -> str:
    """Classify one hand from its 63 raw MediaPipe values (x0,y0,z0 ... x20,y20,z20)."""
    df = pd.DataFrame([list(landmarks)], columns=LANDMARK_COLS)
    mirror = bundle["flip_x"] if flip_x is None else flip_x
    X = build_features(df, bundle["features"], mirror=bool(mirror))
    return str(bundle["model"].predict(X)[0])


class Predictor:
    """Owns the saved classifier and one MediaPipe object; call predict(frame) per frame.

    flip_x: None = use the setting saved with the model. Set True when the signer's hand is the
    opposite one from the training data (see docs/SCHEMA.md, handedness note).
    """

    def __init__(self, model_path=DEFAULT_MODEL_PATH, flip_x: bool | None = None,
                 min_detection_conf: float = 0.5) -> None:
        from asl.landmarks import HandLandmarker  # imported here so loading a model needs no MediaPipe
        self.bundle = load_model(model_path)
        self.flip_x = self.bundle["flip_x"] if flip_x is None else bool(flip_x)
        self.variant = self.bundle["variant"]
        self._landmarker = HandLandmarker(min_detection_conf=min_detection_conf)

    def predict(self, frame_bgr) -> dict:
        from asl.preprocessing import apply_variant
        result = self._landmarker.extract(apply_variant(frame_bgr, self.variant))
        label = None
        if result.detected:
            label = predict_landmarks(self.bundle, result.landmarks, self.flip_x)
        return {"label": label, "detected": result.detected, "result": result}

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
