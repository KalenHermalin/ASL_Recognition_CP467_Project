"""Train and use the webcam classifier."""
from collections import Counter, deque
import hashlib
from pathlib import Path
import shutil
import ssl
import urllib.request

import certifi
import joblib
import numpy as np
import pandas as pd
import sklearn

from asl.classifiers import make_classifier
from asl.config import LANDMARK_COLS, LETTERS, MODEL_PATH, MODEL_URL, ROOT
from asl.feature_modes import FEATURE_MODES, build_features
from asl.splits import DEFAULT_SPLIT_PATH

DEMO_MODEL_PATH = ROOT / "models" / "webcam_demo.joblib"


def feature_signature() -> str:
    return hashlib.sha256(Path(__file__).with_name("feature_modes.py").read_bytes()).hexdigest()


def ensure_hand_model() -> Path:
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size:
        return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = MODEL_PATH.with_suffix(".part")
    print("Downloading the MediaPipe hand model...", flush=True)
    try:
        context = ssl.create_default_context()
        context.load_verify_locations(cafile=certifi.where())
        with urllib.request.urlopen(MODEL_URL, timeout=60, context=context) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if temp.stat().st_size < 100_000:
            raise RuntimeError("The hand model download was incomplete")
        temp.replace(MODEL_PATH)
    except Exception:
        temp.unlink(missing_ok=True)
        raise
    return MODEL_PATH


def train_demo(csv_path: Path, output: Path = DEMO_MODEL_PATH,
               variant: str = "gamma_2_5", features: str = "combined",
               split_path: Path = DEFAULT_SPLIT_PATH) -> dict:
    if features not in FEATURE_MODES:
        raise ValueError(f"Unknown features: {features}")
    frame = pd.read_csv(csv_path)
    required = {"image_path", "label", "detected", *LANDMARK_COLS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Landmark CSV is missing columns: {sorted(missing)}")
    if "variant" in frame and set(frame["variant"].dropna()) != {variant}:
        raise ValueError(f"CSV preprocessing must match --variant {variant}")
    if "lighting" in frame and set(frame["lighting"].dropna()) != {"normal"}:
        raise ValueError("Use a normal-light training CSV")
    split = pd.read_csv(split_path)
    frame = frame.merge(split[["image_path", "split"]], on="image_path",
                        how="inner", validate="one_to_one")
    frame = frame.loc[(frame["split"] == "train") & (frame["detected"] == 1)].copy()
    frame = frame.loc[np.isfinite(frame[LANDMARK_COLS].to_numpy(dtype=float)).all(axis=1)]
    frame = frame.loc[frame["label"].isin(LETTERS)]
    missing_letters = set(LETTERS) - set(frame["label"])
    if missing_letters:
        raise ValueError(f"No usable training rows for: {sorted(missing_letters)}")
    print(f"Training SVM on {len(frame):,} detected training rows / 24 letters...", flush=True)
    feature_matrix = build_features(frame, features)
    model = make_classifier("svm").fit(feature_matrix, frame["label"])
    bundle = {
        "format_version": 2,
        "feature_signature": feature_signature(),
        "feature_count": feature_matrix.shape[1],
        "sklearn_version": sklearn.__version__,
        "model": model,
        "variant": variant,
        "features": features,
        "training_rows": len(frame),
        "training_csv": Path(csv_path).name,
        "training_image_paths": frame["image_path"].tolist(),
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    joblib.dump(bundle, temp)
    temp.replace(output)
    return bundle


def load_demo(path: Path = DEMO_MODEL_PATH) -> dict:
    if not Path(path).is_file():
        raise FileNotFoundError("Letter classifier missing. Run demo.py --setup first.")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or bundle.get("format_version") != 2:
        raise ValueError("Unrecognized demo model. Run demo.py --setup again.")
    if bundle.get("feature_signature") != feature_signature():
        raise ValueError("The shared feature code changed. Run demo.py --setup again.")
    if bundle.get("sklearn_version") != sklearn.__version__:
        raise ValueError("The installed scikit-learn version changed. Run demo.py --setup again.")
    return bundle


def predict_letter(bundle: dict, landmarks: np.ndarray, hand: str) -> str:
    if hand not in {"left", "right"}:
        raise ValueError("Signing hand must be left or right")
    points = np.asarray(landmarks, dtype=float).reshape(1, 63)
    frame = pd.DataFrame(points, columns=LANDMARK_COLS)
    feature_matrix = build_features(frame, bundle["features"], mirror=(hand == "left"))
    return str(bundle["model"].predict(feature_matrix)[0])


class StablePrediction:
    """Smooth predictions and reset when no hand is detected."""
    def __init__(self, window: int = 5, votes: int = 4):
        self.history = deque(maxlen=window)
        self.window = window
        self.votes = votes

    def clear(self) -> None:
        self.history.clear()

    def update(self, letter: str | None) -> str | None:
        if letter is None:
            self.clear()
            return None
        self.history.append(letter)
        candidate, count = Counter(self.history).most_common(1)[0]
        if len(self.history) == self.window and count >= self.votes and candidate == letter:
            return candidate
        return None
