import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from asl.config import DATA_DIR, LANDMARK_COLS, LETTERS, MODEL_PATH, ROOT
from asl.webcam_classifier import StablePrediction, load_demo, predict_letter, train_demo
from asl.feature_modes import build_features
from asl.splits import DEFAULT_SPLIT_PATH


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    path = tmp_path_factory.mktemp("webcam") / "demo.joblib"
    bundle = train_demo(DATA_DIR / "samples/landmarks_gamma_2_5_sample.csv", path)
    return path, bundle


def test_updated_features_and_training_split(trained):
    _, bundle = trained
    split = pd.read_csv(DEFAULT_SPLIT_PATH)
    paths = set(bundle["training_image_paths"])
    assert paths <= set(split.loc[split["split"] == "train", "image_path"])
    assert not paths & set(split.loc[split["split"] != "train", "image_path"])
    assert bundle["training_rows"] == len(paths) == 1478
    assert bundle["feature_count"] == bundle["model"].n_features_in_ == 113
    assert set(bundle["model"].classes_) == set(LETTERS)


def test_live_prediction_mirrors_once_through_shared_api(trained):
    path, _ = trained
    bundle = load_demo(path)
    samples = pd.read_csv(DATA_DIR / "samples/landmarks_gamma_2_5_sample.csv")
    rows = samples[samples["detected"] == 1].groupby("label").head(1)
    expected = bundle["model"].predict(build_features(rows, "combined", mirror=False))
    for (_, row), prediction in zip(rows.iterrows(), expected):
        points = row[LANDMARK_COLS].to_numpy(dtype=float).reshape(21, 3)
        original = points.copy()
        assert predict_letter(bundle, points, "right") == prediction
        reflected = points.copy()
        reflected[:, 0] = 1.0 - reflected[:, 0]
        assert predict_letter(bundle, reflected, "left") == prediction
        np.testing.assert_array_equal(points, original)


def test_shared_modes_accept_live_coordinates_without_image_paths():
    samples = pd.read_csv(DATA_DIR / "samples/landmarks_gamma_2_5_sample.csv")
    live = samples.loc[samples["detected"] == 1, LANDMARK_COLS].head(1)
    dimensions = {"raw": 63, "norm": 63, "norm_rot": 63, "eng": 50, "combined": 113}
    for mode, size in dimensions.items():
        for mirror in (False, True):
            features = build_features(live, mode, mirror=mirror)
            assert features.shape == (1, size)
            assert np.isfinite(features).all()


def test_stale_feature_cache_requires_retraining(trained, tmp_path):
    _, bundle = trained
    stale = {**bundle, "feature_signature": "outdated"}
    path = tmp_path / "stale.joblib"
    joblib.dump(stale, path)
    with pytest.raises(ValueError, match="shared feature code changed"):
        load_demo(path)


def test_prediction_clears_on_hand_loss_and_sign_change():
    stable = StablePrediction()
    for _ in range(4):
        assert stable.update("A") is None
    assert stable.update("A") == "A"
    assert stable.update("B") is None
    assert stable.update(None) is None
    assert not stable.history
    for _ in range(4):
        assert stable.update("B") is None
    assert stable.update("B") == "B"


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="MediaPipe model is downloaded during setup")
def test_mediapipe_video_adapter_and_square_preview():
    script = ROOT / "scripts" / "webcam_demo.py"
    code = f"""
import importlib.util
import numpy as np
spec = importlib.util.spec_from_file_location('webcam_demo', {str(script)!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
frame = module.square_frame(np.zeros((720, 1280, 3), dtype=np.uint8))
assert frame.shape == (400, 400, 3)
with module.video_landmarker() as detector:
    for timestamp in (0, 1):
        result = module.extract_video(detector, frame, timestamp)
        assert not result.detected
        canvas = module.render(frame, result, None, 'left', True, True, 'gamma_2_5', 0)
        assert canvas.shape == (750, 1000, 3)
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, timeout=45)
    assert result.returncode == 0, result.stderr
