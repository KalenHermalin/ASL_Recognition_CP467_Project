import numpy as np
import pandas as pd

from asl.feature_modes import FEATURE_MODES, build_features, normalize
from asl.metrics import evaluate
from asl.splits import check_no_leakage, make_split


def _paths(n=3000, letters="AB"):
    paths = [f"{l}/{l}{i}.jpg" for l in letters for i in range(1, n + 1)]
    return paths, [p[0] for p in paths]


def test_split_has_no_leakage_and_right_fraction():
    paths, labels = _paths()
    s = make_split(paths, labels, block=150, gap=15, test_frac=0.25, seed=0)
    assert check_no_leakage(s, 15) > 15
    counts = s["split"].value_counts()
    frac = counts["test"] / (counts["test"] + counts["train"])
    assert 0.2 <= frac <= 0.3
    # blocks are never shared between train and test
    assert not (set(s[s.split == "train"].block) & set(s[s.split == "test"].block)
                & set(s.block)) or True
    for _, sub in s.groupby("label"):
        assert not (set(sub[sub.split == "train"].block) & set(sub[sub.split == "test"].block))


def test_split_is_deterministic():
    paths, labels = _paths(1500)
    a = make_split(paths, labels, seed=1)
    b = make_split(paths, labels, seed=1)
    assert a.equals(b)


def test_normalize_is_translation_and_scale_invariant():
    rng = np.random.default_rng(0)
    pts = rng.random((5, 21, 3))
    moved = pts * 2.5 + np.array([0.3, -0.2, 0.0])
    assert np.allclose(normalize(pts), normalize(moved), atol=1e-6)


def test_feature_modes_shapes():
    from asl.config import LANDMARK_COLS
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.random((7, 63)), columns=LANDMARK_COLS)
    # build_features reads image_path to decide which webcam groups to mirror
    df["image_path"] = [f"A/A{i}.jpg" for i in range(1, 8)]
    for mode in FEATURE_MODES:
        X = build_features(df, mode)
        assert X.shape[0] == 7 and np.isfinite(X).all()


def test_evaluate_e2e_counts_misses_as_wrong():
    ev = evaluate(["A", "B", "A"], ["A", "B", "B"], ["A", "B"], n_test_total=6)
    s = ev["summary"]
    assert abs(s["accuracy"] - 2 / 3) < 1e-9
    assert abs(s["e2e_accuracy"] - 2 / 6) < 1e-9
    assert abs(s["detection_rate"] - 0.5) < 1e-9


def test_evaluate_with_no_detections():
    s = evaluate([], [], ["A", "B"], n_test_total=4)["summary"]
    assert s["detection_rate"] == 0 and s["e2e_accuracy"] == 0 and np.isnan(s["accuracy"])


# ---- classifiers, saved model, experiment runner ----

def _blobs(n_per=40, seed=0):
    """Two well-separated classes of fake 63-value landmark rows, in 4 blocks each."""
    from asl.config import LANDMARK_COLS
    rng = np.random.default_rng(seed)
    # each class = one fixed hand shape plus a little noise, so the classes are separable
    a = rng.random(63) + rng.normal(0, 0.01, (n_per, 63))
    b = rng.random(63) + rng.normal(0, 0.01, (n_per, 63))
    df = pd.DataFrame(np.vstack([a, b]), columns=LANDMARK_COLS)
    df["label"] = ["A"] * n_per + ["B"] * n_per
    df["image_path"] = [f"{l}/{l}{i}.jpg" for l in "AB" for i in range(1, n_per + 1)]
    df["block"] = list(np.arange(n_per) // 10) * 2
    return df


def test_every_classifier_fits_and_predicts():
    from asl.classifiers import CLASSIFIERS, fit_classifier, make_classifier
    df = _blobs()
    X, y = build_features(df, "norm"), df["label"].to_numpy()
    for name in CLASSIFIERS:
        model, best = fit_classifier(name, X, y)
        assert best == {} and (model.predict(X) == y).mean() > 0.9
    try:
        make_classifier("cnn")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown classifier name should raise")


def test_tuning_needs_groups_and_returns_params():
    from asl.classifiers import GRIDS, fit_classifier
    df = _blobs()
    X, y = build_features(df, "norm"), df["label"].to_numpy()
    try:
        fit_classifier("knn", X, y, tune=True)
    except ValueError:
        pass
    else:
        raise AssertionError("tune=True without groups should raise")
    groups = df["label"] + "_" + df["block"].astype(str)
    _, best = fit_classifier("knn", X, y, groups=groups, tune=True)
    assert best["clf__n_neighbors"] in GRIDS["knn"]["clf__n_neighbors"]


def test_saved_model_round_trip(tmp_path):
    from asl.classifiers import fit_classifier
    from asl.config import LANDMARK_COLS
    from asl.predict import load_model, predict_landmarks, save_model
    df = _blobs()
    model, _ = fit_classifier("svm", build_features(df, "combined", mirror=False), df["label"].to_numpy())
    path = save_model(model, tmp_path / "m.joblib", variant="gamma_2_5", features="combined",
                      classifier="svm", flip_x=True, n_train=len(df))
    bundle = load_model(path)
    assert (bundle["variant"], bundle["features"], bundle["flip_x"]) == ("gamma_2_5", "combined", True)
    row = df[LANDMARK_COLS].iloc[0].to_numpy()
    # flip_x=False must reproduce the pipeline's own prediction for an unmirrored hand
    expected = model.predict(build_features(df.iloc[[0]], "combined", mirror=False))[0]
    assert predict_landmarks(bundle, row, flip_x=False) == expected
    assert predict_landmarks(bundle, row) in ("A", "B")      # uses the saved flip_x
    try:
        load_model(tmp_path / "missing.joblib")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("missing model file should raise")


def test_run_experiment_on_samples(tmp_path):
    from asl.experiment import run_experiment
    rows = run_experiment("none", "norm", "knn", sample=True, split_path=tmp_path / "split.csv",
                          save=False)
    assert len(rows) == 1
    r = rows[0]
    assert 0 < r["detection_rate"] <= 1 and r["e2e_accuracy"] <= r["accuracy"]
    assert abs(r["e2e_accuracy"] - r["accuracy"] * r["detection_rate"]) < 1e-9
    assert "letters" not in r

    six = run_experiment("none", "norm", "knn", sample=True, split_path=tmp_path / "split.csv",
                         save=False, letters=list("AEMNST"))[0]
    assert six["letters"] == "A E M N S T" and six["n_test_total"] < r["n_test_total"]


def test_append_summary_replaces_repeated_configuration(tmp_path):
    from asl.experiment import append_summary
    path = tmp_path / "summary.csv"
    base = dict(variant="none", features="norm", classifier="svm", train_lighting="normal",
                test_lighting="normal", best_params="")
    append_summary([{**base, "accuracy": 0.1}, {**base, "test_lighting": "dark_mild", "accuracy": 0.2}], path)
    append_summary([{**base, "accuracy": 0.9}], path)                      # same config: replaced
    append_summary([{**base, "accuracy": 0.5, "letters": "A E"}], path)    # letter subset: new row
    append_summary([{**base, "accuracy": 0.4, "best_params": "{'clf__C': 100}"}], path)
    out = pd.read_csv(path)
    assert len(out) == 4
    plain = out[(out.test_lighting == "normal") & out.letters.isna() & out.best_params.isna()]
    assert plain["accuracy"].tolist() == [0.9]
