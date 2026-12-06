"""Test engineered hand landmark features for ASL recognition.

Verifies the mathematical correctness of joint angles, Euclidean distances,
finger extension, thumb placement and palm direction. Tests individual
feature groups, feature ordering and invariance using synthetic landmarks
and the existing landmark CSV datasets.

Usage: python scripts/test_landmark_features.py --csv PATH

ex: python scripts/landmark_features.py --csv data/landmarks/landmarks_none.csv
    python scripts/landmark_features.py --csv data/landmarks/landmarks_gamma_2_5.csv
    python scripts/landmark_features.py --csv data/landmarks/landmarks_webcam_none.csv

If you want to create a .txt file stored in /results/report/normalization

    python scripts/landmark_features.py --csv data/landmarks/landmarks_none.csv > results/report/normalization/features_none.txt
    python scripts/landmark_features.py --csv data/landmarks/landmarks_gamma_2_5.csv > results/report/normalization/features_gamma_2_5.txt
    python scripts/landmark_features.py --csv data/landmarks/landmarks_webcam_none.csv > results/report/normalization/features_webcam_none.txt

Author: Pranav Gunasekaran
"""

import argparse

import numpy as np
import pandas as pd

from asl.data import landmark_array
from asl.feature_modes import (
    WRIST,
    MIDDLE_MCP,
    THUMB_TIP,
    TIPS,
    PALM,
    FINGERS,
    normalize,
    engineered,
    build_features,
    mirror_landmarks,
    get_mirror_mask,
    _distance,
    _angle,
    _joint_angles,
    _fingertip_distances,
    _palm_distances,
    _wrist_distances,
    _thumb_distances,
    _palm_direction,
)


# Expected dimensions of individual engineered feature groups.
FEATURE_GROUPS = {
    "Joint angles": 15,
    "Fingertip distances": 10,
    "Palm distances": 5,
    "Wrist distances": 5,
    "Thumb distances": 12,
    "Palm direction": 3,
}


def load_landmarks(filename: str):
    """Load successfully detected hands from a landmark CSV.

    Returns the original DataFrame and normalized landmark array.
    Applies calibrated handedness correction before normalization.
    """
    df = pd.read_csv(filename)
    total = len(df)

    df = df[df["detected"] == 1].reset_index(drop=True)

    if df.empty:
        raise ValueError("No detected hands in CSV.")

    pts = landmark_array(df).reshape(-1, 21, 3).copy()

    mask = get_mirror_mask(df)
    pts[mask] = mirror_landmarks(pts[mask])

    pts = normalize(pts)

    print(f"CSV: {filename}")
    print(f"Total images: {total}")
    print(f"Detected hands: {len(df)}")
    print(f"Missed detections: {total - len(df)}")
    print(f"Mirrored hands: {np.count_nonzero(mask)}")
    print(f"Normalized landmark shape: {pts.shape}\n")

    return df, pts


def test_distance() -> None:
    """Verify Euclidean distance using known coordinates."""
    a = np.array([[0.0, 0.0, 0.0]])
    b = np.array([[3.0, 4.0, 0.0]])

    distance = _distance(a, b)

    assert np.allclose(distance, 5.0)

    # Distance between identical points must be zero.
    assert np.allclose(_distance(a, a), 0.0)

    # Verify that depth contributes to the distance.
    c = np.array([[1.0, 2.0, 2.0]])

    assert np.allclose(_distance(a, c), 3.0)

    print("[PASS] Euclidean distance")


def test_angles() -> None:
    """Verify joint angle calculations using known vector directions."""
    b = np.array([[0.0, 0.0, 0.0]])
    a = np.array([[1.0, 0.0, 0.0]])

    # Opposite vectors produce a straight angle.
    c = np.array([[-1.0, 0.0, 0.0]])

    assert np.allclose(_angle(a, b, c), np.pi)

    # Perpendicular vectors produce a right angle.
    c = np.array([[0.0, 1.0, 0.0]])

    assert np.allclose(_angle(a, b, c), np.pi / 2)

    # Parallel vectors produce a zero angle.
    c = np.array([[2.0, 0.0, 0.0]])

    assert np.allclose(_angle(a, b, c), 0.0)

    print("[PASS] Joint angle calculations")


def test_degenerate_angle() -> None:
    """Verify handling of zero-length segments in angle calculations."""
    a = np.array([[0.0, 0.0, 0.0]])
    b = np.array([[0.0, 0.0, 0.0]])
    c = np.array([[1.0, 0.0, 0.0]])

    angle = _angle(a, b, c)

    assert np.all(np.isfinite(angle))
    assert np.allclose(angle, np.pi / 2)

    print("[PASS] Degenerate angle handling")


def test_joint_angles(pts: np.ndarray) -> None:
    """Verify the number, range and ordering of finger joint angles."""
    angles = _joint_angles(pts)

    assert angles.shape == (len(pts), 15)
    assert np.all(np.isfinite(angles))

    # Angles must be between zero and pi radians.
    assert np.all(angles >= 0)
    assert np.all(angles <= np.pi)

    index = 0

    for p1, p2, p3, tip in FINGERS.values():
        expected = [
            _angle(pts[:, WRIST], pts[:, p1], pts[:, p2]),
            _angle(pts[:, p1], pts[:, p2], pts[:, p3]),
            _angle(pts[:, p2], pts[:, p3], pts[:, tip]),
        ]

        for angle in expected:
            assert np.allclose(angles[:, index], angle)
            index += 1

    print(f"[PASS] Joint angle features: {angles.shape}")


def test_fingertip_distances(pts: np.ndarray) -> None:
    """Verify distances between all unique fingertip pairs."""
    distances = _fingertip_distances(pts)

    assert distances.shape == (len(pts), 10)
    assert np.all(np.isfinite(distances))
    assert np.all(distances >= 0)

    index = 0

    for i in range(len(TIPS)):
        for j in range(i + 1, len(TIPS)):
            difference = pts[:, TIPS[i]] - pts[:, TIPS[j]]
            expected = np.sqrt(np.sum(difference ** 2, axis=1))
            assert np.allclose(distances[:, index], expected)

            index += 1
    print(f"[PASS] Fingertip distances: {distances.shape}")


def test_palm_distances(pts: np.ndarray) -> None:
    """Verify fingertip distances from the estimated palm centre."""
    distances = _palm_distances(pts)

    assert distances.shape == (len(pts), 5)
    assert np.all(np.isfinite(distances))
    assert np.all(distances >= 0)

    centre = (
        pts[:, 0]
        + pts[:, 5]
        + pts[:, 9]
        + pts[:, 13]
        + pts[:, 17]
    ) / 5

    for i, tip in enumerate(TIPS):
        expected = np.linalg.norm(pts[:, tip] - centre, axis=1)
        assert np.allclose(distances[:, i], expected)

    print(f"[PASS] Palm distances: {distances.shape}")


def test_wrist_distances(pts: np.ndarray) -> None:
    """Verify fingertip distances relative to the normalized wrist."""
    distances = _wrist_distances(pts)

    assert distances.shape == (len(pts), 5)
    assert np.all(np.isfinite(distances))
    assert np.all(distances >= 0)

    # The normalized wrist is at the origin.
    expected = np.linalg.norm(pts[:, TIPS], axis=2)

    assert np.allclose(distances, expected)
    print(f"[PASS] Wrist distances: {distances.shape}")


def test_thumb_distances(pts: np.ndarray) -> None:
    """Verify thumb-tip distances to the MCP, PIP and DIP joints."""
    distances = _thumb_distances(pts)

    assert distances.shape == (len(pts), 12)
    assert np.all(np.isfinite(distances))
    assert np.all(distances >= 0)

    joints = [
        5, 6, 7,
        9, 10, 11,
        13, 14, 15,
        17, 18, 19,
    ]

    for i, joint in enumerate(joints):
        expected = np.linalg.norm(pts[:, THUMB_TIP] - pts[:, joint],axis=1)

        assert np.allclose(distances[:, i], expected)

    print(f"[PASS] Thumb distances: {distances.shape}")


def test_palm_direction(pts: np.ndarray) -> None:
    """Verify that palm direction is represented by a unit vector."""
    direction = _palm_direction(pts)

    assert direction.shape == (len(pts), 3)
    assert np.all(np.isfinite(direction))

    magnitude = np.linalg.norm(direction, axis=1)

    assert np.allclose(magnitude, 1.0)

    expected = pts[:, MIDDLE_MCP] - pts[:, WRIST]
    expected = expected / np.linalg.norm(expected, axis=1, keepdims=True)

    assert np.allclose(direction, expected)

    print(f"[PASS] Palm direction: {direction.shape}")


def test_engineered_features(pts: np.ndarray) -> None:
    """Verify engineered feature dimensions, values and ordering."""
    features = engineered(pts)

    assert features.shape == (len(pts), 50)
    assert np.all(np.isfinite(features))

    assert np.allclose(features[:, 0:15], _joint_angles(pts))
    assert np.allclose(features[:, 15:25], _fingertip_distances(pts))
    assert np.allclose(features[:, 25:30], _palm_distances(pts))
    assert np.allclose(features[:, 30:35], _wrist_distances(pts))
    assert np.allclose(features[:, 35:47], _thumb_distances(pts))
    assert np.allclose(features[:, 47:50], _palm_direction(pts))

    print(f"[PASS] Engineered feature ordering: {features.shape}")


def test_translation_invariance(pts: np.ndarray) -> None:
    """Verify that engineered features are invariant to translation."""
    original = engineered(normalize(pts))
    offset = np.array([0.4, -0.2, 0.1])
    translated = engineered(normalize(pts + offset))

    assert np.allclose(original, translated, atol=1e-7)

    print("[PASS] Engineered feature translation invariance")


def test_scale_invariance(pts: np.ndarray) -> None:
    """Verify that engineered features are invariant to uniform scaling."""
    original = engineered(normalize(pts))
    scaled = engineered(normalize(pts * 2.5))

    assert np.allclose(original, scaled, atol=1e-7)

    print("[PASS] Engineered feature scale invariance")

def test_rotation_features(pts: np.ndarray) -> None:
    """Verify geometric invariance while preserving palm direction.

    Joint angles and distances should remain unchanged under an
    in-plane rotation. Palm direction should change accordingly.
    """
    original = engineered(pts)

    rotated = pts.copy()

    theta = np.radians(45)
    c, s = np.cos(theta), np.sin(theta)

    x = rotated[:, :, 0].copy()
    y = rotated[:, :, 1].copy()

    rotated[:, :, 0] = c * x - s * y
    rotated[:, :, 1] = s * x + c * y

    features = engineered(rotated)

    # Angles and distances are rotation invariant.
    assert np.allclose(
        original[:, :47],
        features[:, :47],
        atol=1e-7,
    )

    # Palm direction must follow the applied rotation.
    expected = original[:, 47:50].copy()

    x = expected[:, 0].copy()
    y = expected[:, 1].copy()

    expected[:, 0] = c * x - s * y
    expected[:, 1] = s * x + c * y

    assert np.allclose(
        features[:, 47:50],
        expected,
        atol=1e-7,
    )

    print("[PASS] Rotation invariance of angles and distances")
    print("[PASS] Preservation of palm orientation")


def test_combined_features(df: pd.DataFrame) -> None:
    """Verify that combined features contain both feature representations."""
    normalized = build_features(df, "norm")
    geometric = build_features(df, "eng")
    combined = build_features(df, "combined")

    assert combined.shape == (len(df), 113)

    assert np.allclose(combined[:, :63], normalized)
    assert np.allclose(combined[:, 63:], geometric)

    print(f"[PASS] Combined feature integration: {combined.shape}")


def test_mirror_override(df: pd.DataFrame) -> None:
    """Verify explicit mirroring overrides used by the live demonstration."""
    sample = df.iloc[:1]

    original = build_features(sample, "raw", mirror=False)
    mirrored = build_features(sample, "raw", mirror=True)

    original = original.reshape(-1, 21, 3)
    mirrored = mirrored.reshape(-1, 21, 3)

    assert np.allclose( mirrored[:, :, 0],1 - original[:, :, 0],)
    assert np.allclose(mirrored[:, :, 1:],original[:, :, 1:],)

    print("[PASS] Explicit webcam mirroring override")


def test_original_data(pts: np.ndarray) -> None:
    """Verify that feature extraction preserves the landmark array."""
    original = pts.copy()

    engineered(pts)
    assert np.array_equal(pts, original)
    print("[PASS] Original landmarks preserved")


def print_feature_summary(pts: np.ndarray) -> None:
    """Report descriptive statistics for the engineered feature groups."""
    features = engineered(pts)

    print("\nENGINEERED FEATURE SUMMARY")
    print("-" * 70)

    print(
        f"{'Feature group':<24}"
        f"{'Count':>8}"
        f"{'Min':>12}"
        f"{'Max':>12}"
        f"{'Mean':>12}"
    )

    start = 0

    for name, count in FEATURE_GROUPS.items():
        end = start + count
        group = features[:, start:end]
        print(
            f"{name:<24}"
            f"{count:>8}"
            f"{group.min():>12.4f}"
            f"{group.max():>12.4f}"
            f"{group.mean():>12.4f}"
        )
        start = end

    print("-" * 70)
    print(f"Total engineered features: {features.shape[1]}")
    print(f"Total samples: {features.shape[0]}")


def run_tests(df: pd.DataFrame, pts: np.ndarray) -> None:
    """Execute all engineered feature validation tests."""
    print("ENGINEERED FEATURE TESTS")
    print("-" * 50)

    test_distance()
    test_angles()
    test_degenerate_angle()

    test_joint_angles(pts)
    test_fingertip_distances(pts)
    test_palm_distances(pts)
    test_wrist_distances(pts)
    test_thumb_distances(pts)
    test_palm_direction(pts)

    test_engineered_features(pts)

    test_translation_invariance(pts)
    test_scale_invariance(pts)
    test_rotation_features(pts)

    test_combined_features(df)
    test_mirror_override(df)
    test_original_data(pts)

    print("-" * 50)
    print("All feature tests passed.")


def main() -> None:
    """Parse command-line arguments and execute feature validation."""
    parser = argparse.ArgumentParser(description="Test engineered landmark features.")
    parser.add_argument("--csv",required=True,help="Path to the landmark CSV file.",)

    args = parser.parse_args()
    df, pts = load_landmarks(args.csv)
    run_tests(df, pts)
    print_feature_summary(pts)


if __name__ == "__main__":
    main()