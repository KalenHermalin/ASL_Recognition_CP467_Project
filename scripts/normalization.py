"""Test and visualize hand landmark normalization and feature extraction.

Verifies handedness correction, translation, scale and rotation normalization
using MediaPipe landmarks from the existing CSV datasets. Tests mathematical
invariance, feature dimensions, invalid coordinates and preservation of the
original landmark data.

Provides a visualization of each normalization stage to verify the resulting
hand geometry. Supports both Kaggle and calibrated webcam landmark datasets.

Usage: python scripts/normalization.py --csv PATH [--index 0 | --label LETTER] [--no-plot]

ex: 
    python scripts/normalization.py --csv data/landmarks/landmarks_none.csv --no-plot

If you would like to create a .txt file stored in /results/report/normalization:

    python scripts/normalization.py --csv data/landmarks/landmarks_none.csv --no-plot > results/report/normalization/normalization_none.txt
    python scripts/normalization.py --csv data/landmarks/landmarks_gamma_2_5.csv --no-plot > results/report/normalization/normalization_gamma_2_5.txt
    python scripts/normalization.py --csv data/landmarks/landmarks_webcam_none.csv --no-plot > results/report/normalization/normalization_webcam_none.txt

Author: Pranav Gunasekaran


"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from asl.data import landmark_array
from asl.feature_modes import (
    mirror_landmarks,
    get_mirror_mask,
    normalize,
    build_features,
    WRIST,
    MIDDLE_MCP,
)


# MediaPipe landmark connections defining the hand skeleton.
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                              # Palm
]

# Expected number of features produced by each feature mode.
FEATURE_DIMENSIONS = {
    "raw": 63,
    "norm": 63,
    "norm_rot": 63,
    "eng": 50,
    "combined": 113,
}


def load_landmarks(filename: str):
    """Load detected hand landmarks from a CSV file.

    Parameters:     filename: Path to the landmark CSV.
    Returns:
        df: DataFrame containing successfully detected hands.
        pts: Landmark array of shape (n, 21, 3).
    Raises:         ValueError: If the CSV contains no detected hands.
    """
    df = pd.read_csv(filename)
    total = len(df)

    df = df[df["detected"] == 1].reset_index(drop=True)

    if df.empty:
        raise ValueError("No detected hands in CSV.")

    pts = landmark_array(df).reshape(-1, 21, 3)

    print(f"CSV: {filename}")
    print(f"Total images: {total}")
    print(f"Detected hands: {len(df)}")
    print(f"Missed detections: {total - len(df)}")
    print(f"Landmark shape: {pts.shape}\n")

    return df, pts


def test_mirroring(pts: np.ndarray) -> None:
    """Verify that horizontal reflection changes only the x coordinates."""
    mirrored = mirror_landmarks(pts)

    assert np.allclose(mirrored[:, :, 0], 1 - pts[:, :, 0])
    assert np.allclose(mirrored[:, :, 1:], pts[:, :, 1:])

    print("[PASS] Handedness mirroring")


def test_translation(pts: np.ndarray) -> None:
    """Verify that translation places the wrist at the origin."""
    normalized = normalize(pts)
    assert np.allclose(normalized[:, WRIST], 0)

    print("[PASS] Translation normalization")


def test_scale(pts: np.ndarray) -> None:
    """Verify that the normalized palm length is one in the xy plane."""
    normalized = normalize(pts)
    palm = np.linalg.norm(normalized[:, MIDDLE_MCP, :2], axis=1)
    assert np.allclose(palm, 1)

    print("[PASS] Scale normalization")


def test_rotation(pts: np.ndarray) -> None:
    """Verify that rotation aligns the palm axis with the negative y-axis."""
    normalized = normalize(pts, rotate=True)

    assert np.allclose(normalized[:, MIDDLE_MCP, 0], 0, atol=1e-7)
    assert np.allclose(normalized[:, MIDDLE_MCP, 1], -1, atol=1e-7)

    print("[PASS] Rotation normalization")


def test_translation_invariance(pts: np.ndarray) -> None:
    """Verify that translating a hand does not change its normalized landmarks."""
    original = normalize(pts)
    offset = np.array([0.25, -0.15, 0.1])
    translated = normalize(pts + offset)
    assert np.allclose(original, translated)

    print("[PASS] Translation invariance")


def test_scale_invariance(pts: np.ndarray) -> None:
    """Verify that uniform scaling does not change normalized landmarks."""
    original = normalize(pts)
    scaled = normalize(pts * 2.5)
    assert np.allclose(original, scaled)

    print("[PASS] Scale invariance")


def test_rotation_invariance(pts: np.ndarray) -> None:
    """Verify rotation invariance when rotation normalization is enabled.

    Applies a 45-degree rotation in the xy plane and compares the
    resulting normalized landmarks with the original normalized landmarks.
    """
    original = normalize(pts, rotate=True)
    rotated = pts.copy()

    theta = np.radians(45)
    c, s = np.cos(theta), np.sin(theta)

    x = rotated[:, :, 0].copy()
    y = rotated[:, :, 1].copy()

    rotated[:, :, 0] = c * x - s * y
    rotated[:, :, 1] = s * x + c * y

    normalized = normalize(rotated, rotate=True)

    assert np.allclose(original, normalized, atol=1e-7)

    print("[PASS] Rotation invariance")


def test_mirror_mask() -> None:
    """Verify that mirroring follows calibrated dataset groups.

    Kaggle samples must remain unchanged regardless of MediaPipe's
    handedness label. Lucas's recorded webcam samples require mirroring
    under both normal and dim lighting. (He took his samples with his left hand)
    """
    df = pd.DataFrame({
        "image_path": [
            "A/A1.jpg",
            "B/B1.jpg",
            "lucas/A/img1.jpg",
            "lucas_dim/B/img1.jpg",
        ],
        "handedness": [
            "Left",
            "Right",
            "Left",
            "Right",
        ],
    })

    expected = np.array([False, False, True, True])
    actual = get_mirror_mask(df)

    assert np.array_equal(actual, expected)

    print("[PASS] Calibrated dataset mirroring")


def test_original_data(pts: np.ndarray) -> None:
    """Verify that normalization does not modify the original landmark array."""
    original = pts.copy()

    mirror_landmarks(pts)
    normalize(pts)
    normalize(pts, rotate=True)

    assert np.array_equal(pts, original)

    print("[PASS] Original landmarks preserved")


def test_feature_modes(df: pd.DataFrame) -> None:
    """Verify the dimensions and numerical validity of each feature mode.

    All feature modes must preserve the number and order of input samples
    so that the feature matrix remains aligned with the classification labels.
    """
    for mode, count in FEATURE_DIMENSIONS.items():
        features = build_features(df, mode)

        assert features.shape == (len(df), count)
        assert np.all(np.isfinite(features))

        print(f"[PASS] {mode}: {features.shape}")


def test_invalid_coordinates(pts: np.ndarray) -> None:
    """Verify that landmarks containing invalid coordinates are rejected."""
    invalid = pts[:1].copy()
    invalid[0, 0, 0] = np.nan

    try:
        normalize(invalid)
    except ValueError:
        print("[PASS] Invalid coordinate detection")
    else:
        raise AssertionError("Invalid coordinates were not rejected.")


def test_zero_palm(pts: np.ndarray) -> None:
    """Verify that a zero-length palm is rejected before scale normalization."""
    invalid = pts[:1].copy()
    invalid[:, MIDDLE_MCP, :2] = invalid[:, WRIST, :2]

    try:
        normalize(invalid)
    except ValueError:
        print("[PASS] Zero palm length detection")
    else:
        raise AssertionError("Zero palm length was not rejected.")


def run_tests(df: pd.DataFrame, pts: np.ndarray) -> None:
    """Execute all mathematical and feature validation tests."""
    print("NORMALIZATION TESTS")
    print("-" * 40)

    test_mirroring(pts)
    test_translation(pts)
    test_scale(pts)
    test_rotation(pts)

    test_translation_invariance(pts)
    test_scale_invariance(pts)
    test_rotation_invariance(pts)

    test_mirror_mask()
    test_original_data(pts)
    test_feature_modes(df)
    test_invalid_coordinates(pts)
    test_zero_palm(pts)

    print("-" * 40)
    print("All tests passed.\n")


def draw_hand(ax, pts: np.ndarray, title: str, show_indices: bool = False) -> None:
    """Draw a two-dimensional projection of the hand landmarks.

    Parameters:
        ax: Matplotlib axes used for the visualization.
        pts: Landmark array of shape (21, 3).
        title: Title of the subplot.
        show_indices: Whether to display landmark indices.

    The wrist and middle MCP are highlighted to show the reference
    points used for translation, scale and rotation normalization.
    """
    for a, b in CONNECTIONS:
        ax.plot(
            [pts[a, 0], pts[b, 0]],
            [pts[a, 1], pts[b, 1]],
            color="black",
        )

    ax.scatter(pts[:, 0], pts[:, 1],color="blue", s=25,)

    # Highlight the normalization reference landmarks.
    ax.scatter(pts[WRIST, 0], pts[WRIST, 1],color="red", s=60,)
    ax.scatter(pts[MIDDLE_MCP, 0], pts[MIDDLE_MCP, 1],color="green", s=60,)

    ax.plot(
        [pts[WRIST, 0], pts[MIDDLE_MCP, 0]],
        [pts[WRIST, 1], pts[MIDDLE_MCP, 1]],
        color="green", linestyle="--",
    )

    if show_indices:
        for i in range(21):
            ax.annotate(str(i), (pts[i, 0], pts[i, 1]),fontsize=8,)

    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)

    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal", adjustable="box")

    # MediaPipe image coordinates increase downwards along the y-axis.
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3)


def visualize_normalization(df: pd.DataFrame, pts: np.ndarray,index: int = 0) -> None:
    """Visualize the normalization stages for a selected detected hand.

    Displays the original landmarks, handedness-corrected landmarks,
    wrist-centred landmarks, scale-normalized landmarks and
    rotation-normalized landmarks.

    Parameters:
        df: DataFrame containing detected hand samples.
        pts: Landmark array of shape (n, 21, 3).
        index: Index of the detected hand to visualize.
    """
    original = pts[index:index + 1].copy()
    mask = get_mirror_mask(df)

    corrected = original.copy()

    if mask[index]:
        corrected = mirror_landmarks(corrected)

    translated = corrected - corrected[:, WRIST:WRIST + 1, :]
    normalized = normalize(corrected)
    rotated = normalize(corrected, rotate=True)

    label = df.iloc[index]["label"]
    image = df.iloc[index]["image_path"]

    print("NORMALIZATION VISUALIZATION")
    print("-" * 40)
    print(f"Letter: {label}")
    print(f"Image: {image}")
    print(f"Mirroring: {mask[index]}")
    print(f"Original wrist: {original[0, WRIST]}")
    print(f"Normalized wrist: {normalized[0, WRIST]}")
    print(f"Rotated middle MCP: {rotated[0, MIDDLE_MCP]}")

    palm = np.linalg.norm(normalized[0, MIDDLE_MCP, :2])
    print(f"Normalized palm length: {palm:.6f}\n")

    fig, axes = plt.subplots(1, 5, figsize=(20, 5))

    draw_hand(axes[0], original[0], "Original", True)
    draw_hand(axes[1], corrected[0], "Handedness Corrected")
    draw_hand(axes[2], translated[0], "Translated")
    draw_hand(axes[3], normalized[0], "Scaled")
    draw_hand(axes[4], rotated[0], "Rotated")

    # Use matching image-space limits for the original and reflected hand.
    for ax in axes[:2]:
        ax.set_xlim(0, 1)
        ax.set_ylim(1, 0)

    # Use matching coordinate limits for the normalization stages.
    extent = max(
        np.abs(translated[:, :, :2]).max(),
        np.abs(normalized[:, :, :2]).max(),
        np.abs(rotated[:, :, :2]).max(),
    ) * 1.1

    for ax in axes[2:]:
        ax.set_xlim(-extent, extent)
        ax.set_ylim(extent, -extent)

    fig.suptitle(f"Landmark Normalization - Letter {label}")

    plt.tight_layout()
    plt.show()


def main() -> None:
    """Parse command-line arguments and run normalization tests."""
    parser = argparse.ArgumentParser(description="Test and visualize hand landmark normalization.")

    parser.add_argument(
        "--csv", required=True,
        help="Path to the landmark CSV file.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--index", type=int, default=0,
        help="Index of the detected hand to visualize (default: 0).",
    )
    selection.add_argument(
        "--label", type=str,
        help="ASL letter to visualize.",
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Run mathematical tests without visualization.",
    )

    args = parser.parse_args()

    df, pts = load_landmarks(args.csv)
    run_tests(df, pts)

    if args.no_plot:
        return

    index = args.index

    if args.label is not None:
        matches = np.flatnonzero(df["label"].to_numpy() == args.label.upper())
        if len(matches) == 0:
            raise ValueError(f"Letter {args.label!r} not found.")
        index = matches[0]
    if index < 0 or index >= len(df):
        raise ValueError("Invalid landmark index.")

    visualize_normalization(df, pts, index)


if __name__ == "__main__":
    main()