"""Landmark normalization and feature extraction (Pranav).

Transforms raw MediaPipe landmarks into consistent feature representations
by correcting handedness, hand position, size and optionally orientation.
Engineered features describe finger bending, separation, extension, thumb
placement and palm direction.

Modes:
    raw       - 63 MediaPipe landmark coordinates before normalization
    norm      - Translation and scale normalization (wrist at origin, scaled by palm size)
    norm_rot  - Translation, scale and rotation normalization (wrist->middle-MCP axis points up)
    eng       - 50 Engineered geometric features (joint angles, distances) from norm landmarks
    combined  - Normalized coordinates and engineered features

Kaggle landmarks are not mirrored based on MediaPipe's handedness.
Recorded webcam landmarks are mirrored based on calibrated signer groups.
Live webcam landmarks can be mirrored using the mirror parameter.
  
No handedness mirroring: the Kaggle set shows one hand throughout and MediaPipe's Left/Right
label is unreliable there (see docs/SCHEMA.md). Webcam data will need the calibrated mirror.

"""
import numpy as np
from asl.data import landmark_array

FEATURE_MODES = ["raw", "norm", "norm_rot", "eng", "combined"]

WRIST = 0
MIDDLE_MCP = 9
THUMB_TIP = 4

# (base, mcp, pip/ip, tip) chains per finger, MediaPipe indices
FINGERS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
TIPS = [4, 8, 12, 16, 20]
PALM = [0, 5, 9, 13, 17]


# Calibrated webcam groups requiring mirroring
MIRROR_GROUPS = ["lucas", "lucas_dim"]

EPSILON = 1e-9


def mirror_landmarks(pts: np.ndarray) -> np.ndarray:
    """Horizontally reflect hand landmarks using x -> 1 - x.

    Supports individual hands (21, 3) and batches of hands (n, 21, 3).
    The original landmark array is preserved.
    """
    pts = pts.copy()
    pts[..., 0] = 1 - pts[..., 0]

    return pts


def get_mirror_mask(df) -> np.ndarray:
    """Identify recorded webcam samples requiring handedness correction.

    Uses calibrated signer folders rather than individual MediaPipe
    handedness labels, which are unreliable on the Kaggle dataset.
    """
    paths = df["image_path"].astype(str)
    paths = paths.str.replace("\\", "/", regex=False)

    folders = paths.str.split("/").str[0]

    return folders.isin(MIRROR_GROUPS).to_numpy()


def normalize(pts: np.ndarray, rotate: bool = False) -> np.ndarray:
    """Normalize landmark position, size and optionally orientation.

    Translates all landmarks relative to the wrist and scales them using
    the wrist-to-middle-MCP distance in the xy plane. Optional rotation
    aligns the palm axis with the negative y-axis.

    Parameters:
        pts: Raw landmark array of shape (n, 21, 3).
        rotate: Whether to normalize rotation in the xy plane.
    Returns:
        Normalized landmark array of shape (n, 21, 3).
    Raises:
        ValueError: Invalid landmark dimensions, non-finite coordinates or a zero-length reference palm.
    """
    pts = np.asarray(pts, dtype=float).copy()

    if pts.ndim != 3 or pts.shape[1:] != (21, 3):
        raise ValueError("Expected landmark shape (n, 21, 3).")

    if not np.all(np.isfinite(pts)):
        raise ValueError("Landmarks contain invalid coordinates.")

    # Translation normalization.
    wrist = pts[:, WRIST:WRIST + 1, :]
    pts = pts - wrist

    # Scale normalization using palm length in the xy plane.
    palm = np.linalg.norm(pts[:, MIDDLE_MCP, :2], axis=1)

    if np.any(palm < EPSILON):
        raise ValueError("Invalid palm length.")

    pts = pts / palm[:, None, None]
    # rotation normalization.
    if rotate:
        vx = pts[:, MIDDLE_MCP, 0]
        vy = pts[:, MIDDLE_MCP, 1]

        theta = -np.arctan2(vx, -vy)

        c = np.cos(theta)
        s = np.sin(theta)

        x = pts[:, :, 0].copy()
        y = pts[:, :, 1].copy()

        pts[:, :, 0] = c[:, None] * x - s[:, None] * y
        pts[:, :, 1] = s[:, None] * x + c[:, None] * y

    return pts


def _distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Calculate Euclidean distances between corresponding landmarks.
    Parameters:
        a: First landmark array of shape (n, 3).
        b: Second landmark array of shape (n, 3).

    Returns:
        Distance array of shape (n,).
    """
    return np.linalg.norm(a - b, axis=1)


def _angle(a: np.ndarray, b: np.ndarray,c: np.ndarray) -> np.ndarray:
    """Calculate the angle at landmark b between segments b->a and b->c.

    Uses the dot product and vector magnitudes to calculate angles
    in radians. Cosine values are clipped to avoid floating-point errors.

    Degenerate segments are assigned a neutral angle of pi/2 to keep
    the resulting features finite.

    Parameters:
        a, b, c: Landmark arrays of shape (n, 3).
    Returns:
        Joint angles of shape (n,), in radians.
    """
    v1 = a - b
    v2 = c - b

    dot = np.sum(v1 * v2, axis=1)
    mag1 = np.linalg.norm(v1, axis=1)
    mag2 = np.linalg.norm(v2, axis=1)
    denominator = mag1 * mag2

    cosine = np.divide(
        dot,
        denominator,
        out=np.zeros_like(dot),
        where=(mag1 > EPSILON) & (mag2 > EPSILON),
    )
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.arccos(cosine)


def _joint_angles(pts: np.ndarray) -> np.ndarray:
    """Calculate three joint angles per finger.

    Measures finger bending using consecutive landmark segments.
    The first angle uses the wrist as the reference for the finger base.

    Returns:
        Joint angle features of shape (n, 15).
    """
    feats = []

    for p1, p2, p3, tip in FINGERS.values():
        feats.append(_angle(pts[:, WRIST], pts[:, p1], pts[:, p2]))
        feats.append(_angle(pts[:, p1], pts[:, p2], pts[:, p3]))
        feats.append(_angle(pts[:, p2], pts[:, p3], pts[:, tip]))

    return np.stack(feats, axis=1)


def _fingertip_distances(pts: np.ndarray) -> np.ndarray:
    """Calculate distances between every unique pair of fingertips.

    Measures finger separation and proximity, including contact
    between the thumb and other fingertips.

    Returns:
        Fingertip distance features of shape (n, 10).
    """
    feats = []

    for i in range(len(TIPS)):
        for j in range(i + 1, len(TIPS)):
            feats.append(_distance(pts[:, TIPS[i]], pts[:, TIPS[j]]))

    return np.stack(feats, axis=1)


def _palm_distances(pts: np.ndarray) -> np.ndarray:
    """Calculate distances from the fingertips to the palm centre.

    The palm centre is estimated using the mean position of the wrist
    and the index, middle, ring and pinky MCP joints.

    Returns:
        Fingertip-to-palm distance features of shape (n, 5).
    """
    centre = pts[:, PALM].mean(axis=1)
    feats = []
    for tip in TIPS:
        feats.append(_distance(pts[:, tip], centre))

    return np.stack(feats, axis=1)


def _wrist_distances(pts: np.ndarray) -> np.ndarray:
    """Calculate distances from each fingertip to the wrist.

    Provides an additional measurement of finger extension relative
    to the hand's normalization reference.

    Returns:
        Fingertip-to-wrist distance features of shape (n, 5).
    """
    feats = []

    for tip in TIPS:
        feats.append(_distance(pts[:, tip], pts[:, WRIST]))

    return np.stack(feats, axis=1)


def _thumb_distances(pts: np.ndarray) -> np.ndarray:
    """Calculate distances from the thumb tip to other finger joints.

    Includes the MCP, PIP and DIP joints of the index, middle, ring
    and pinky fingers to describe thumb placement in closed-hand signs.

    Returns:
        Thumb-to-joint distance features of shape (n, 12).
    """
    feats = []

    for finger in ("index", "middle", "ring", "pinky"):
        mcp, pip, dip, _ = FINGERS[finger]

        for joint in (mcp, pip, dip):
            feats.append(_distance(pts[:, THUMB_TIP], pts[:, joint]))

    return np.stack(feats, axis=1)


def _palm_direction(pts: np.ndarray) -> np.ndarray:
    """Calculate the unit direction vector of the palm axis.

    Uses the wrist-to-middle-MCP vector to preserve directional
    information that is lost when using only distances and joint angles.

    Returns:
        Palm direction features of shape (n, 3).
    """
    direction = pts[:, MIDDLE_MCP] - pts[:, WRIST]

    magnitude = np.linalg.norm(direction, axis=1, keepdims=True)

    return np.divide(
        direction,
        magnitude,
        out=np.zeros_like(direction),
        where=magnitude > EPSILON,
    )


def engineered(pts: np.ndarray) -> np.ndarray:
    """Extract geometric features from normalized hand landmarks.

    Feature groups, in order:
        15 finger joint angles
        10 fingertip-to-fingertip distances
         5 fingertip-to-palm distances
         5 fingertip-to-wrist distances
        12 thumb-to-finger joint distances
         3 palm direction components

    Rotation normalization should not be applied before this function,
    because palm direction is useful for distinguishing ASL letters. 

    Parameters:
        pts: Normalized landmark array of shape (n, 21, 3).
    Returns:
        Engineered feature matrix of shape (n, 50).
    """
    angles = _joint_angles(pts)
    fingertips = _fingertip_distances(pts)
    palm = _palm_distances(pts)
    wrist = _wrist_distances(pts)
    thumb = _thumb_distances(pts)
    direction = _palm_direction(pts)

    return np.hstack([angles,fingertips,palm,wrist,thumb,direction,])


def build_features(df,mode: str = "norm",mirror=None,) -> np.ndarray:
    """Build the requested feature representation for detected hands.

    Parameters:
        df: DataFrame containing successfully detected hand landmarks.
        mode: Feature representation selected from FEATURE_MODES.
        mirror: Handedness correction override.
                None uses calibrated dataset folders.
                True mirrors all supplied hands.
                False disables mirroring.

    Returns:
        Feature matrix of shape (n, d), where d depends on the mode.

    The number and order of input samples are preserved to maintain
    alignment with the classification labels and shared dataset split.
    """
    if mode not in FEATURE_MODES:
        raise ValueError(
            f"Unknown feature mode {mode!r}; "
            f"choose from {FEATURE_MODES}"
        )

    raw = landmark_array(df)
    pts = raw.reshape(-1, 21, 3).copy()

    if not np.all(np.isfinite(pts)):
        raise ValueError("Landmarks contain invalid coordinates.")

    # Determine handedness correction for recorded or live samples.
    if mirror is None:
        mask = get_mirror_mask(df)
    else:
        mask = np.full(len(pts), mirror, dtype=bool)

    pts[mask] = mirror_landmarks(pts[mask])

    # Raw coordinate representation before geometric normalization.
    if mode == "raw":
        return pts.reshape(len(pts), 63)

    # Rotation is only applied in the norm_rot feature mode.
    npts = normalize(pts, rotate=(mode == "norm_rot"))

    if mode in ("norm", "norm_rot"):
        return npts.reshape(len(npts), 63)

    eng = engineered(npts)

    if mode == "eng":
        return eng

    return np.hstack([npts.reshape(len(npts), 63),eng,])