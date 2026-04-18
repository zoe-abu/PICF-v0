# -*- coding: utf-8 -*-
"""
OpenFace CSV -> Global Feature Extraction
Similarity normalization + modality-specific Savitzky-Golay + SG derivatives.

Extended version:
1) Region features are decomposed into scalar proxy streams:
   Ψ_z = {c_{z,x}(t), c_{z,y}(t), ||ċ_z(t)||, σ_z(t), s_{z,def}(t)}
2) Oculomotor features are extended with pupil-center scalar proxy streams:
   Φ(p) = {x_t, y_t, ||dp/dt||, ||d²p/dt²||}
   using left pupil index 96 and right pupil index 97.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.signal import savgol_filter
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# -----------------------------------------------------------------------------
# Similarity normalization (inlined to remove extra module dependency)
# -----------------------------------------------------------------------------
def _to_numeric_array(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


def _interpolate_array(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).interpolate(method="linear", limit_direction="both").to_numpy(dtype=float)


def _compute_anchor_centroid(df: pd.DataFrame, indices: List[int]) -> Optional[np.ndarray]:
    cols_x = [f"lm_{i}_x" for i in indices]
    cols_y = [f"lm_{i}_y" for i in indices]

    if not all(c in df.columns for c in cols_x + cols_y):
        return None

    x = df[cols_x].apply(pd.to_numeric, errors="coerce").mean(axis=1).to_numpy(dtype=float)
    y = df[cols_y].apply(pd.to_numeric, errors="coerce").mean(axis=1).to_numpy(dtype=float)
    return np.column_stack([x, y])


def _collect_landmark_indices(df: pd.DataFrame) -> List[int]:
    ids = []
    for c in df.columns:
        if c.startswith("lm_") and c.endswith("_x"):
            try:
                idx = int(c.split("_")[1])
            except (ValueError, IndexError):
                continue
            if f"lm_{idx}_y" in df.columns:
                ids.append(idx)
    return sorted(set(ids))


def similarity_normalize_landmarks_by_eye_corners(df: pd.DataFrame, config: Dict) -> pd.DataFrame:
    """
    Apply frame-wise similarity normalization to all lm_* points.

    Transform per frame:
    1) Translate midpoint(left_anchor, right_anchor) to origin.
    2) Rotate so eye-corner line is horizontal.
    3) Scale to a fixed inter-corner distance.

    Notes:
    - If anchors are unavailable, returns original df.
    - Invalid frames fall back to original coordinates for robustness.
    """
    out = df.copy()

    if not config.get("enable_similarity_normalization", True):
        return out

    left_indices = config.get("similarity_norm_left_eye_corner_indices", [63, 64, 65])
    right_indices = config.get("similarity_norm_right_eye_corner_indices", [68, 69, 75])

    left_anchor = _compute_anchor_centroid(out, left_indices)
    right_anchor = _compute_anchor_centroid(out, right_indices)
    if left_anchor is None or right_anchor is None:
        return out

    # Keep timeline continuity before frame-wise transform.
    left_anchor = np.column_stack([
        _interpolate_array(left_anchor[:, 0]),
        _interpolate_array(left_anchor[:, 1]),
    ])
    right_anchor = np.column_stack([
        _interpolate_array(right_anchor[:, 0]),
        _interpolate_array(right_anchor[:, 1]),
    ])

    eye_vec = right_anchor - left_anchor
    dist = np.linalg.norm(eye_vec, axis=1)

    min_dist = float(config.get("similarity_norm_min_eye_distance", 1e-6))
    valid = np.isfinite(dist) & (dist > min_dist)
    if not np.any(valid):
        return out

    theta = np.arctan2(eye_vec[:, 1], eye_vec[:, 0])
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    midpoint = 0.5 * (left_anchor + right_anchor)

    target_dist = float(config.get("similarity_norm_target_interocular_distance", 1.0))
    eps = float(config.get("epsilon", 1e-9))
    scale = target_dist / (dist + eps)

    landmark_indices = config.get("similarity_norm_landmark_indices")
    if not landmark_indices:
        landmark_indices = _collect_landmark_indices(out)

    for i in landmark_indices:
        x_col = f"lm_{i}_x"
        y_col = f"lm_{i}_y"
        if x_col not in out.columns or y_col not in out.columns:
            continue

        x = _to_numeric_array(out[x_col])
        y = _to_numeric_array(out[y_col])

        # Fill per-point gaps to avoid transform propagation of NaN.
        if np.isnan(x).any():
            x = _interpolate_array(x)
        if np.isnan(y).any():
            y = _interpolate_array(y)

        x0 = x - midpoint[:, 0]
        y0 = y - midpoint[:, 1]

        # Rotate by -theta: [x'; y'] = R(-theta) * [x0; y0]
        x_rot = cos_t * x0 + sin_t * y0
        y_rot = -sin_t * x0 + cos_t * y0

        x_norm = x_rot * scale
        y_norm = y_rot * scale

        # Keep original where anchors are invalid.
        x_out = np.where(valid, x_norm, x)
        y_out = np.where(valid, y_norm, y)

        out[x_col] = x_out
        out[y_col] = y_out

    return out


# -----------------------------------------------------------------------------
# Inlined base feature utilities (to keep a single active extractor module)
# -----------------------------------------------------------------------------
AU_MAPPING = {
    "AU_0": "AU01_r",
    "AU_1": "AU02_r",
    "AU_2": "AU04_r",
    "AU_3": "AU06_r",
    "AU_4": "AU09_r",
    "AU_5": "AU12_r",
    "AU_6": "AU25_r",
}

OFFICIAL_AU_TO_CSV = {v: k for k, v in AU_MAPPING.items()}

LMK_LEFT_EAR_UPPER = [61, 62, 63]
LMK_LEFT_EAR_DOWNPER_EYE = [65, 66, 67]
LMK_LEFT_EAR_INNER_EYE = [60, 61, 67]
LMK_LEFT_EAR_OUTER_EYE = [63, 64, 65]

LMK_RIGHT_EAR_UPPER = [69, 70, 71]
LMK_RIGHT_EAR_DOWNPER_EYE = [73, 74, 75]
LMK_RIGHT_EAR_INNER_EYE = [68, 69, 75]
LMK_RIGHT_EAR_OUTER_EYE = [71, 72, 73]

LMK_MAR_UPPER = [78, 79, 80, 90]
LMK_MAR_LOWER = [86, 85, 84, 94]
LMK_MAR_LEFT = [77, 89, 87, 95]
LMK_MAR_RIGHT = [81, 91, 93, 83]

LMK_VER_NOSE_TIP = [56, 57, 58]
LMK_VER_MOUSE_UPPER = [78, 79, 80, 90]
LMK_VER_MOUSE_LOWER = [86, 85, 84, 94]

LMK_SYM_MOUTH_LEFT = [76, 77, 88, 89, 87, 95]
LMK_SYM_MOUTH_RIGHT = [82, 81, 92, 91, 93, 83]
LMK_SYM_NOSE_TIP = [57, 56, 58]

LMK_REGION_LEFT_BROW = list(range(33, 42))
LMK_REGION_RIGHT_BROW = list(range(42, 51))
LMK_REGION_LEFT_EYE = list(range(60, 68))
LMK_REGION_RIGHT_EYE = list(range(68, 76))
LMK_REGION_NOSE = list(range(51, 60))
LMK_REGION_MOUTH = list(range(76, 96))
INNER_LANDMARK_INDICES = list(range(33, 96))


def any_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def get_au_column(df: pd.DataFrame, official_au: str) -> Optional[str]:
    if official_au in df.columns:
        return official_au
    csv_name = OFFICIAL_AU_TO_CSV.get(official_au)
    if csv_name and csv_name in df.columns:
        return csv_name
    return None


def _euclidean_dist(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    return np.linalg.norm(p1 - p2, axis=1)


def _compute_centroid(df: pd.DataFrame, lmk_indices: List[int]) -> Optional[np.ndarray]:
    cols_x = [f"lm_{i}_x" for i in lmk_indices]
    cols_y = [f"lm_{i}_y" for i in lmk_indices]
    if not all(c in df.columns for c in cols_x + cols_y):
        return None
    centroid_x = df[cols_x].mean(axis=1).values
    centroid_y = df[cols_y].mean(axis=1).values
    return np.vstack([centroid_x, centroid_y]).T


def compute_ear_centroid(df: pd.DataFrame, config: dict, eye: str = "left") -> Optional[np.ndarray]:
    if eye == "left":
        upper_lmks = LMK_LEFT_EAR_UPPER
        lower_lmks = LMK_LEFT_EAR_DOWNPER_EYE
        inner_lmks = LMK_LEFT_EAR_INNER_EYE
        outer_lmks = LMK_LEFT_EAR_OUTER_EYE
    else:
        upper_lmks = LMK_RIGHT_EAR_UPPER
        lower_lmks = LMK_RIGHT_EAR_DOWNPER_EYE
        inner_lmks = LMK_RIGHT_EAR_INNER_EYE
        outer_lmks = LMK_RIGHT_EAR_OUTER_EYE

    upper_centroid = _compute_centroid(df, upper_lmks)
    lower_centroid = _compute_centroid(df, lower_lmks)
    inner_centroid = _compute_centroid(df, inner_lmks)
    outer_centroid = _compute_centroid(df, outer_lmks)
    if any(c is None for c in [upper_centroid, lower_centroid, inner_centroid, outer_centroid]):
        return None
    height = _euclidean_dist(upper_centroid, lower_centroid)
    width = _euclidean_dist(inner_centroid, outer_centroid)
    with np.errstate(divide="ignore", invalid="ignore"):
        ear = height / (width + config.get("epsilon", 1e-9))
    return ear


def compute_mar_centroid(df: pd.DataFrame, config: dict) -> Optional[np.ndarray]:
    upper_centroid = _compute_centroid(df, LMK_MAR_UPPER)
    lower_centroid = _compute_centroid(df, LMK_MAR_LOWER)
    left_centroid = _compute_centroid(df, LMK_MAR_LEFT)
    right_centroid = _compute_centroid(df, LMK_MAR_RIGHT)
    if any(c is None for c in [upper_centroid, lower_centroid, left_centroid, right_centroid]):
        return None
    height = _euclidean_dist(upper_centroid, lower_centroid)
    width = _euclidean_dist(left_centroid, right_centroid)
    with np.errstate(divide="ignore", invalid="ignore"):
        mar = height / (width + config.get("epsilon", 1e-9))
    return mar


def compute_vertical_nose_mouth_ratio(df: pd.DataFrame, config: dict) -> Optional[np.ndarray]:
    nose_tip_centroid = _compute_centroid(df, LMK_VER_NOSE_TIP)
    upper_lip_centroid = _compute_centroid(df, LMK_VER_MOUSE_UPPER)
    lower_lip_centroid = _compute_centroid(df, LMK_VER_MOUSE_LOWER)
    if any(c is None for c in [nose_tip_centroid, upper_lip_centroid, lower_lip_centroid]):
        return None
    upper_dist = _euclidean_dist(nose_tip_centroid, upper_lip_centroid)
    lower_dist = _euclidean_dist(nose_tip_centroid, lower_lip_centroid)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = upper_dist / (lower_dist + config.get("epsilon", 1e-9))
    return ratio


def compute_mouth_symmetry(df: pd.DataFrame, config: dict) -> Optional[np.ndarray]:
    left_mouth_centroid = _compute_centroid(df, LMK_SYM_MOUTH_LEFT)
    right_mouth_centroid = _compute_centroid(df, LMK_SYM_MOUTH_RIGHT)
    nose_tip_centroid = _compute_centroid(df, LMK_SYM_NOSE_TIP)
    if any(c is None for c in [left_mouth_centroid, right_mouth_centroid, nose_tip_centroid]):
        return None
    v_l = _euclidean_dist(left_mouth_centroid, nose_tip_centroid)
    v_r = _euclidean_dist(right_mouth_centroid, nose_tip_centroid)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_sym = np.abs(v_l - v_r) / (v_l + v_r + config.get("epsilon", 1e-9))
    return s_sym


# -----------------------------------------------------------------------------
# Generic SG helpers
# -----------------------------------------------------------------------------
def _ensure_odd_window(window_length: int, n: int, polyorder: int) -> Optional[int]:
    if n <= polyorder:
        return None

    w = int(max(3, window_length))
    if w % 2 == 0:
        w += 1

    if w > n:
        w = n if n % 2 == 1 else n - 1

    if w <= polyorder or w < 3:
        return None

    return w


def _interp_series(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).interpolate(method="linear", limit_direction="both").to_numpy(dtype=float)


def _to_numeric(x: pd.Series) -> np.ndarray:
    return pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)


def _modality_from_prefix(prefix: str) -> str:
    if prefix.startswith("01__"):
        return "gaze"
    if prefix.startswith("03__"):
        return "au"
    return "landmark"


def _get_sg_modality_config(config: Dict, modality: str) -> Dict:
    sg_modalities = config.get("savgol_modalities", {})
    modality_cfg = sg_modalities.get(modality, {}) if isinstance(sg_modalities, dict) else {}

    if not isinstance(modality_cfg, dict) or not modality_cfg:
        raise ValueError(
            f"Missing SG config for modality '{modality}'. "
            "Please set savgol_modalities in configs/feature_extraction.yaml or your --config file."
        )

    required = [
        "smooth_window_length",
        "smooth_polyorder",
        "derivative_window_length",
        "derivative_polyorder",
    ]
    missing = [k for k in required if k not in modality_cfg]
    if missing:
        raise ValueError(
            f"Incomplete SG config for modality '{modality}', missing keys: {missing}."
        )

    return modality_cfg


def _savgol_smooth_array(x: np.ndarray, window_length: int, polyorder: int) -> np.ndarray:
    if not HAS_SCIPY:
        return x

    x_in = x.astype(float)
    if np.isnan(x_in).any():
        x_in = _interp_series(x_in)

    w = _ensure_odd_window(window_length, len(x_in), polyorder)
    if w is None:
        return x_in

    try:
        return savgol_filter(x_in, window_length=w, polyorder=polyorder, deriv=0, mode="interp")
    except Exception:
        return x_in


def _savgol_derivative(x: np.ndarray, fps: float, order: int, window_length: int, polyorder: int) -> np.ndarray:
    if order == 0:
        return x.astype(float)

    x_in = x.astype(float)
    if np.isnan(x_in).any():
        x_in = _interp_series(x_in)

    if HAS_SCIPY:
        w = _ensure_odd_window(window_length, len(x_in), max(polyorder, order))
        if w is not None:
            try:
                return savgol_filter(
                    x_in,
                    window_length=w,
                    polyorder=max(polyorder, order),
                    deriv=order,
                    delta=(1.0 / max(fps, 1e-9)),
                    mode="interp",
                )
            except Exception:
                pass

    d = x_in.copy()
    for _ in range(order):
        if len(d) < 2:
            return np.zeros_like(x_in)
        d = np.diff(d) * fps
    if len(d) < len(x_in):
        pad = np.full(len(x_in) - len(d), d[-1] if len(d) else 0.0)
        d = np.concatenate([d, pad])
    return d


def preprocess_modality_savgol(df: pd.DataFrame, config: Dict) -> pd.DataFrame:
    """Apply modality-specific Savitzky-Golay smoothing to raw time series."""
    out = df.copy()

    if not config.get("enable_modality_savgol", True):
        return out

    gaze_cfg = _get_sg_modality_config(config, "gaze")
    gaze_cols = [c for c in out.columns if c in {"gaze_angle_x", "gaze_angle_y", "gaze_angle_X", "gaze_angle_Y", "gaze_yaw", "gaze_pitch"}]
    for col in gaze_cols:
        x = _to_numeric(out[col])
        out[col] = _savgol_smooth_array(x, gaze_cfg["smooth_window_length"], gaze_cfg["smooth_polyorder"])

    lmk_cfg = _get_sg_modality_config(config, "landmark")
    lmk_cols = [c for c in out.columns if c.startswith("lm_") and (c.endswith("_x") or c.endswith("_y"))]
    for col in lmk_cols:
        x = _to_numeric(out[col])
        out[col] = _savgol_smooth_array(x, lmk_cfg["smooth_window_length"], lmk_cfg["smooth_polyorder"])

    au_cfg = _get_sg_modality_config(config, "au")
    au_cols = [c for c in out.columns if (c.startswith("AU") and c.endswith("_r")) or c.startswith("AU_")]
    for col in au_cols:
        x = _to_numeric(out[col])
        out[col] = _savgol_smooth_array(x, au_cfg["smooth_window_length"], au_cfg["smooth_polyorder"])

    return out


# -----------------------------------------------------------------------------
# Unified scalar kinematic mapper (SG derivative backend)
# -----------------------------------------------------------------------------
def extract_kinematic_features_adaptive_savgol(
    s: np.ndarray,
    prefix: str,
    fps: float,
    config: dict = None,
    kappa: int = 0,
    m: Optional[List[int]] = None,
) -> Dict[str, float]:
    """Same feature mapping contract as the original adaptive mapper,
    but derivatives are estimated with Savitzky-Golay."""
    if config is None:
        config = {}
    if m is None:
        m = [1, 1, 1, 1]

    feats = {}
    epsilon = config.get("epsilon", 1e-9)

    if kappa not in {0, 1, 2, 3}:
        raise ValueError(f"kappa must be in {{0,1,2,3}}, got {kappa}")

    s_arr = np.asarray(s, dtype=float)
    valid_count = int(np.sum(~np.isnan(s_arr)))
    min_samples = 4 - kappa
    if len(s_arr) < max(min_samples, 2) or valid_count < max(min_samples, 2):
        return feats

    s_clean = _interp_series(s_arr) if np.isnan(s_arr).any() else s_arr
    if np.isnan(s_clean).any():
        return feats

    modality = _modality_from_prefix(prefix)
    sg_cfg = _get_sg_modality_config(config, modality)
    d_window = int(sg_cfg["derivative_window_length"])
    d_poly = int(sg_cfg["derivative_polyorder"])

    ORDER_NAMES = {0: "pos", 1: "vel", 2: "acc", 3: "jerk"}

    basis = {}
    for k in range(kappa, 4):
        deriv_order = k - kappa
        z_k = _savgol_derivative(s_clean, fps=fps, order=deriv_order, window_length=d_window, polyorder=d_poly)
        basis[k] = z_k

    valid_orders = [k for k in range(kappa, 4) if k in basis and m[k] == 1]
    if not valid_orders:
        return feats

    mode = config.get("top_k_mode", "percentile")
    percentile = config.get("top_k_percentile", 5)
    fixed_k = config.get("top_k_fixed", 10)

    def compute_top_k_stats(z: np.ndarray) -> Tuple[float, float]:
        if len(z) < 3:
            return np.nan, np.nan
        abs_z = np.abs(z)
        if mode == "percentile":
            n_k = max(1, int(len(z) * percentile / 100.0))
        else:
            n_k = min(fixed_k, len(z) // 2)
        if n_k < 1:
            return np.nan, np.nan
        top_k_vals = np.sort(abs_z)[-n_k:]
        return float(np.mean(top_k_vals)), float(np.std(top_k_vals))

    def compute_impulse_ratio(z: np.ndarray, mu_top: float) -> float:
        if len(z) < 1 or np.isnan(mu_top):
            return np.nan
        mu_global = float(np.mean(np.abs(z)))
        return mu_top / (mu_global + epsilon)

    def compute_rms_energy(z: np.ndarray) -> float:
        if len(z) < 1:
            return np.nan
        return float(np.sqrt(np.mean(z ** 2) + epsilon))

    def compute_dispersion(z: np.ndarray) -> Tuple[float, float]:
        if len(z) < 1:
            return np.nan, np.nan
        d_range = float(np.nanmax(z) - np.nanmin(z))
        d_iqr = float(np.nanpercentile(z, 75) - np.nanpercentile(z, 25))
        return d_range, d_iqr

    def compute_global_std(z: np.ndarray) -> float:
        if len(z) < 1:
            return np.nan
        return float(np.nanstd(z))

    for k in valid_orders:
        z = basis[k]
        order_name = ORDER_NAMES[k]

        if k in {1, 2}:
            mu_top, sigma_top = compute_top_k_stats(z)
            if not np.isnan(mu_top):
                feats[f"{prefix}_{order_name}_cap"] = mu_top
            if not np.isnan(sigma_top):
                feats[f"{prefix}_{order_name}_frag"] = sigma_top
            rho_imp = compute_impulse_ratio(z, mu_top)
            if not np.isnan(rho_imp):
                feats[f"{prefix}_{order_name}_mod"] = rho_imp
            e_rms = compute_rms_energy(z)
            if not np.isnan(e_rms):
                feats[f"{prefix}_{order_name}_rms"] = e_rms

        elif k == 3:
            mu_top, _ = compute_top_k_stats(z)
            if not np.isnan(mu_top):
                feats[f"{prefix}_{order_name}_noise"] = mu_top
            e_rms = compute_rms_energy(z)
            if not np.isnan(e_rms):
                feats[f"{prefix}_{order_name}_rms"] = e_rms

        if k in {0, 1, 2}:
            d_range, d_iqr = compute_dispersion(z)
            if not np.isnan(d_range):
                feats[f"{prefix}_{order_name}_range"] = d_range
            if not np.isnan(d_iqr):
                feats[f"{prefix}_{order_name}_iqr"] = d_iqr
            sigma_glob = compute_global_std(z)
            if not np.isnan(sigma_glob):
                feats[f"{prefix}_{order_name}_std"] = sigma_glob

    return feats


# -----------------------------------------------------------------------------
# Region / pupil decomposition helpers
# -----------------------------------------------------------------------------
def _stack_landmarks(df: pd.DataFrame, indices: List[int]) -> Optional[np.ndarray]:
    """Return stacked landmark series with shape (T, M, 2), skipping missing points."""
    pts = []
    for i in indices:
        col_x = f"lm_{i}_x"
        col_y = f"lm_{i}_y"
        if col_x not in df.columns or col_y not in df.columns:
            continue
        x = _to_numeric(df[col_x])
        y = _to_numeric(df[col_y])
        pts.append(np.stack([x, y], axis=-1))
    if not pts:
        return None
    return np.stack(pts, axis=1)


def _point_series(df: pd.DataFrame, idx: int) -> Optional[np.ndarray]:
    pts = _stack_landmarks(df, [idx])
    if pts is None:
        return None
    return pts[:, 0, :]


def _centroid_from_landmarks(df: pd.DataFrame, indices: List[int]) -> Optional[np.ndarray]:
    pts = _stack_landmarks(df, indices)
    if pts is None:
        return None
    return np.nanmean(pts, axis=1)


def _derivative_for_modality(x: np.ndarray, fps: float, config: Dict, modality: str, order: int) -> np.ndarray:
    sg_cfg = _get_sg_modality_config(config, modality)
    return _savgol_derivative(
        x=np.asarray(x, dtype=float),
        fps=fps,
        order=order,
        window_length=int(sg_cfg["derivative_window_length"]),
        polyorder=int(sg_cfg["derivative_polyorder"]),
    )

def _compute_region_scalar_flows(
    df: pd.DataFrame,
    lmk_indices: List[int],
    fps: float,
    config: Dict,
) -> Optional[Dict[str, np.ndarray]]:
    pts = _stack_landmarks(df, lmk_indices)  # (T, M, 2)
    if pts is None:
        return None

    # Region centroid c^{(z)}(t)
    centroid = np.nanmean(pts, axis=1)  # (T, 2)
    cx = centroid[:, 0]
    cy = centroid[:, 1]

    # s_mov^{(z)}(t) = ||Δ^{(1)} c^{(z)}(t)||_2
    cx_dot = _derivative_for_modality(cx, fps, config, modality="landmark", order=1)
    cy_dot = _derivative_for_modality(cy, fps, config, modality="landmark", order=1)
    c_speed = np.sqrt(cx_dot ** 2 + cy_dot ** 2)

    # centered configuration field: p_m^{(z)} - c^{(z)}
    centered = pts - centroid[:, None, :]  # (T, M, 2)

    # s_sigma^{(z)}(t) = sqrt( (1/M) sum_m ||p_m - c||^2 )
    sigma = np.sqrt(np.nanmean(np.sum(centered ** 2, axis=2), axis=1))

    # Δ^{(1)}(p_m^{(z)} - c^{(z)})(t)
    rel_vx = np.stack([
        _derivative_for_modality(centered[:, j, 0], fps, config, modality="landmark", order=1)
        for j in range(centered.shape[1])
    ], axis=1)
    rel_vy = np.stack([
        _derivative_for_modality(centered[:, j, 1], fps, config, modality="landmark", order=1)
        for j in range(centered.shape[1])
    ], axis=1)

    # s_def^{(z)}(t) = sqrt( (1/M) sum_m ||Δ^{(1)}(p_m - c)||^2 )
    def_speed = np.sqrt(np.nanmean(rel_vx ** 2 + rel_vy ** 2, axis=1))

    return {
        "centroid_x": cx,
        "centroid_y": cy,
        "centroid_speed": c_speed,
        "spread": sigma,
        "deformation_speed": def_speed,
    }


LEFT_PUPIL_INDEX = 96
RIGHT_PUPIL_INDEX = 97


def _compute_eye_local_pupil_streams(
    df: pd.DataFrame,
    pupil_idx: int,
    fps: float,
    config: Dict,
) -> Optional[Dict[str, np.ndarray]]:
    pupil = _point_series(df, pupil_idx)
    if pupil is None:
        return None

    # Use direct pupil coordinates without eye-local normalization.
    x_local = pupil[:, 0]
    y_local = pupil[:, 1]

    dx = _derivative_for_modality(x_local, fps, config, modality="gaze", order=1)
    dy = _derivative_for_modality(y_local, fps, config, modality="gaze", order=1)

    speed = np.sqrt(dx ** 2 + dy ** 2)

    return {
        "x": x_local,
        "y": y_local,
        "speed": speed,
    }


# -----------------------------------------------------------------------------
# Feature extraction
# -----------------------------------------------------------------------------
def extract_global_features(df: pd.DataFrame, fps: float, config: Dict) -> Dict[str, float]:
    """
    Similarity normalization + modality SG smoothing + SG-derivative feature extraction.
    Extended with region scalar-flow decomposition and pupil-center oculomotor streams.
    """
    df_norm = similarity_normalize_landmarks_by_eye_corners(df, config)
    df_norm = preprocess_modality_savgol(df_norm, config)

    feat: Dict[str, float] = {}
    feature_groups = config.get("feature_groups", {})
    kin_fn = extract_kinematic_features_adaptive_savgol

    # ------------------------------------------------------------------
    # 1) Oculomotor
    # ------------------------------------------------------------------
    gaze_group = feature_groups.get("Oculomotor", {})
    if gaze_group.get("enabled", True):
        gaze_mappings = {
            "gaze_angle_x": ["gaze_angle_x", "gaze_angle_X", "gaze_yaw"],
            "gaze_angle_y": ["gaze_angle_y", "gaze_angle_Y", "gaze_pitch"],
        }

        for gaze_name, col_candidates in gaze_mappings.items():
            col = any_col(df_norm, col_candidates)
            if col:
                x = df_norm[col].astype(float).values
                prefix = f"01__{gaze_name}"
                feat.update(kin_fn(s=x, prefix=prefix, fps=fps, config=config, kappa=0, m=[1, 1, 1, 0]))

        col_x = any_col(df_norm, gaze_mappings["gaze_angle_x"])
        col_y = any_col(df_norm, gaze_mappings["gaze_angle_y"])
        if col_x and col_y:
            theta_yaw = df_norm[col_x].astype(float).values
            theta_pitch = df_norm[col_y].astype(float).values
            yaw_dot = _derivative_for_modality(theta_yaw, fps, config, modality="gaze", order=1)
            pitch_dot = _derivative_for_modality(theta_pitch, fps, config, modality="gaze", order=1)
            s_oc = np.sqrt(yaw_dot ** 2 + pitch_dot ** 2)
            prefix = "01__gaze_angular_speed"
            feat.update(kin_fn(s=s_oc, prefix=prefix, fps=fps, config=config, kappa=1, m=[0, 1, 1, 0]))

        # Pupil-center scalar proxy streams Φ(p) = {x_t, y_t, ||dp/dt||, ||d²p/dt²||}
        pupil_specs = {
            "left": {
                "pupil_idx": LEFT_PUPIL_INDEX,
            },
            "right": {
                "pupil_idx": RIGHT_PUPIL_INDEX,
            },
        }
        for side, spec in pupil_specs.items():
            streams = _compute_eye_local_pupil_streams(
                df_norm,
                pupil_idx=spec["pupil_idx"],
                fps=fps,
                config=config,
            )
            if streams is None:
                continue

            feat.update(kin_fn(streams["x"], prefix=f"01__pupil_{side}_x", fps=fps, config=config, kappa=0, m=[1, 1, 1, 0]))
            feat.update(kin_fn(streams["y"], prefix=f"01__pupil_{side}_y", fps=fps, config=config, kappa=0, m=[1, 1, 1, 0]))
            feat.update(kin_fn(streams["speed"], prefix=f"01__pupil_{side}_speed", fps=fps, config=config, kappa=1, m=[0, 1, 1, 0]))

    # ------------------------------------------------------------------
    # 2) Morphological / region-based
    # ------------------------------------------------------------------
    mouth_group = feature_groups.get("Morphological", {})
    if mouth_group.get("enabled", True):
        ear_l = compute_ear_centroid(df_norm, config, eye="left")
        feat.update(kin_fn(ear_l, prefix="02__EAR_left", fps=fps, config=config, kappa=0, m=[0, 1, 1, 0]))

        ear_r = compute_ear_centroid(df_norm, config, eye="right")
        feat.update(kin_fn(ear_r, prefix="02__EAR_right", fps=fps, config=config, kappa=0, m=[0, 1, 1, 0]))

        mar = compute_mar_centroid(df_norm, config)
        feat.update(kin_fn(mar, prefix="02__MAR", fps=fps, config=config, kappa=0, m=[0, 1, 1, 0]))

        lip_nose = compute_vertical_nose_mouth_ratio(df_norm, config)
        feat.update(kin_fn(lip_nose, prefix="02__lip_nose_ratio", fps=fps, config=config, kappa=0, m=[0, 1, 1, 0]))

        asym = compute_mouth_symmetry(df_norm, config)
        feat.update(kin_fn(asym, prefix="02__mouth_asym", fps=fps, config=config, kappa=0, m=[1, 1, 1, 0]))

        regions = {
            # "left_brow": LMK_REGION_LEFT_BROW,
            # "right_brow": LMK_REGION_RIGHT_BROW,
            "left_eye": LMK_REGION_LEFT_EYE,
            "right_eye": LMK_REGION_RIGHT_EYE,
            "nose": LMK_REGION_NOSE,
            "mouth": LMK_REGION_MOUTH,
            # "inner_face": INNER_LANDMARK_INDICES,
        }
        for region_name, lmk_indices in regions.items():
            flows = _compute_region_scalar_flows(df_norm, lmk_indices, fps=fps, config=config)
            if flows is None:
                continue

            feat.update(kin_fn(flows["centroid_x"], prefix=f"02__region_{region_name}_centroid_x", fps=fps, config=config, kappa=0, m=[1, 1, 1, 0]))
            feat.update(kin_fn(flows["centroid_y"], prefix=f"02__region_{region_name}_centroid_y", fps=fps, config=config, kappa=0, m=[1, 1, 1, 0]))
            feat.update(kin_fn(flows["centroid_speed"], prefix=f"02__region_{region_name}_centroid_speed", fps=fps, config=config, kappa=1, m=[0, 1, 1, 0]))
            feat.update(kin_fn(flows["spread"], prefix=f"02__region_{region_name}_spread", fps=fps, config=config, kappa=0, m=[1, 1, 1, 0]))
            feat.update(kin_fn(flows["deformation_speed"], prefix=f"02__region_{region_name}_deformation_speed", fps=fps, config=config, kappa=1, m=[0, 1, 1, 0]))

    # ------------------------------------------------------------------
    # 3) Affective
    # ------------------------------------------------------------------
    au_group = feature_groups.get("Affective", {})
    if au_group.get("enabled", True):
        for official_au in AU_MAPPING.values():
            au_col = get_au_column(df_norm, official_au)
            if au_col:
                x = df_norm[au_col].astype(float).values
                prefix = f"03__{official_au}"
                feat.update(kin_fn(s=x, prefix=prefix, fps=fps, config=config, kappa=0, m=[1, 1, 1, 0]))

        au6_col = get_au_column(df_norm, "AU06_r")
        au12_col = get_au_column(df_norm, "AU12_r")
        if au6_col and au12_col:
            au6 = df_norm[au6_col].astype(float).values
            au12 = df_norm[au12_col].astype(float).values
            min_len = min(len(au6), len(au12))
            au6, au12 = au6[:min_len], au12[:min_len]

            duchenne_index = np.minimum(au12, au6)
            feat.update(kin_fn(s=duchenne_index, prefix="03__duchenne_index", fps=fps, config=config, kappa=0, m=[1, 1, 1, 0]))

            duchenne_score = au12 * au6
            feat.update(kin_fn(s=duchenne_score, prefix="03__duchenne_score", fps=fps, config=config, kappa=0, m=[1, 1, 1, 0]))

    return feat


