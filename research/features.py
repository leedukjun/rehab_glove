"""Lightweight time-domain sEMG features (MAV, RMS, WL, ZC, SSC) and Co-activation Index (CI).

Feature order (last axis = 5):
  0: MAV (Mean Absolute Value)
  1: RMS (Root Mean Square)
  2: WL  (Waveform Length)
  3: ZC  (Zero Crossings)
  4: SSC (Slope Sign Changes)

Designed for exact numerical parity with the ESP32-S3 C++ implementation (firmware/src/emg_features.cpp).
"""

from __future__ import annotations

import numpy as np


FEATURE_NAMES = ("MAV", "RMS", "WL", "ZC", "SSC")


def extract_td_features(
    windows: np.ndarray,
    zc_ssc_threshold: float = 0.0,
) -> np.ndarray:
    """Extract 5 time-domain features from EMG windows.

    Args:
        windows: Array of shape (n_windows, n_channels, window_len).
        zc_ssc_threshold: Fixed amplitude deadband for ZC and SSC, in the unit of `windows`.
            Exported to the firmware with the LDA weights so both sides use the same value.

    Returns:
        Array of shape (n_windows, n_channels, 5) in float32: [MAV, RMS, WL, ZC, SSC].
    """
    w = np.asarray(windows, dtype=np.float64)
    if w.ndim != 3:
        raise ValueError(f"Expected 3D array (N, C, L), got shape {w.shape}")

    mav = np.mean(np.abs(w), axis=-1)
    rms = np.sqrt(np.mean(w * w, axis=-1))

    diff = np.diff(w, axis=-1)
    wl = np.sum(np.abs(diff), axis=-1)

    # Zero Crossings: sign change between consecutive samples and |x[i+1] - x[i]| > thr
    prod_zc = w[..., :-1] * w[..., 1:]
    zc = np.sum((prod_zc < 0.0) & (np.abs(diff) > zc_ssc_threshold), axis=-1)

    # Slope Sign Changes: (x[i] - x[i-1]) * (x[i] - x[i+1]) > 0
    # Equivalently, diff[..., :-1] * diff[..., 1:] < 0
    d_prev = diff[..., :-1]
    d_next = diff[..., 1:]
    ssc_cond = (d_prev * d_next < 0.0) & (
        (np.abs(d_prev) > zc_ssc_threshold) | (np.abs(d_next) > zc_ssc_threshold)
    )
    ssc = np.sum(ssc_cond, axis=-1)

    feats = np.stack([mav, rms, wl, zc, ssc], axis=-1)
    return feats.astype(np.float32)


def transform_features_for_ml(
    feats: np.ndarray,
    log_amplitude: bool = True,
    eps: float = 1e-6,
) -> np.ndarray:
    """Flatten (N, C, 5) -> (N, C*5) with optional log-compression on MAV, RMS, WL."""
    arr = np.asarray(feats, dtype=np.float64).copy()
    if log_amplitude:
        arr[..., 0] = np.log(np.maximum(arr[..., 0], 0.0) + eps)
        arr[..., 1] = np.log(np.maximum(arr[..., 1], 0.0) + eps)
        arr[..., 2] = np.log(np.maximum(arr[..., 2], 0.0) + eps)
    return arr.reshape(arr.shape[0], -1)


def compute_recording_coactivation(
    rms_per_win: np.ndarray,
    labels: np.ndarray,
    flexor_idx: list[int],
    extensor_idx: list[int],
    eps: float = 1e-9,
) -> dict[str, float]:
    """Compute flexor-extensor Co-activation Index (CI) metrics for one recording.

    Uses baseline-subtracted normalized envelopes (0 = Rest median, 1 = 95th percentile active):
      - ci_fw_extension: Falconer-Winter symmetric CI = 2*min(a_flex, a_ext) / (a_flex + a_ext)
        during attempted Extension (class 2). Higher = stronger abnormal co-contraction.
      - ci_fw_grasp: Falconer-Winter symmetric CI during Grasp (class 1).
      - antagonist_ratio_extension: a_flex / (a_flex + a_ext) during Extension (class 2).
        Directly quantifies unwanted flexor spasticity/intrusion opposing finger opening.
      - raw_flex_ratio_extension: raw RMS_flex / (RMS_flex + RMS_ext) during Extension (class 2)
        for direct real-time firmware comparison.
    """
    rms_flex = np.mean(rms_per_win[:, flexor_idx], axis=1)
    rms_ext = np.mean(rms_per_win[:, extensor_idx], axis=1)

    rest_mask = labels == 0
    grasp_mask = labels == 1
    ext_mask = labels == 2
    active_mask = grasp_mask | ext_mask

    if not (np.any(rest_mask) and np.any(grasp_mask) and np.any(ext_mask)):
        return {
            "ci_fw_extension": float("nan"),
            "ci_fw_grasp": float("nan"),
            "antagonist_ratio_extension": float("nan"),
            "raw_flex_ratio_extension": float("nan"),
            "flex_rms_ext_uv": float("nan"),
            "ext_rms_ext_uv": float("nan"),
        }

    base_flex = float(np.median(rms_flex[rest_mask]))
    base_ext = float(np.median(rms_ext[rest_mask]))
    peak_flex = float(np.percentile(rms_flex[active_mask], 95))
    peak_ext = float(np.percentile(rms_ext[active_mask], 95))

    a_flex = np.clip((rms_flex - base_flex) / max(peak_flex - base_flex, eps), 0.0, 1.5)
    a_ext = np.clip((rms_ext - base_ext) / max(peak_ext - base_ext, eps), 0.0, 1.5)

    ci_fw = (2.0 * np.minimum(a_flex, a_ext)) / (a_flex + a_ext + eps)
    antag_ext = a_flex / (a_flex + a_ext + eps)
    raw_flex_ratio = rms_flex / (rms_flex + rms_ext + eps)

    return {
        "ci_fw_extension": float(np.mean(ci_fw[ext_mask])),
        "ci_fw_grasp": float(np.mean(ci_fw[grasp_mask])),
        "antagonist_ratio_extension": float(np.mean(antag_ext[ext_mask])),
        "raw_flex_ratio_extension": float(np.mean(raw_flex_ratio[ext_mask])),
        "flex_rms_ext_uv": float(np.mean(rms_flex[ext_mask]) * 1000.0),
        "ext_rms_ext_uv": float(np.mean(rms_ext[ext_mask]) * 1000.0),
    }
