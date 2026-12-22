"""PhysioMio preprocessing aligned 1:1 with ESP32-S3 hardware constraints.

Steps per recording:
1. Load 64-channel HD-sEMG (4 rows x 16 cols, 2048 Hz) from read-only PhysioMio parquet.
2. Mirror right-arm recordings along the 16-column circumference axis so column 15 (1-indexed)
   always aligns with the ulna across left and right forearms.
3. Keep the 3 target classes: Rest (0), MassFlexion/Grasp (1), MassExtension/Extension (2).
4. Form:
   - 64-channel monopolar Common Average Reference (CAR) view
   - 16-channel longitudinal bipolar view (row 1 - row 3, 0-indexed row 0 - row 2)
     from which 8ch, 4ch (flexor cols 2,3 + extensor cols 15,16), and 2ch (col 3 + col 15)
     are exact subsets simulating analog bipolar EMG modules.
5. Downsample strictly from 2048 Hz -> 1000 Hz using rational polyphase resampling (up=125, down=256).
6. Apply causal Butterworth bandpass (20-450 Hz, butter(4) = 4 biquads, 8th order overall) + causal 50 Hz notch (Q=30) in SOS form
   (identical biquad coefficients exported to ESP32-S3 firmware).
7. Discard initial 0.25 s startup transient, then slice 200 ms sliding windows with 50 ms step.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, iirnotch, resample_poly, sosfilt, tf2sos

from research.features import (
    compute_recording_coactivation,
    extract_td_features,
)


def design_emg_sos_filters(
    fs_hz: float = 1000.0,
    bp_low_hz: float = 20.0,
    bp_high_hz: float = 450.0,
    bp_order: int = 4,
    notch_hz: float = 50.0,
    notch_q: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (sos_bandpass, sos_notch, sos_combined) at target sampling rate."""
    sos_bp = butter(
        bp_order,
        [bp_low_hz, bp_high_hz],
        btype="bandpass",
        fs=fs_hz,
        output="sos",
    )
    b_n, a_n = iirnotch(notch_hz, notch_q, fs=fs_hz)
    sos_notch = tf2sos(b_n, a_n)
    sos_combined = np.vstack([sos_notch, sos_bp])
    return sos_bp, sos_notch, sos_combined


def resample_2048_to_1000(signal: np.ndarray) -> np.ndarray:
    """Exact rational resampling from 2048 Hz to 1000 Hz: 2048 * 125 / 256 = 1000 Hz."""
    return resample_poly(signal, up=125, down=256, axis=-1)


def filter_emg_causal(signal: np.ndarray, sos_combined: np.ndarray) -> np.ndarray:
    """Causal SOS filtering matching real-time embedded biquad cascade."""
    return sosfilt(sos_combined, signal, axis=-1)


def segment_windows(
    signal: np.ndarray,
    window_samples: int = 200,
    step_samples: int = 50,
    skip_samples: int = 250,
) -> np.ndarray:
    """Slice (n_channels, n_samples) into (n_windows, n_channels, window_samples)."""
    trimmed = signal[:, skip_samples:]
    if trimmed.shape[-1] < window_samples:
        return np.empty((0, signal.shape[0], window_samples), dtype=np.float32)
    # sliding_window_view on axis=-1 -> (n_channels, n_possible, window_samples)
    views = sliding_window_view(trimmed, window_samples, axis=-1)
    stepped = views[:, ::step_samples, :]
    # transpose to (n_windows, n_channels, window_samples)
    return np.ascontiguousarray(stepped.transpose(1, 0, 2), dtype=np.float32)


def get_channel_subset_indices(config: dict[str, Any]) -> dict[str, list[int]]:
    """Return 0-indexed column indices within the 16-column bipolar array."""
    cfgs = config["channels"]["configs"]
    return {
        "ch16": [c - 1 for c in cfgs["ch16"]["cols_1idx"]],
        "ch8": [c - 1 for c in cfgs["ch8"]["cols_1idx"]],
        "ch4": [c - 1 for c in cfgs["ch4"]["cols_1idx"]],
        "ch2": [c - 1 for c in cfgs["ch2"]["cols_1idx"]],
    }


def _process_single_recording(args: tuple[dict[str, str], dict[str, Any]]) -> dict[str, Any]:
    row, config = args
    data_root = Path(config["dataset"]["physiomio_root"])
    pq_path = data_root / row["file_path"]

    sp = config["signal_processing"]
    fs_target = int(config["dataset"]["target_fs_hz"])
    win_samples = int(round(sp["window_ms"] * fs_target / 1000.0))
    step_samples = int(round(sp["step_ms"] * fs_target / 1000.0))
    skip_samples = int(round(sp["skip_transient_sec"] * fs_target))
    zc_thr = float(sp["zc_ssc_threshold"])

    _, _, sos_combined = design_emg_sos_filters(
        fs_hz=float(fs_target),
        bp_low_hz=float(sp["bandpass_low_hz"]),
        bp_high_hz=float(sp["bandpass_high_hz"]),
        bp_order=int(sp["bandpass_order"]),
        notch_hz=float(sp["notch_freq_hz"]),
        notch_q=float(sp["notch_q"]),
    )

    row_pos = int(config["channels"]["bipolar_row_pos_0idx"])
    row_neg = int(config["channels"]["bipolar_row_neg_0idx"])
    ch4_cols_0idx = [c - 1 for c in config["channels"]["configs"]["ch4"]["cols_1idx"]]
    flex_cols_0idx = [
        c - 1 for c in config["channels"]["configs"]["ch4"]["flexor_cols_1idx"]
    ]
    ext_cols_0idx = [
        c - 1 for c in config["channels"]["configs"]["ch4"]["extensor_cols_1idx"]
    ]
    target_movements: dict[str, int] = config["classes"]["target_movements"]

    table = pq.read_table(pq_path)
    mv = np.asarray(table["movement_type"].to_pylist())
    fma_col = table["fma"].to_pylist()
    raw_64 = np.stack(
        [table[f"channel_{i:02d}"].to_numpy(zero_copy_only=False) for i in range(1, 65)],
        axis=0,
    ).astype(np.float64)
    raw_64 = np.nan_to_num(raw_64, nan=0.0, posinf=0.0, neginf=0.0)
    grid = raw_64.reshape(4, 16, -1)

    # Mirror right arm so column 15 (1-indexed) is always on the ulna
    side = (
        row["impaired_arm"]
        if row["arm_type"] == "impaired_arm"
        else ("l" if row["impaired_arm"] == "r" else "r")
    )
    if config["dataset"].get("mirror_right_arm", True) and side == "r":
        grid = grid[:, ::-1, :]

    feats_64_list: list[np.ndarray] = []
    feats_16_list: list[np.ndarray] = []
    raw_ch4_wins_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    rms_16_by_class = np.full((3, 16), np.nan, dtype=np.float32)
    fma_by_class: dict[int, int | None] = {}

    for move_name, cls_id in target_movements.items():
        ix = np.where(mv == move_name)[0]
        if len(ix) < 1024:
            continue
        fma_val = fma_col[int(ix[0])]
        fma_by_class[cls_id] = None if fma_val is None else int(fma_val)

        seg_grid = grid[:, :, ix]  # (4, 16, T_orig)

        # 64-ch monopolar CAR
        seg_car = (seg_grid - seg_grid.mean(axis=(0, 1), keepdims=True)).reshape(64, -1)
        seg_car_1k = resample_2048_to_1000(seg_car)
        seg_car_filt = filter_emg_causal(seg_car_1k, sos_combined)
        win_64 = segment_windows(seg_car_filt, win_samples, step_samples, skip_samples)

        # 16-ch longitudinal bipolar (row 1 - row 3)
        seg_bip = seg_grid[row_pos] - seg_grid[row_neg]  # (16, T_orig)
        seg_bip_1k = resample_2048_to_1000(seg_bip)
        seg_bip_filt = filter_emg_causal(seg_bip_1k, sos_combined)
        win_16 = segment_windows(seg_bip_filt, win_samples, step_samples, skip_samples)

        n_win = min(len(win_64), len(win_16))
        if n_win == 0:
            continue
        win_64 = win_64[:n_win]
        win_16 = win_16[:n_win]

        # Store median RMS per bipolar column (in uV; raw PhysioMio units are mV)
        rms_16_by_class[cls_id] = (
            np.sqrt(np.mean(seg_bip_filt[:, skip_samples:] ** 2, axis=-1)) * 1000.0
        ).astype(np.float32)

        feats_64_list.append(extract_td_features(win_64, zc_ssc_threshold=zc_thr))
        feats_16_list.append(extract_td_features(win_16, zc_ssc_threshold=zc_thr))
        raw_ch4_wins_list.append(win_16[:, ch4_cols_0idx, :].astype(np.float16))
        labels_list.append(np.full(n_win, cls_id, dtype=np.int8))

    if not labels_list:
        return {}

    feats_64 = np.concatenate(feats_64_list, axis=0)  # (N, 64, 5)
    feats_16 = np.concatenate(feats_16_list, axis=0)  # (N, 16, 5)
    raw_ch4 = np.concatenate(raw_ch4_wins_list, axis=0)  # (N, 4, 200) float16
    y = np.concatenate(labels_list, axis=0)  # (N,)

    # Compute Co-activation Index (CI) from 16-ch RMS feature (feature index 1 = RMS)
    # Using both 4-channel anatomical flexor/extensor pairs (cols 2,3 vs 15,16)
    # and 2-channel minimal pair (col 3 vs col 15)
    ci_4ch = compute_recording_coactivation(
        rms_per_win=feats_16[:, :, 1],
        labels=y,
        flexor_idx=flex_cols_0idx,
        extensor_idx=ext_cols_0idx,
    )
    ch2_flex = [c - 1 for c in config["channels"]["configs"]["ch2"]["flexor_cols_1idx"]]
    ch2_ext = [c - 1 for c in config["channels"]["configs"]["ch2"]["extensor_cols_1idx"]]
    ci_2ch = compute_recording_coactivation(
        rms_per_win=feats_16[:, :, 1],
        labels=y,
        flexor_idx=ch2_flex,
        extensor_idx=ch2_ext,
    )

    return {
        "patient_id": int(row["patient"].replace("patient", "")),
        "arm_type": row["arm_type"],
        "recording_index": int(row["recording_index"]),
        "days_after_stroke": float(row["days_after_stroke"]),
        "y": y,
        "feats_64": feats_64.astype(np.float32),
        "feats_16": feats_16.astype(np.float32),
        "raw_ch4": raw_ch4,
        "rms_16_uv": rms_16_by_class,
        "fma_ext": fma_by_class.get(2),
        "fma_flex": fma_by_class.get(1),
        "ci_4ch": ci_4ch,
        "ci_2ch": ci_2ch,
    }


def _cache_fingerprint(config: dict[str, Any]) -> dict[str, Any]:
    """Everything that changes the cached features: config sections plus the code that computes them."""
    here = Path(__file__).resolve().parent
    code = b"".join((here / f).read_bytes() for f in ("preprocess.py", "features.py"))
    return {
        **{k: config[k] for k in ("dataset", "classes", "signal_processing", "channels")},
        "code_sha256": hashlib.sha256(code).hexdigest(),
    }


def preprocess_all_recordings(
    config: dict[str, Any],
    max_workers: int | None = None,
) -> list[dict[str, Any]]:
    """Preprocess all 329 PhysioMio recordings at 1000 Hz; the cache is reused only if nothing changed."""
    cache_dir = Path(config["output"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "physiomio_1000hz_cache.npy"
    key_path = cache_path.with_suffix(".json")
    fingerprint = _cache_fingerprint(config)

    if (
        cache_path.exists()
        and key_path.exists()
        and json.loads(key_path.read_text(encoding="utf-8")) == fingerprint
    ):
        data = np.load(cache_path, allow_pickle=True)
        return list(data)

    meta_csv = Path(config["dataset"]["metadata_csv"])
    with open(meta_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    n_workers = max_workers or max(1, min(6, (os.cpu_count() or 2) - 1))
    records: list[dict[str, Any]] = []
    tasks = [(r, config) for r in rows]

    print(
        f"Preprocessing {len(rows)} PhysioMio recordings (2048 -> 1000 Hz, 20-450 Hz + 50 Hz notch) "
        f"using {n_workers} workers...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for idx, rec in enumerate(executor.map(_process_single_recording, tasks), 1):
            if rec:
                records.append(rec)
            if idx % 50 == 0 or idx == len(rows):
                print(f"  Processed {idx}/{len(rows)} recordings", flush=True)

    # Sort deterministically by (patient_id, arm_type, days_after_stroke, recording_index)
    records.sort(
        key=lambda d: (
            d["patient_id"],
            d["arm_type"],
            d["days_after_stroke"],
            d["recording_index"],
        )
    )
    key_path.unlink(missing_ok=True)  # an interrupted save must not look valid
    np.save(cache_path, np.array(records, dtype=object), allow_pickle=True)
    key_path.write_text(json.dumps(fingerprint, ensure_ascii=False), encoding="utf-8")
    print(f"Cached {len(records)} recordings to {cache_path}", flush=True)
    return records


if __name__ == "__main__":
    from research.cohort import load_config

    cfg = load_config()
    recs = preprocess_all_recordings(cfg)
    print(f"Done. Total valid recordings: {len(recs)}")
