"""Compact 1D-CNN (< 50 KB int8 TFLite Micro) for 4-channel and 2-channel 1000 Hz sEMG.

Architecture (TinyEMG-1DCNN):
  Input: (200, C) — 200 ms window at 1000 Hz (C=4 or C=2), standardized & clipped to [-5, 5]
  - Conv1D(12, k=9, s=2, same, no bias) + BN + ReLU + MaxPool1D(2)          -> (50, 12)
  - SeparableConv1D(20, k=7, s=2, same, no bias) + BN + ReLU + MaxPool1D(2) -> (12, 20)
  - SeparableConv1D(24, k=5, s=1, same, no bias) + BN + ReLU                -> (12, 24)
  - GlobalAveragePooling1D                                                   -> (24,)
  - Dropout(0.25) -> Dense(3)

Deployment artifacts produced:
  - Full-integer int8 quantized .tflite flatbuffers (< 50 KB) for 4ch and 2ch
  - TFLite Micro C array header: firmware/include/tiny_emg_1dcnn_4ch_model_data.h
  - Real int8 accuracy verified via tf.lite.Interpreter on held-out test recordings
  - Exact size (KB), MACs, estimated Tensor Arena (KB), and analytical ESP32-S3 latency estimate
    (explicitly labeled as ESTIMATED until measured on actual ESP32-S3 hardware).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold

from research.channel_ablation import (
    _bootstrap_ci,
    _compute_metrics,
    _group_recordings_by_patient,
    _mean_metrics,
)
from research.cohort import ROOT, build_cohort_table, get_cohort_subsets, load_config
from research.preprocess import preprocess_all_recordings


def build_tiny_emg_1dcnn(
    window_len: int = 200,
    n_channels: int = 4,
    n_classes: int = 3,
) -> tf.keras.Model:
    """Build an ultra-compact 1D-CNN targeting < 20 KB int8 TFLite flatbuffer."""
    inp = tf.keras.Input(shape=(window_len, n_channels), name="emg_window")
    x = tf.keras.layers.Conv1D(
        12, kernel_size=9, strides=2, padding="same", use_bias=False, name="conv1"
    )(inp)
    x = tf.keras.layers.BatchNormalization(name="bn1")(x)
    x = tf.keras.layers.ReLU(name="relu1")(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2, name="pool1")(x)

    x = tf.keras.layers.SeparableConv1D(
        20, kernel_size=7, strides=2, padding="same", use_bias=False, name="sepconv2"
    )(x)
    x = tf.keras.layers.BatchNormalization(name="bn2")(x)
    x = tf.keras.layers.ReLU(name="relu2")(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2, name="pool2")(x)

    x = tf.keras.layers.SeparableConv1D(
        24, kernel_size=5, strides=1, padding="same", use_bias=False, name="sepconv3"
    )(x)
    x = tf.keras.layers.BatchNormalization(name="bn3")(x)
    x = tf.keras.layers.ReLU(name="relu3")(x)

    x = tf.keras.layers.GlobalAveragePooling1D(name="gap")(x)
    x = tf.keras.layers.Dropout(0.25, name="drop")(x)
    out = tf.keras.layers.Dense(n_classes, name="logits")(x)
    return tf.keras.Model(inputs=inp, outputs=out, name=f"TinyEMG_1DCNN_{n_channels}ch")


def compute_exact_cnn_macs(window_len: int = 200, n_channels: int = 4, n_classes: int = 3) -> int:
    """Exact multiply-accumulate count for TinyEMG-1DCNN."""
    t1 = (window_len + 1) // 2  # stride 2 -> 100
    macs_conv1 = t1 * 9 * n_channels * 12
    t1_pool = t1 // 2  # 50
    t2 = (t1_pool + 1) // 2  # 25
    macs_sep2 = t2 * (7 * 12 + 12 * 20)
    t2_pool = t2 // 2  # 12
    macs_sep3 = t2_pool * (5 * 20 + 20 * 24)
    macs_dense = 24 * n_classes
    return int(macs_conv1 + macs_sep2 + macs_sep3 + macs_dense)


def estimate_cnn_esp32s3_latency_ms(macs: int) -> tuple[float, float]:
    """Return (optimistic_esp_nn_ms, conservative_scalar_ms) analytical estimates on ESP32-S3 @ 240 MHz.

    - With ESP-NN PIE SIMD int8 acceleration (~60-100 MMAC/s effective with TFLM overhead): macs / 60e3 ms
    - Conservative scalar/unoptimized TFLM (~15 MMAC/s effective): macs / 15e3 ms
    """
    opt_ms = macs / 60000.0 + 0.3
    cons_ms = macs / 15000.0 + 0.5
    return round(opt_ms, 2), round(cons_ms, 2)


def _extract_waveforms(rec: dict[str, Any], ch_name: str) -> np.ndarray:
    """Return (N, 200, C) float32 waveforms from cached raw_ch4."""
    raw = rec["raw_ch4"].astype(np.float32)  # (N, 4, 200) -> cols [2, 3, 15, 16]
    if ch_name == "ch2":
        # ch2 = cols [3, 15] -> exact indices [1, 2] of ch4
        raw = raw[:, [1, 2], :]
    return np.transpose(raw, (0, 2, 1))  # (N, 200, C)


def _fit_channel_scale(x: np.ndarray) -> np.ndarray:
    """Per-channel RMS scale of shape (1, 1, C) for leakage-free standardization."""
    sd = np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=(0, 1), keepdims=True))
    sd = np.where(sd < 1e-6, 1.0, sd)
    return sd.astype(np.float32)


def _apply_channel_scale(x: np.ndarray, scale: np.ndarray, clip_val: float = 5.0) -> np.ndarray:
    return np.clip(x / scale, -clip_val, clip_val).astype(np.float32)


def convert_to_int8_tflite(
    model: tf.keras.Model,
    rep_data: np.ndarray,
    max_rep_samples: int = 300,
) -> bytes:
    """Full-integer int8 PTQ conversion targeting TFLite Micro."""
    rng = np.random.default_rng(42)
    if len(rep_data) > max_rep_samples:
        idx = rng.choice(len(rep_data), size=max_rep_samples, replace=False)
        rep_sub = rep_data[idx]
    else:
        rep_sub = rep_data

    def representative_dataset():
        for i in range(len(rep_sub)):
            yield [rep_sub[i : i + 1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def predict_tflite_int8(tflite_bytes: bytes, x_fp32: np.ndarray) -> np.ndarray:
    """Run real int8 TFLite Interpreter inference over x_fp32 (N, 200, C) -> predicted class IDs."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
        in_det = interpreter.get_input_details()[0]
        in_idx = in_det["index"]
        # Resize batch dim once for vectorized C++ inference (exact same int8 ops as batch=1)
        interpreter.resize_tensor_input(in_idx, [len(x_fp32), x_fp32.shape[1], x_fp32.shape[2]])
        interpreter.allocate_tensors()
        in_det = interpreter.get_input_details()[0]
        out_det = interpreter.get_output_details()[0]
        in_scale, in_zp = in_det["quantization"]
        out_idx = out_det["index"]

        x_q = np.round(x_fp32 / in_scale + in_zp)
        x_q = np.clip(x_q, -128, 127).astype(np.int8)
        interpreter.set_tensor(in_idx, x_q)
        interpreter.invoke()
        out_q = interpreter.get_tensor(out_idx)
        return np.argmax(out_q, axis=1).astype(np.int64)


def export_tflite_c_header(
    tflite_bytes: bytes,
    var_prefix: str,
    out_path: Path,
    n_channels: int,
) -> dict[str, Any]:
    """Export .tflite flatbuffer as a TFLite Micro C array header and return quantization metadata."""
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    hex_lines = []
    for i in range(0, len(tflite_bytes), 12):
        chunk = tflite_bytes[i : i + 12]
        hex_lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk))
    body = ",\n".join(hex_lines)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = f"""#pragma once
// Auto-generated TFLite Micro int8 model from PhysioMio (1000 Hz, 20-450 Hz + 50 Hz notch).
// Input shape: [1, 200, {n_channels}] int8: divide each channel by its RMS over the patient's calibration, clip to [-5, 5].
// Output shape: [1, 3] int8 logits -> classes: 0=Rest, 1=Grasp, 2=Extension.
// Flatbuffer size: {len(tflite_bytes)} bytes ({len(tflite_bytes)/1024.0:.2f} KB).

#include <cstddef>
#include <cstdint>

namespace rehab_glove {{

constexpr int kCnnInputLen = 200;
constexpr int kCnnInputChannels = {n_channels};
constexpr float kCnnInputScale = {float(in_scale):.8f}f;
constexpr int kCnnInputZeroPoint = {int(in_zp)};
constexpr float kCnnOutputScale = {float(out_scale):.8f}f;
constexpr int kCnnOutputZeroPoint = {int(out_zp)};
constexpr size_t {var_prefix}_len = {len(tflite_bytes)};

alignas(8) constexpr uint8_t {var_prefix}[] = {{
{body}
}};

}}  // namespace rehab_glove
"""
    out_path.write_text(header, encoding="utf-8")
    return {
        "size_bytes": len(tflite_bytes),
        "size_kb": round(len(tflite_bytes) / 1024.0, 2),
        "input_scale": float(in_scale),
        "input_zero_point": int(in_zp),
        "output_scale": float(out_scale),
        "output_zero_point": int(out_zp),
    }


def _patient_val_mask(patient_ids: np.ndarray, seed: int) -> np.ndarray:
    """Hold out ~10% of PATIENTS: windows overlap by 75%, so a window-level split would leak."""
    pids = np.unique(patient_ids)
    val = np.random.default_rng(seed).choice(pids, size=max(1, len(pids) // 10), replace=False)
    return np.isin(patient_ids, val)


def _train_base_cnn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    patient_ids: np.ndarray,
    n_channels: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tf.keras.Model:
    tf.keras.utils.set_random_seed(seed)
    model = build_tiny_emg_1dcnn(window_len=x_train.shape[1], n_channels=n_channels)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    val = _patient_val_mask(patient_ids, seed)

    cb = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    )
    model.fit(
        x_train[~val],
        y_train[~val],
        validation_data=(x_train[val], y_train[val]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[cb],
        verbose=0,
    )
    return model


def _finetune_cnn_cal1(
    base_model: tf.keras.Model,
    x_cal: np.ndarray,
    y_cal: np.ndarray,
    epochs: int = 10,
    lr: float = 0.001,
) -> tf.keras.Model:
    """Fine-tune a copy of the base CNN on patient's earliest recording (01.parquet)."""
    ft_model = tf.keras.models.clone_model(base_model)
    ft_model.set_weights(base_model.get_weights())
    # Freeze early conv1 to prevent overfitting on a single short recording
    ft_model.get_layer("conv1").trainable = False
    ft_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    ft_model.fit(x_cal, y_cal, epochs=epochs, batch_size=32, shuffle=True, verbose=0)
    return ft_model


def run_cnn_tflite_benchmark(
    config: dict[str, Any],
    records: list[dict[str, Any]] | None = None,
    cohort_df: pd.DataFrame | None = None,
    channel_configs: tuple[str, ...] = ("ch4", "ch2"),
    n_folds: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Evaluate TinyEMG-1DCNN (fp32 + real TFLite int8) via subject-grouped CV (0 overlap)."""
    if cohort_df is None:
        cohort_df = build_cohort_table(config)
    if records is None:
        records = preprocess_all_recordings(config)

    cohort_subsets = get_cohort_subsets(cohort_df)
    fma_ext_map = dict(
        zip(cohort_df["patient_id"].astype(int), cohort_df["fma_mass_extension"].astype(int))
    )
    by_p = _group_recordings_by_patient(records, "impaired_arm")
    all_pids = sorted(by_p.keys())
    seed = int(config["evaluation"]["random_seed"])
    cnn_cfg = config["cnn_tflite"]
    epochs = int(cnn_cfg.get("epochs", 18))
    batch_size = int(cnn_cfg.get("batch_size", 128))
    lr = float(cnn_cfg.get("learning_rate", 0.002))
    ft_epochs = int(cnn_cfg.get("finetune_epochs", 10))
    ft_lr = float(cnn_cfg.get("finetune_lr", 0.001))

    # Stratified subject-grouped K-fold (0 subject overlap between train & test)
    strat_labels = np.array([fma_ext_map.get(p, 1) for p in all_pids])
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = list(skf.split(all_pids, strat_labels))

    results_dir = Path(config["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    per_patient_rows: list[dict[str, Any]] = []
    export_metadata: dict[str, Any] = {}

    for ch_name in channel_configs:
        n_ch = 4 if ch_name == "ch4" else 2
        macs = compute_exact_cnn_macs(window_len=200, n_channels=n_ch)
        lat_opt, lat_cons = estimate_cnn_esp32s3_latency_ms(macs)
        print(
            f"Training & evaluating TinyEMG-1DCNN ({ch_name}, {n_ch} ch, {macs:,} MACs) "
            f"across {n_folds} subject-grouped folds...",
            flush=True,
        )

        # Pre-extract waveforms per patient
        wf_raw_by_p: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        wf_norm_by_p: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        for pid in all_pids:
            r_list = []
            n_list = []
            for rec in by_p[pid]:
                w = _extract_waveforms(rec, ch_name)
                y = rec["y"]
                sc = _fit_channel_scale(w)
                r_list.append((w, y))
                n_list.append((_apply_channel_scale(w, sc), y))
            wf_raw_by_p[pid] = r_list
            wf_norm_by_p[pid] = n_list

        fold_sizes_kb: list[float] = []

        for fold_idx, (tr_pos, te_pos) in enumerate(folds):
            tr_pids = [all_pids[i] for i in tr_pos]
            te_pids = [all_pids[i] for i in te_pos]

            # Train two base CNNs cleanly:
            # 1) pop_raw_model for true causal Zero-shot (normalized by training-set RMS)
            # 2) pop_norm_model for Cal-1 (trained on per-recording normalized waveforms)
            x_tr_raw = np.concatenate(
                [w for p in tr_pids for w, _ in wf_raw_by_p[p]], axis=0
            )
            y_tr = np.concatenate(
                [y for p in tr_pids for _, y in wf_raw_by_p[p]], axis=0
            )
            pid_tr = np.concatenate(
                [np.full(len(y), p) for p in tr_pids for _, y in wf_raw_by_p[p]]
            )
            scale_pop = _fit_channel_scale(x_tr_raw)
            x_tr_zs = _apply_channel_scale(x_tr_raw, scale_pop)
            x_tr_calbase = np.concatenate(
                [w for p in tr_pids for w, _ in wf_norm_by_p[p]], axis=0
            )

            model_zs = _train_base_cnn(
                x_tr_zs, y_tr, pid_tr, n_ch, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed + fold_idx
            )
            model_calbase = _train_base_cnn(
                x_tr_calbase, y_tr, pid_tr, n_ch, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed + 100 + fold_idx
            )
            tflite_zs = convert_to_int8_tflite(model_zs, x_tr_zs)
            fold_sizes_kb.append(len(tflite_zs) / 1024.0)

            for pid in te_pids:
                recs = wf_raw_by_p[pid]
                if len(recs) < 2:
                    continue
                test_recs = recs[1:]

                # ---- Zero-shot (FP32 & real TFLite int8) ----
                zs_fp32_m = []
                zs_int8_m = []
                for w_te, y_te in test_recs:
                    w_te_zs = _apply_channel_scale(w_te, scale_pop)
                    p_fp32 = np.argmax(model_zs.predict(w_te_zs, batch_size=128, verbose=0), axis=1)
                    p_int8 = predict_tflite_int8(tflite_zs, w_te_zs)
                    zs_fp32_m.append(_compute_metrics(y_te, p_fp32))
                    zs_int8_m.append(_compute_metrics(y_te, p_int8))

                for m_tag, m_list in (
                    ("TinyCNN_fp32", zs_fp32_m),
                    ("TinyCNN_int8_TFLM", zs_int8_m),
                ):
                    per_patient_rows.append(
                        {
                            "channel_config": ch_name,
                            "model": m_tag,
                            "protocol": "zero_shot_eval_rec2plus",
                            "patient_id": pid,
                            **_mean_metrics(m_list),
                        }
                    )

                # ---- Cal-1: fine-tune on rec 1 (01.parquet), test strictly on rec >= 2 ----
                w_cal1, y_cal1 = recs[0]
                scale_c1 = _fit_channel_scale(w_cal1)
                w_cal1_n = _apply_channel_scale(w_cal1, scale_c1)

                ft_model = _finetune_cnn_cal1(
                    model_calbase, w_cal1_n, y_cal1, epochs=ft_epochs, lr=ft_lr
                )
                # Quantize fine-tuned model using training + patient calibration representative data
                rep_mix = np.concatenate([x_tr_calbase[:200], w_cal1_n], axis=0)
                tflite_cal1 = convert_to_int8_tflite(ft_model, rep_mix)

                c1_fp32_m = []
                c1_int8_m = []
                for w_te, y_te in test_recs:
                    w_te_n = _apply_channel_scale(w_te, scale_c1)
                    p_fp32 = np.argmax(ft_model.predict(w_te_n, batch_size=128, verbose=0), axis=1)
                    p_int8 = predict_tflite_int8(tflite_cal1, w_te_n)
                    c1_fp32_m.append(_compute_metrics(y_te, p_fp32))
                    c1_int8_m.append(_compute_metrics(y_te, p_int8))

                for m_tag, m_list in (
                    ("TinyCNN_fp32", c1_fp32_m),
                    ("TinyCNN_int8_TFLM", c1_int8_m),
                ):
                    per_patient_rows.append(
                        {
                            "channel_config": ch_name,
                            "model": m_tag,
                            "protocol": "cal1_eval_rec2plus",
                            "patient_id": pid,
                            **_mean_metrics(m_list),
                        }
                    )

            print(
                f"  [{ch_name}] Fold {fold_idx + 1}/{n_folds} done "
                f"(int8 flatbuffer: {fold_sizes_kb[-1]:.2f} KB)",
                flush=True,
            )

        # Train final exportable population artifact on all impaired recordings for firmware packaging
        x_all_norm = np.concatenate(
            [w for p in all_pids for w, _ in wf_norm_by_p[p]], axis=0
        )
        y_all = np.concatenate(
            [y for p in all_pids for _, y in wf_norm_by_p[p]], axis=0
        )
        pid_all = np.concatenate(
            [np.full(len(y), p) for p in all_pids for _, y in wf_norm_by_p[p]]
        )
        final_model = _train_base_cnn(
            x_all_norm, y_all, pid_all, n_ch, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed
        )
        final_tflite = convert_to_int8_tflite(final_model, x_all_norm)
        tflite_path = results_dir / f"tiny_emg_1dcnn_{ch_name}_int8.tflite"
        tflite_path.write_bytes(final_tflite)

        # Peak activation tensor: Conv1 output (100 * 12 = 1200 int8 bytes) + input (200 * C) + overhead
        est_arena_kb = round((200 * n_ch + 2 * 1200 + 8192) / 1024.0, 1)
        meta = {
            "n_channels": n_ch,
            "total_params": int(final_model.count_params()),
            "macs": macs,
            "tflite_path": f"results/{tflite_path.name}",
            "size_bytes": len(final_tflite),
            "size_kb": round(len(final_tflite) / 1024.0, 2),
            "fp32_params_kb": round(final_model.count_params() * 4 / 1024.0, 2),
            "est_tensor_arena_kb": est_arena_kb,
            "est_esp32s3_latency_esp_nn_ms": lat_opt,
            "est_esp32s3_latency_scalar_ms": lat_cons,
            "cv_protocol": f"{n_folds}-fold Stratified Subject-Grouped CV (0 subject overlap)",
        }
        if ch_name == "ch4":
            hdr_meta = export_tflite_c_header(
                final_tflite,
                var_prefix="g_tiny_emg_4ch_model_data",
                out_path=ROOT / "firmware/include/tiny_emg_1dcnn_4ch_model_data.h",
                n_channels=4,
            )
            meta["c_header"] = "firmware/include/tiny_emg_1dcnn_4ch_model_data.h"
            meta.update({f"quant_{k}": v for k, v in hdr_meta.items()})

        export_metadata[ch_name] = meta
        assert meta["size_kb"] < float(cnn_cfg["max_model_size_kb"]), (
            f"Int8 model {meta['size_kb']} KB exceeds target {cnn_cfg['max_model_size_kb']} KB"
        )

    per_patient_df = pd.DataFrame(per_patient_rows)
    summary_rows = []
    for cohort_name, pids in cohort_subsets.items():
        sub_c = per_patient_df[per_patient_df["patient_id"].isin(pids)]
        for ch_name in channel_configs:
            meta = export_metadata[ch_name]
            for proto in ("zero_shot_eval_rec2plus", "cal1_eval_rec2plus"):
                for m_tag in ("TinyCNN_fp32", "TinyCNN_int8_TFLM"):
                    grp = sub_c[
                        (sub_c["channel_config"] == ch_name)
                        & (sub_c["protocol"] == proto)
                        & (sub_c["model"] == m_tag)
                    ]
                    if grp.empty:
                        continue
                    ba = grp["balanced_accuracy"].to_numpy()
                    f1 = grp["macro_f1"].to_numpy()
                    er = grp["extension_recall"].to_numpy()
                    lo, hi = _bootstrap_ci(ba, seed=seed)
                    is_int8 = m_tag == "TinyCNN_int8_TFLM"
                    summary_rows.append(
                        {
                            "cohort": cohort_name,
                            "channel_config": ch_name,
                            "model": m_tag,
                            "protocol": proto,
                            "n_patients": int(len(grp)),
                            "bal_acc_mean": round(float(np.mean(ba)) * 100.0, 2),
                            "bal_acc_ci95_lo": round(lo * 100.0, 2),
                            "bal_acc_ci95_hi": round(hi * 100.0, 2),
                            "macro_f1_mean": round(float(np.mean(f1)) * 100.0, 2),
                            "ext_recall_mean": round(float(np.nanmean(er)) * 100.0, 2),
                            "model_size_kb": meta["size_kb"] if is_int8 else meta["fp32_params_kb"],
                            "macs_or_ops": meta["macs"],
                            "est_esp32s3_latency_ms": meta["est_esp32s3_latency_esp_nn_ms"]
                            if is_int8
                            else meta["est_esp32s3_latency_scalar_ms"],
                            "footprint_note": (
                                f"Actual int8 .tflite={meta['size_kb']} KB, "
                                f"Arena~{meta['est_tensor_arena_kb']} KB, "
                                f"ESP32-S3 latency EST {meta['est_esp32s3_latency_esp_nn_ms']}-{meta['est_esp32s3_latency_scalar_ms']} ms (analytical)"
                                if is_int8
                                else f"FP32 weights only ({meta['total_params']} params); {meta['cv_protocol']}"
                            ),
                        }
                    )

    summary_df = pd.DataFrame(summary_rows)
    per_patient_df.to_csv(results_dir / "cnn_tflite_per_patient.csv", index=False)
    summary_df.to_csv(results_dir / "cnn_tflite_summary.csv", index=False)
    return per_patient_df, summary_df, export_metadata


if __name__ == "__main__":
    cfg = load_config()
    _, summary, meta = run_cnn_tflite_benchmark(cfg)
    print("\n=== TINY 1D-CNN TFLITE INT8 SUMMARY ===")
    print(summary.to_string(index=False))
    print("\n=== EXPORT METADATA ===")
    import json
    print(json.dumps(meta, indent=2))
