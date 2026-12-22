"""Classical lightweight ML benchmark (LDA, Linear SVM, RBF SVM, Random Forest)
on 5 time-domain features (MAV, RMS, WL, ZC, SSC) for low-channel configs (4ch and 2ch),
plus export of compact PhysioMio-trained LDA weights to C++ headers for ESP32-S3.

Protocols on the impaired arm (always tested on recordings >= 2 of a held-out patient):
  - zero_shot: population model, population normalization
  - patient_norm: population model, normalization from the patient's recording 1.
    THIS IS WHAT THE FIRMWARE RUNS after its on-glove calibration.
  - cal1: patient_norm fused 50/50 with a model trained on the patient's recording 1

NOTE ON LATENCY ESTIMATES:
Inference latency on ESP32-S3 (Xtensa LX7 @ 240 MHz with single-precision FPU) is
explicitly labeled as ESTIMATED from exact MAC/branch counts and memory footprint;
actual on-board hardware timing must be measured once hardware is assembled.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC, SVC

from research.channel_ablation import (
    _bootstrap_ci,
    _compute_metrics,
    _group_recordings_by_patient,
    _mean_metrics,
    _zscore_fit,
    extract_channel_matrix,
)
from research.cohort import ROOT, build_cohort_table, get_cohort_subsets, load_config
from research.preprocess import get_channel_subset_indices, preprocess_all_recordings


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def _predict_score_matrix(model: Any, x: np.ndarray, model_name: str) -> np.ndarray:
    """Return log-probability-like class scores of shape (N, 3) for clean pop+cal fusion."""
    if model_name in ("LDA", "RF"):
        probs = model.predict_proba(x)
        full = np.full((len(x), 3), 1e-9, dtype=np.float64)
        for idx, c in enumerate(model.classes_):
            full[:, int(c)] = np.maximum(probs[:, idx], 1e-9)
        return np.log(full)
    # LinearSVC / RBF SVC: use softmax of decision_function margins
    dec = model.decision_function(x)
    probs = _softmax(dec)
    return np.log(np.maximum(probs, 1e-9))


def _make_model(model_name: str, seed: int = 42) -> Any:
    if model_name == "LDA":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if model_name == "LinearSVM":
        return LinearSVC(
            C=0.5, class_weight="balanced", dual="auto", max_iter=5000, random_state=seed
        )
    if model_name == "RBF_SVM":
        return SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            decision_function_shape="ovr",
            random_state=seed,
        )
    if model_name == "RF":
        return RandomForestClassifier(
            n_estimators=50,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def estimate_ml_mcu_footprint(
    model_name: str, fitted_model: Any, n_features: int, n_classes: int = 3
) -> dict[str, Any]:
    """Compute exact parameter storage (KB) and analytical ESP32-S3 latency estimate (ms)."""
    # Z-score scaler: n_features means + n_features stds (float32)
    scaler_bytes = 2 * n_features * 4

    if model_name in ("LDA", "LinearSVM"):
        # W: (n_classes, n_features) float32 + b: (n_classes,) float32
        weight_bytes = (n_classes * n_features + n_classes) * 4
        total_kb = (scaler_bytes + weight_bytes) / 1024.0
        macs = n_classes * n_features
        # ESP32-S3 Xtensa LX7 @ 240 MHz: ~15 cycles/float MAC incl. loop & memory -> ~0.06 us/MAC
        # Plus 200-sample TD feature extraction (~200 * n_ch * 10 cycles ~ 0.03 ms)
        est_ms = (macs * 0.00006) + 0.03
        return {
            "model_size_kb": round(total_kb, 3),
            "macs_or_ops": int(macs),
            "est_esp32s3_latency_ms": round(est_ms, 3),
            "footprint_note": "Exact float32 W+b+scaler; latency estimated analytically (not measured on board)",
        }

    if model_name == "RBF_SVM":
        n_sv = int(fitted_model.support_vectors_.shape[0])
        # Support vectors (n_sv, n_features) + dual_coef ((n_classes-1), n_sv) float32
        sv_bytes = (n_sv * n_features + (n_classes - 1) * n_sv + n_classes) * 4
        total_kb = (scaler_bytes + sv_bytes) / 1024.0
        ops = n_sv * (2 * n_features + 1)  # squared dist + exp per SV
        # expf + distance loop ~ 80 cycles per SV*feat / 240 MHz
        est_ms = (n_sv * n_features * 0.00012) + (n_sv * 0.0005) + 0.03
        return {
            "model_size_kb": round(total_kb, 2),
            "macs_or_ops": int(ops),
            "est_esp32s3_latency_ms": round(est_ms, 3),
            "footprint_note": f"{n_sv} support vectors (float32); high Flash/RAM for MCU; latency estimated analytically",
        }

    if model_name == "RF":
        total_nodes = int(sum(est.tree_.node_count for est in fitted_model.estimators_))
        # Compact C node struct: feature(int16), threshold(float32), left(int16), right(int16), value(int16) ~ 12 B
        tree_bytes = total_nodes * 12
        total_kb = (scaler_bytes + tree_bytes) / 1024.0
        n_trees = len(fitted_model.estimators_)
        avg_depth = float(np.mean([est.tree_.max_depth for est in fitted_model.estimators_]))
        ops = int(round(n_trees * avg_depth))
        # ~30 cycles per node traversal on 240 MHz CPU
        est_ms = (ops * 0.00015) + 0.03
        return {
            "model_size_kb": round(total_kb, 2),
            "macs_or_ops": int(ops),
            "est_esp32s3_latency_ms": round(est_ms, 3),
            "footprint_note": f"{n_trees} trees, {total_nodes} total nodes (~12 B/node); latency estimated analytically",
        }

    raise ValueError(model_name)


def run_ml_benchmark(
    config: dict[str, Any],
    records: list[dict[str, Any]] | None = None,
    cohort_df: pd.DataFrame | None = None,
    channel_configs: tuple[str, ...] = ("ch4", "ch2"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare LDA, LinearSVM, RBF_SVM, RF on impaired_arm (Zero-shot & Cal-1) and export LDA C header."""
    if cohort_df is None:
        cohort_df = build_cohort_table(config)
    if records is None:
        records = preprocess_all_recordings(config)

    subset_indices = get_channel_subset_indices(config)
    cohort_subsets = get_cohort_subsets(cohort_df)
    seed = int(config["evaluation"]["random_seed"])
    by_p = _group_recordings_by_patient(records, "impaired_arm")
    all_pids = sorted(by_p.keys())

    model_names = ("LDA", "LinearSVM", "RBF_SVM", "RF")
    per_patient_rows: list[dict[str, Any]] = []
    footprint_records: dict[tuple[str, str], dict[str, Any]] = {}

    for ch_name in channel_configs:
        n_ch = len(subset_indices[ch_name])
        n_feat = n_ch * 5

        raw_by_p: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        z_by_p: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        for pid in all_pids:
            raw_list = []
            z_list = []
            for rec in by_p[pid]:
                x = extract_channel_matrix(rec, ch_name, subset_indices, log_amplitude=True)
                y = rec["y"]
                mu, sd = _zscore_fit(x)
                raw_list.append((x, y))
                z_list.append(((x - mu) / sd, y))
            raw_by_p[pid] = raw_list
            z_by_p[pid] = z_list

        # Fit once on all impaired data to measure representative MCU footprint (and export LDA C headers)
        x_all_z = np.concatenate([x for p in all_pids for x, _ in z_by_p[p]], axis=0)
        y_all = np.concatenate([y for p in all_pids for _, y in z_by_p[p]], axis=0)

        for mname in model_names:
            # For RBF_SVM footprint, fit on a capped pool of 12k windows (LOSO folds use 9k)
            if mname == "RBF_SVM" and len(x_all_z) > 12000:
                rng = np.random.default_rng(seed)
                idx = rng.choice(len(x_all_z), size=12000, replace=False)
                full_m = _make_model(mname, seed).fit(x_all_z[idx], y_all[idx])
            else:
                full_m = _make_model(mname, seed).fit(x_all_z, y_all)
            footprint_records[(ch_name, mname)] = estimate_ml_mcu_footprint(
                mname, full_m, n_features=n_feat
            )
            if mname == "LDA":
                export_lda_c_header(
                    lda_model=full_m,
                    zc_ssc_threshold=float(config["signal_processing"]["zc_ssc_threshold"]),
                    out_path=ROOT / f"firmware/include/lda_weights_{n_ch}ch.h",
                )

        # LOSO evaluation across eligible patients (>= 2 recordings)
        eligible_pids = [p for p in all_pids if len(raw_by_p[p]) >= 2]
        print(
            f"Benchmarking ML models on {ch_name} ({n_ch} ch, {n_feat} TD features) across {len(eligible_pids)} patients...",
            flush=True,
        )

        for pid in eligible_pids:
            recs_raw = raw_by_p[pid]
            test_recs = recs_raw[1:]
            x_cal1, y_cal1 = recs_raw[0]
            mu_c1, sd_c1 = _zscore_fit(x_cal1)
            x_cal1_n = (x_cal1 - mu_c1) / sd_c1

            x_tr_raw = np.concatenate(
                [x for q in all_pids if q != pid for x, _ in raw_by_p[q]], axis=0
            )
            x_tr_z = np.concatenate(
                [x for q in all_pids if q != pid for x, _ in z_by_p[q]], axis=0
            )
            y_tr = np.concatenate(
                [y for q in all_pids if q != pid for _, y in raw_by_p[q]], axis=0
            )
            mu_pop, sd_pop = _zscore_fit(x_tr_raw)
            x_tr_pop = (x_tr_raw - mu_pop) / sd_pop

            # Deterministic stratified subsample for RBF_SVM only (exact cubic scaling barrier on >30k rows)
            rng_fold = np.random.default_rng(seed + pid)
            if len(y_tr) > 9000:
                sub_idx = []
                for c in (0, 1, 2):
                    c_idx = np.where(y_tr == c)[0]
                    sub_idx.append(
                        rng_fold.choice(c_idx, size=min(3000, len(c_idx)), replace=False)
                    )
                svm_idx = np.concatenate(sub_idx)
            else:
                svm_idx = np.arange(len(y_tr))

            for mname in model_names:
                if mname == "RBF_SVM":
                    clf_zs = _make_model(mname, seed).fit(x_tr_pop[svm_idx], y_tr[svm_idx])
                    clf_pop = _make_model(mname, seed).fit(x_tr_z[svm_idx], y_tr[svm_idx])
                else:
                    clf_zs = _make_model(mname, seed).fit(x_tr_pop, y_tr)
                    clf_pop = _make_model(mname, seed).fit(x_tr_z, y_tr)
                clf_cal = _make_model(mname, seed).fit(x_cal1_n, y_cal1)

                # Zero-shot LOSO
                zs_m = [
                    _compute_metrics(y_te, clf_zs.predict((x_te - mu_pop) / sd_pop))
                    for x_te, y_te in test_recs
                ]
                per_patient_rows.append(
                    {
                        "channel_config": ch_name,
                        "model": mname,
                        "protocol": "zero_shot_eval_rec2plus",
                        "patient_id": pid,
                        **_mean_metrics(zs_m),
                    }
                )

                # Firmware configuration: population weights, patient normalization, no fusion
                pn_m = [
                    _compute_metrics(y_te, clf_pop.predict((x_te - mu_c1) / sd_c1))
                    for x_te, y_te in test_recs
                ]
                per_patient_rows.append(
                    {
                        "channel_config": ch_name,
                        "model": mname,
                        "protocol": "patient_norm_eval_rec2plus",
                        "patient_id": pid,
                        **_mean_metrics(pn_m),
                    }
                )

                # LOSO + Cal-1 (score fusion on rec 1 normalization)
                c1_m = []
                for x_te, y_te in test_recs:
                    x_te_n = (x_te - mu_c1) / sd_c1
                    sc = 0.5 * _predict_score_matrix(
                        clf_pop, x_te_n, mname
                    ) + 0.5 * _predict_score_matrix(clf_cal, x_te_n, mname)
                    c1_m.append(_compute_metrics(y_te, np.argmax(sc, axis=1)))
                per_patient_rows.append(
                    {
                        "channel_config": ch_name,
                        "model": mname,
                        "protocol": "cal1_eval_rec2plus",
                        "patient_id": pid,
                        **_mean_metrics(c1_m),
                    }
                )

    per_patient_df = pd.DataFrame(per_patient_rows)
    summary_rows = []
    for cohort_name, pids in cohort_subsets.items():
        sub_c = per_patient_df[per_patient_df["patient_id"].isin(pids)]
        for ch_name in channel_configs:
            for proto in (
                "zero_shot_eval_rec2plus",
                "patient_norm_eval_rec2plus",
                "cal1_eval_rec2plus",
            ):
                for mname in model_names:
                    grp = sub_c[
                        (sub_c["channel_config"] == ch_name)
                        & (sub_c["protocol"] == proto)
                        & (sub_c["model"] == mname)
                    ]
                    if grp.empty:
                        continue
                    ba = grp["balanced_accuracy"].to_numpy()
                    f1 = grp["macro_f1"].to_numpy()
                    er = grp["extension_recall"].to_numpy()
                    lo, hi = _bootstrap_ci(ba, seed=seed)
                    fp = footprint_records[(ch_name, mname)]
                    summary_rows.append(
                        {
                            "cohort": cohort_name,
                            "channel_config": ch_name,
                            "model": mname,
                            "protocol": proto,
                            "n_patients": int(len(grp)),
                            "bal_acc_mean": round(float(np.mean(ba)) * 100.0, 2),
                            "bal_acc_ci95_lo": round(lo * 100.0, 2),
                            "bal_acc_ci95_hi": round(hi * 100.0, 2),
                            "macro_f1_mean": round(float(np.mean(f1)) * 100.0, 2),
                            "ext_recall_mean": round(float(np.nanmean(er)) * 100.0, 2),
                            "model_size_kb": fp["model_size_kb"],
                            "macs_or_ops": fp["macs_or_ops"],
                            "est_esp32s3_latency_ms": fp["est_esp32s3_latency_ms"],
                            "footprint_note": fp["footprint_note"],
                        }
                    )

    summary_df = pd.DataFrame(summary_rows)
    results_dir = Path(config["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    per_patient_df.to_csv(results_dir / "ml_benchmark_per_patient.csv", index=False)
    summary_df.to_csv(results_dir / "ml_benchmark_summary.csv", index=False)
    return per_patient_df, summary_df


def export_lda_c_header(
    lda_model: LinearDiscriminantAnalysis,
    zc_ssc_threshold: float,
    out_path: Path,
) -> None:
    """Export the population LDA and the ZC/SSC deadband it was trained with as a C++ header."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    coef = lda_model.coef_.astype(np.float32)  # (3, n_ch * 5)
    intercept = lda_model.intercept_.astype(np.float32)  # (3,)
    n_ch = coef.shape[1] // 5
    sites = {2: "flexor col 3 + extensor col 15", 4: "flexor cols 2,3 + extensor cols 15,16"}[n_ch]

    def fmt_vec(arr: np.ndarray) -> str:
        return ", ".join(f"{float(v):.6f}f" for v in arr)

    rows_str = ",\n    ".join("{" + fmt_vec(coef[c]) + "}" for c in range(coef.shape[0]))
    content = f"""#pragma once
// Auto-generated from PhysioMio (48 stroke patients, impaired arm, 1000 Hz, 20-450 Hz + 50 Hz notch).
// {n_ch} bipolar channels ({sites}), 5 TD features/ch = {coef.shape[1]} features:
// [log(MAV+1e-6), log(RMS+1e-6), log(WL+1e-6), ZC, SSC] per channel.
// Classes: 0 = Rest, 1 = Grasp (MassFlexion), 2 = Extension (MassExtension).
// Trained on per-recording z-scored features, so inputs MUST be normalized with the mean/std of
// the patient's own calibration (calibration.h). There is no population scaler on purpose.

namespace rehab_glove {{

constexpr int kLdaNumClasses = {coef.shape[0]};
constexpr int kLdaNumFeatures = {coef.shape[1]};

// ZC/SSC deadband (mV, input-referred) used in training
constexpr float kZcSscThresholdMv = {zc_ssc_threshold:.6f}f;

constexpr float kLdaWeights[kLdaNumClasses][kLdaNumFeatures] = {{
    {rows_str}
}};

constexpr float kLdaBias[kLdaNumClasses] = {{
    {fmt_vec(intercept)}
}};

}}  // namespace rehab_glove
"""
    out_path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    cfg = load_config()
    _, summary = run_ml_benchmark(cfg)
    print(summary.to_string(index=False))
