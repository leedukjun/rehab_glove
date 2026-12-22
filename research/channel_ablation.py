"""Channel reduction ablation (64 -> 16 -> 8 -> 4 -> 2) and Co-activation Index analysis.

Scientific design:
- Strictly separates the 3 reporting cohorts with explicit proxy labeling:
    1) fma_ext_1: FMA(MassExtension) == 1 (partial finger opening)
    2) fma_hand_30_80: FMA hand proxy (15 hand movements, max 30 pts) in [30%, 80%]
    3) all_48: all eligible patients out of 48
- Evaluates both healthy_arm and impaired_arm.
- Strictly cross-recording (NO within-4s-segment split):
    * Zero-shot LOSO: train on all other patients (q != p) using training-set standardization;
      test on target patient's independent recordings (rec >= 2, and rec >= 3 for impaired).
    * Short Calibration 1 (Cal-1): population LOSO model + patient's earliest recording (01.parquet)
      for normalization and shrinkage-LDA log-probability fusion; test strictly on rec >= 2.
    * Short Calibration 2 (Cal-2, impaired arm only, patients with >= 3 recs): population LOSO +
      patient's first 2 recordings (01-02.parquet); test strictly on rec >= 3.
- Patients with only 1 recording for an arm are excluded from cross-recording calibration tables
  and explicitly counted in the output metadata.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, f1_score

from research.cohort import build_cohort_table, get_cohort_subsets, load_config
from research.features import transform_features_for_ml
from research.preprocess import get_channel_subset_indices, preprocess_all_recordings


CHANNEL_ORDER = ("ch64", "ch16", "ch8", "ch4", "ch2")
CHANNEL_COUNTS = {"ch64": 64, "ch16": 16, "ch8": 8, "ch4": 4, "ch2": 2}


def extract_channel_matrix(
    rec: dict[str, Any],
    ch_name: str,
    subset_indices: dict[str, list[int]],
    log_amplitude: bool = True,
) -> np.ndarray:
    """Return feature matrix (n_windows, n_ch * 5) for a given channel configuration."""
    if ch_name == "ch64":
        feats = rec["feats_64"]
    else:
        cols = subset_indices[ch_name]
        feats = rec["feats_16"][:, cols, :]
    return transform_features_for_ml(feats, log_amplitude=log_amplitude)


def _zscore_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(x, axis=0)
    sd = np.std(x, axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu, sd


def _fit_lda(x: np.ndarray, y: np.ndarray) -> LinearDiscriminantAnalysis:
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    clf.fit(x, y)
    return clf


def _safe_log_proba(clf: LinearDiscriminantAnalysis, x: np.ndarray) -> np.ndarray:
    probs = clf.predict_proba(x)
    # Align columns to classes [0, 1, 2] defensively
    full = np.full((len(x), 3), 1e-9, dtype=np.float64)
    for idx, cls_id in enumerate(clf.classes_):
        full[:, int(cls_id)] = np.maximum(probs[:, idx], 1e-9)
    return np.log(full)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    ext_mask = y_true == 2
    ext_recall = (
        float(np.mean(y_pred[ext_mask] == 2)) if np.any(ext_mask) else float("nan")
    )
    return {
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "extension_recall": ext_recall,
    }


def _mean_metrics(per_recording: list[dict[str, float]]) -> dict[str, float]:
    """Average each metric over one patient's test recordings."""
    return {k: float(np.mean([m[k] for m in per_recording])) for k in per_recording[0]}


def _bootstrap_ci(values: np.ndarray, seed: int = 42, n_boot: int = 2000) -> tuple[float, float]:
    vals = values[~np.isnan(values)]
    if len(vals) < 2:
        m = float(vals[0]) if len(vals) == 1 else float("nan")
        return m, m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = np.mean(vals[idx], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _group_recordings_by_patient(
    records: list[dict[str, Any]], arm_type: str
) -> dict[int, list[dict[str, Any]]]:
    by_p: dict[int, list[dict[str, Any]]] = {}
    for rec in records:
        if rec["arm_type"] != arm_type:
            continue
        # Only keep recordings containing all 3 target classes
        if len(np.unique(rec["y"])) < 3:
            continue
        by_p.setdefault(rec["patient_id"], []).append(rec)
    for pid in by_p:
        by_p[pid].sort(key=lambda r: (r["days_after_stroke"], r["recording_index"]))
    return by_p


def run_ablation_for_arm(
    records: list[dict[str, Any]],
    cohort_subsets: dict[str, list[int]],
    arm_type: str,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run LOSO zero-shot, Cal-1, and (if impaired) Cal-2 across 64->16->8->4->2 channels."""
    subset_indices = get_channel_subset_indices(config)
    by_p = _group_recordings_by_patient(records, arm_type)
    all_pids = sorted(by_p.keys())

    per_patient_rows: list[dict[str, Any]] = []

    for ch_name in CHANNEL_ORDER:
        n_ch = CHANNEL_COUNTS[ch_name]

        # Precompute per-recording raw feature matrices and per-recording z-scored matrices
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

        # LOSO loop across all patients
        for pid in all_pids:
            recs_raw = raw_by_p[pid]
            n_recs = len(recs_raw)
            if n_recs < 2:
                # Strictly excluded from cross-recording calibration tables (only 1 recording)
                continue

            # Build training pools strictly from OTHER patients (q != pid)
            x_train_raw = np.concatenate(
                [x for q in all_pids if q != pid for x, _ in raw_by_p[q]], axis=0
            )
            y_train = np.concatenate(
                [y for q in all_pids if q != pid for _, y in raw_by_p[q]], axis=0
            )
            mu_pop_raw, sd_pop_raw = _zscore_fit(x_train_raw)
            clf_zero = _fit_lda((x_train_raw - mu_pop_raw) / sd_pop_raw, y_train)

            x_train_z = np.concatenate(
                [x for q in all_pids if q != pid for x, _ in z_by_p[q]], axis=0
            )
            clf_pop_z = _fit_lda(x_train_z, y_train)

            # ---- Protocol A: Test strictly on rec >= 2 (independent from rec 1) ----
            test_recs_ge2 = recs_raw[1:]

            # 1) Zero-shot LOSO (test on rec >= 2, standardized strictly by training population)
            zs_metrics_ge2 = []
            for x_te, y_te in test_recs_ge2:
                pred = clf_zero.predict((x_te - mu_pop_raw) / sd_pop_raw)
                zs_metrics_ge2.append(_compute_metrics(y_te, pred))
            per_patient_rows.append(
                {
                    "arm_type": arm_type,
                    "channel_config": ch_name,
                    "n_channels": n_ch,
                    "protocol": "zero_shot_eval_rec2plus",
                    "patient_id": pid,
                    "n_test_recs": len(test_recs_ge2),
                    **_mean_metrics(zs_metrics_ge2),
                }
            )

            # 2) Cal-1: calibrate strictly on rec 1 (01.parquet), test on rec >= 2
            x_cal1, y_cal1 = recs_raw[0]
            mu_c1, sd_c1 = _zscore_fit(x_cal1)
            clf_c1 = _fit_lda((x_cal1 - mu_c1) / sd_c1, y_cal1)

            c1_metrics_ge2 = []
            for x_te, y_te in test_recs_ge2:
                x_te_n = (x_te - mu_c1) / sd_c1
                score = 0.5 * _safe_log_proba(clf_pop_z, x_te_n) + 0.5 * _safe_log_proba(
                    clf_c1, x_te_n
                )
                pred = np.argmax(score, axis=1)
                c1_metrics_ge2.append(_compute_metrics(y_te, pred))
            per_patient_rows.append(
                {
                    "arm_type": arm_type,
                    "channel_config": ch_name,
                    "n_channels": n_ch,
                    "protocol": "cal1_eval_rec2plus",
                    "patient_id": pid,
                    "n_test_recs": len(test_recs_ge2),
                    **_mean_metrics(c1_metrics_ge2),
                }
            )

            # ---- Protocol B: Patients with >= 3 recordings (impaired arm paired Zero-shot vs Cal-1 vs Cal-2 on rec >= 3) ----
            if n_recs >= 3:
                test_recs_ge3 = recs_raw[2:]

                # Zero-shot on rec >= 3
                zs_m3 = [
                    _compute_metrics(y_te, clf_zero.predict((x_te - mu_pop_raw) / sd_pop_raw))
                    for x_te, y_te in test_recs_ge3
                ]
                per_patient_rows.append(
                    {
                        "arm_type": arm_type,
                        "channel_config": ch_name,
                        "n_channels": n_ch,
                        "protocol": "zero_shot_eval_rec3plus",
                        "patient_id": pid,
                        "n_test_recs": len(test_recs_ge3),
                        **_mean_metrics(zs_m3),
                    }
                )

                # Cal-1 evaluated on rec >= 3 (exact same test set as Cal-2)
                c1_m3 = []
                for x_te, y_te in test_recs_ge3:
                    x_te_n = (x_te - mu_c1) / sd_c1
                    score = 0.5 * _safe_log_proba(clf_pop_z, x_te_n) + 0.5 * _safe_log_proba(
                        clf_c1, x_te_n
                    )
                    c1_m3.append(_compute_metrics(y_te, np.argmax(score, axis=1)))
                per_patient_rows.append(
                    {
                        "arm_type": arm_type,
                        "channel_config": ch_name,
                        "n_channels": n_ch,
                        "protocol": "cal1_eval_rec3plus",
                        "patient_id": pid,
                        "n_test_recs": len(test_recs_ge3),
                        **_mean_metrics(c1_m3),
                    }
                )

                # Cal-2: calibrate on rec 1 + rec 2 (01-02.parquet), test strictly on rec >= 3
                x_cal2 = np.concatenate([recs_raw[0][0], recs_raw[1][0]], axis=0)
                y_cal2 = np.concatenate([recs_raw[0][1], recs_raw[1][1]], axis=0)
                mu_c2, sd_c2 = _zscore_fit(x_cal2)
                clf_c2 = _fit_lda((x_cal2 - mu_c2) / sd_c2, y_cal2)

                c2_m3 = []
                for x_te, y_te in test_recs_ge3:
                    x_te_n = (x_te - mu_c2) / sd_c2
                    score = 0.5 * _safe_log_proba(clf_pop_z, x_te_n) + 0.5 * _safe_log_proba(
                        clf_c2, x_te_n
                    )
                    c2_m3.append(_compute_metrics(y_te, np.argmax(score, axis=1)))
                per_patient_rows.append(
                    {
                        "arm_type": arm_type,
                        "channel_config": ch_name,
                        "n_channels": n_ch,
                        "protocol": "cal2_eval_rec3plus",
                        "patient_id": pid,
                        "n_test_recs": len(test_recs_ge3),
                        **_mean_metrics(c2_m3),
                    }
                )

    per_patient_df = pd.DataFrame(per_patient_rows)

    # Aggregate across the 3 explicitly separated cohort groups
    summary_rows: list[dict[str, Any]] = []
    seed = int(config["evaluation"]["random_seed"])
    for cohort_name, pids in cohort_subsets.items():
        sub_c = per_patient_df[per_patient_df["patient_id"].isin(pids)]
        for protocol in sorted(sub_c["protocol"].unique()):
            for ch_name in CHANNEL_ORDER:
                grp = sub_c[
                    (sub_c["protocol"] == protocol) & (sub_c["channel_config"] == ch_name)
                ]
                if grp.empty:
                    continue
                ba_vals = grp["balanced_accuracy"].to_numpy()
                f1_vals = grp["macro_f1"].to_numpy()
                er_vals = grp["extension_recall"].to_numpy()
                ba_lo, ba_hi = _bootstrap_ci(ba_vals, seed=seed)
                f1_lo, f1_hi = _bootstrap_ci(f1_vals, seed=seed)
                summary_rows.append(
                    {
                        "cohort": cohort_name,
                        "arm_type": arm_type,
                        "protocol": protocol,
                        "channel_config": ch_name,
                        "n_channels": CHANNEL_COUNTS[ch_name],
                        "n_patients": int(len(grp)),
                        "n_patients_total_in_cohort": int(len(pids)),
                        "n_excluded_insufficient_recs": int(len(pids) - len(grp)),
                        "bal_acc_mean": round(float(np.mean(ba_vals)) * 100.0, 2),
                        "bal_acc_sd": round(float(np.std(ba_vals, ddof=1)) * 100.0, 2)
                        if len(ba_vals) > 1
                        else 0.0,
                        "bal_acc_ci95_lo": round(ba_lo * 100.0, 2),
                        "bal_acc_ci95_hi": round(ba_hi * 100.0, 2),
                        "macro_f1_mean": round(float(np.mean(f1_vals)) * 100.0, 2),
                        "macro_f1_ci95_lo": round(f1_lo * 100.0, 2),
                        "macro_f1_ci95_hi": round(f1_hi * 100.0, 2),
                        "ext_recall_mean": round(float(np.nanmean(er_vals)) * 100.0, 2),
                    }
                )

    return per_patient_df, pd.DataFrame(summary_rows)


def summarize_calibration_effect(
    per_patient_df: pd.DataFrame, cohort_subsets: dict[str, list[int]]
) -> pd.DataFrame:
    """Paired per-patient change of calibration vs. zero-shot on the same impaired-arm test recordings."""
    rows = []
    imp = per_patient_df[per_patient_df["arm_type"] == "impaired_arm"]
    for cohort_name, pids in cohort_subsets.items():
        for ch_name in CHANNEL_ORDER:
            sub = imp[imp["patient_id"].isin(pids) & (imp["channel_config"] == ch_name)]
            wide = sub.pivot(index="patient_id", columns="protocol", values="balanced_accuracy")
            for cal, zero in (
                ("cal1_eval_rec2plus", "zero_shot_eval_rec2plus"),
                ("cal1_eval_rec3plus", "zero_shot_eval_rec3plus"),
                ("cal2_eval_rec3plus", "zero_shot_eval_rec3plus"),
            ):
                diff = (wide[cal] - wide[zero]).dropna()
                rows.append(
                    {
                        "cohort": cohort_name,
                        "channel_config": ch_name,
                        "protocol": cal,
                        "n_patients": len(diff),
                        "delta_bal_acc_points": round(100.0 * float(diff.mean()), 2),
                        "n_patients_worse": int((diff < 0).sum()),
                        "wilcoxon_p_uncorrected": round(float(wilcoxon(diff).pvalue), 4),
                    }
                )
    return pd.DataFrame(rows)


def analyze_coactivation(
    records: list[dict[str, Any]],
    cohort_subsets: dict[str, list[int]],
) -> pd.DataFrame:
    """Compare flexor-extensor Co-activation Index (CI) between healthy and impaired arms."""
    rows_rec = []
    for rec in records:
        for ch_key in ("ci_4ch", "ci_2ch"):
            ci = rec[ch_key]
            rows_rec.append(
                {
                    "patient_id": rec["patient_id"],
                    "arm_type": rec["arm_type"],
                    "channel_pair": "4ch_cols_2_3_vs_15_16"
                    if ch_key == "ci_4ch"
                    else "2ch_col_3_vs_15",
                    **ci,
                }
            )
    df_rec = pd.DataFrame(rows_rec)
    # Average per patient & arm first to avoid weighting patients with more recordings
    df_pat = (
        df_rec.groupby(["patient_id", "arm_type", "channel_pair"], as_index=False)
        .mean(numeric_only=True)
    )

    summary_rows = []
    for cohort_name, pids in cohort_subsets.items():
        sub = df_pat[df_pat["patient_id"].isin(pids)]
        for pair_name in ("4ch_cols_2_3_vs_15_16", "2ch_col_3_vs_15"):
            sp = sub[sub["channel_pair"] == pair_name]
            h = sp[sp["arm_type"] == "healthy_arm"].set_index("patient_id")
            imp = sp[sp["arm_type"] == "impaired_arm"].set_index("patient_id")
            common = sorted(set(h.index) & set(imp.index))
            if not common:
                continue

            h_ci = h.loc[common, "ci_fw_extension"].to_numpy()
            i_ci = imp.loc[common, "ci_fw_extension"].to_numpy()
            h_ant = h.loc[common, "antagonist_ratio_extension"].to_numpy()
            i_ant = imp.loc[common, "antagonist_ratio_extension"].to_numpy()
            h_gr = h.loc[common, "ci_fw_grasp"].to_numpy()
            i_gr = imp.loc[common, "ci_fw_grasp"].to_numpy()

            try:
                _, p_ci_ext = wilcoxon(i_ci, h_ci)
            except Exception:
                p_ci_ext = float("nan")
            try:
                _, p_ant_ext = wilcoxon(i_ant, h_ant)
            except Exception:
                p_ant_ext = float("nan")

            summary_rows.append(
                {
                    "cohort": cohort_name,
                    "channel_pair": pair_name,
                    "n_paired_patients": len(common),
                    "ci_fw_ext_healthy_mean": round(float(np.nanmean(h_ci)), 4),
                    "ci_fw_ext_healthy_sd": round(float(np.nanstd(h_ci, ddof=1)), 4),
                    "ci_fw_ext_impaired_mean": round(float(np.nanmean(i_ci)), 4),
                    "ci_fw_ext_impaired_sd": round(float(np.nanstd(i_ci, ddof=1)), 4),
                    "ci_fw_ext_diff_imp_minus_hlt": round(
                        float(np.nanmean(i_ci - h_ci)), 4
                    ),
                    "wilcoxon_p_ci_fw_ext": round(float(p_ci_ext), 5),
                    "antag_ratio_ext_healthy_mean": round(float(np.nanmean(h_ant)), 4),
                    "antag_ratio_ext_impaired_mean": round(float(np.nanmean(i_ant)), 4),
                    "wilcoxon_p_antag_ext": round(float(p_ant_ext), 5),
                    "ci_fw_grasp_healthy_mean": round(float(np.nanmean(h_gr)), 4),
                    "ci_fw_grasp_impaired_mean": round(float(np.nanmean(i_gr)), 4),
                }
            )
    return pd.DataFrame(summary_rows)


def compute_bipolar_topography(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Compute median RMS (uV) across the 16 mirrored bipolar columns for healthy & impaired arms."""
    rows = []
    for arm in ("healthy_arm", "impaired_arm"):
        arm_recs = [r["rms_16_uv"] for r in records if r["arm_type"] == arm]
        if not arm_recs:
            continue
        arr = np.stack(arm_recs, axis=0)  # (N_rec, 3, 16)
        med = np.nanmedian(arr, axis=0)
        for col_idx in range(16):
            rows.append(
                {
                    "arm_type": arm,
                    "col_1idx_mirrored": col_idx + 1,
                    "rest_rms_uv": round(float(med[0, col_idx]), 2),
                    "grasp_rms_uv": round(float(med[1, col_idx]), 2),
                    "extension_rms_uv": round(float(med[2, col_idx]), 2),
                    "ext_to_grasp_ratio": round(
                        float(med[2, col_idx] / max(med[1, col_idx], 1e-6)), 3
                    ),
                }
            )
    return pd.DataFrame(rows)


def plot_ablation_curves(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot channel reduction ablation curves (64 -> 16 -> 8 -> 4 -> 2) across the 3 cohorts."""
    cohorts = [
        ("fma_ext_1", "FMA(MassExtension) = 1\n(mở tay một phần)"),
        ("fma_hand_30_80", "FMA tay proxy [30%, 80%]\n(15 động tác, tối đa 30 điểm)"),
        ("all_48", "Toàn bộ 48 bệnh nhân\n(đối chiếu tổng thể)"),
    ]
    x_pos = np.arange(len(CHANNEL_ORDER))
    x_labels = ["64\n(CAR)", "16\n(Bip)", "8\n(Bip)", "4\n(Gấp/Duỗi)", "2\n(Gấp/Duỗi)"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    styles = [
        ("healthy_arm", "zero_shot_eval_rec2plus", "Tay lành - LOSO Zero-shot", "#2b8cbe", "--", "o"),
        ("healthy_arm", "cal1_eval_rec2plus", "Tay lành - LOSO + Cal-1 (01.pq)", "#08519c", "-", "o"),
        ("impaired_arm", "zero_shot_eval_rec2plus", "Tay liệt - LOSO Zero-shot", "#fc8d59", "--", "s"),
        ("impaired_arm", "cal1_eval_rec2plus", "Tay liệt - LOSO + Cal-1 (01.pq)", "#d7301f", "-", "s"),
        ("impaired_arm", "cal2_eval_rec3plus", "Tay liệt - LOSO + Cal-2 (01-02.pq)", "#7f0000", "-", "^"),
    ]

    for ax, (cohort_key, title) in zip(axes, cohorts):
        sub = summary_df[summary_df["cohort"] == cohort_key]
        for arm, proto, label, color, ls, marker in styles:
            s = sub[(sub["arm_type"] == arm) & (sub["protocol"] == proto)]
            if s.empty:
                continue
            s = s.set_index("channel_config").reindex(CHANNEL_ORDER)
            ax.plot(
                x_pos,
                s["bal_acc_mean"],
                label=label,
                color=color,
                linestyle=ls,
                marker=marker,
                linewidth=2.0,
                markersize=6,
            )
            ax.fill_between(
                x_pos,
                s["bal_acc_ci95_lo"],
                s["bal_acc_ci95_hi"],
                color=color,
                alpha=0.10,
            )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=9)
        ax.set_ylim(45, 102)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.set_xlabel("Cấu hình kênh (fs=1000 Hz, 20-450 Hz)")

    axes[0].set_ylabel("Balanced Accuracy (%) — trung bình theo bệnh nhân")
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=True)
    fig.suptitle(
        "Thí nghiệm giảm kênh PhysioMio (64 → 16 → 8 → 4 → 2) | 3 lớp Rest / Grasp / Extension | Cross-recording LOSO",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.11, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def run_channel_ablation_pipeline(
    config: dict[str, Any],
    records: list[dict[str, Any]] | None = None,
    cohort_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Execute full channel ablation, co-activation, and topography analyses."""
    if cohort_df is None:
        cohort_df = build_cohort_table(config)
    if records is None:
        records = preprocess_all_recordings(config)

    cohort_subsets = get_cohort_subsets(cohort_df)
    results_dir = Path(config["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Running channel ablation (64 -> 16 -> 8 -> 4 -> 2) on healthy_arm...", flush=True)
    pat_h, sum_h = run_ablation_for_arm(records, cohort_subsets, "healthy_arm", config)
    print("Running channel ablation (64 -> 16 -> 8 -> 4 -> 2) on impaired_arm...", flush=True)
    pat_i, sum_i = run_ablation_for_arm(records, cohort_subsets, "impaired_arm", config)

    all_pat = pd.concat([pat_h, pat_i], ignore_index=True)
    all_sum = pd.concat([sum_h, sum_i], ignore_index=True)
    all_pat.to_csv(results_dir / "ablation_per_patient.csv", index=False)
    all_sum.to_csv(results_dir / "ablation_summary.csv", index=False)
    cal_df = summarize_calibration_effect(all_pat, cohort_subsets)
    cal_df.to_csv(results_dir / "calibration_effect.csv", index=False)

    ci_df = analyze_coactivation(records, cohort_subsets)
    ci_df.to_csv(results_dir / "coactivation_summary.csv", index=False)

    topo_df = compute_bipolar_topography(records)
    topo_df.to_csv(results_dir / "bipolar_topography_1000hz.csv", index=False)

    plot_ablation_curves(all_sum, results_dir / "channel_ablation_curves.png")

    return {
        "ablation_summary": all_sum,
        "calibration_effect": cal_df,
        "coactivation_summary": ci_df,
        "topography": topo_df,
    }


if __name__ == "__main__":
    cfg = load_config()
    out = run_channel_ablation_pipeline(cfg)
    print("\n=== ABLATION SUMMARY (Cal-1, eval rec>=2) ===")
    df = out["ablation_summary"]
    print(df[df["protocol"] == "cal1_eval_rec2plus"].to_string(index=False))
    print("\n=== CO-ACTIVATION INDEX SUMMARY ===")
    print(out["coactivation_summary"].to_string(index=False))
