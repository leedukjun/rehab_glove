"""Master runner for the offline PhysioMio research pipeline (Parts 1 & 2).

Runs:
  1. Cohort stratification with explicit FMA hand-proxy labeling (15 movements, max 30 pts)
  2. Preprocessing all 329 recordings (2048 -> 1000 Hz, 20-450 Hz + 50 Hz notch, 200 ms / 50 ms)
  3. Channel reduction ablation (64 -> 16 -> 8 -> 4 -> 2) for healthy & impaired arms
     under strict cross-recording LOSO zero-shot, Cal-1, and Cal-2 + Co-activation Index (CI)
  4. Lightweight ML comparison (LDA, LinearSVM, RBF_SVM, RF) vs. compact 1D-CNN (FP32 & int8 TFLM)
  5. Generates unified comparison tables, figures, and a concise Markdown summary report in results/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.channel_ablation import run_channel_ablation_pipeline
from research.cohort import (
    build_cohort_table,
    load_config,
    save_cohort_artifacts,
    summarize_cohort,
)
from research.models_cnn_tflite import run_cnn_tflite_benchmark
from research.models_ml import run_ml_benchmark
from research.preprocess import preprocess_all_recordings


def plot_model_comparison(combined_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Balanced Accuracy vs. Model Size (KB) for Cal-1 on ch4 across the 3 cohorts."""
    sub = combined_df[
        (combined_df["channel_config"] == "ch4")
        & (combined_df["protocol"] == "cal1_eval_rec2plus")
        & (combined_df["model"] != "TinyCNN_fp32")
    ]
    if sub.empty:
        return

    cohorts = [
        ("fma_ext_1", "FMA(MassExtension)=1 (n=10)"),
        ("fma_hand_30_80", "FMA tay proxy [30%,80%] (n=21)"),
        ("all_48", "Toàn bộ tay liệt >=2 lượt (n=46)"),
    ]
    model_order = ["LDA", "LinearSVM", "RBF_SVM", "RF", "TinyCNN_int8_TFLM"]
    colors = ["#1b9e77", "#7570b3", "#e7298a", "#66a61e", "#d95f02"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)
    for ax, (ckey, title) in zip(axes, cohorts):
        sc = sub[sub["cohort"] == ckey].set_index("model").reindex(model_order)
        x = np.arange(len(model_order))
        bars = ax.bar(x, sc["bal_acc_mean"], color=colors, width=0.62, edgecolor="black", alpha=0.88)
        for bar, (_, row) in zip(bars, sc.iterrows()):
            if pd.isna(row["bal_acc_mean"]):
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                row["bal_acc_mean"] + 0.8,
                f"{row['bal_acc_mean']:.1f}%\n({row['model_size_kb']:.1f} KB)",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["LDA", "LinSVM", "RBF-SVM", "RF(50)", "1D-CNN\nint8"], fontsize=8.5)
        ax.set_ylim(50, 103)
        ax.grid(axis="y", linestyle=":", alpha=0.6)

    axes[0].set_ylabel("Balanced Accuracy (%) — Tay liệt, 4 kênh, Cal-1")
    fig.suptitle(
        "So sánh mô hình nhẹ trên 4 kênh lưỡng cực (cột 2,3 gấp + cột 15,16 duỗi) | Hiệu chuẩn 1 lượt (01.parquet)",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def write_research_report(
    cohort_summary: dict,
    ablation_df: pd.DataFrame,
    calibration_df: pd.DataFrame,
    ci_df: pd.DataFrame,
    combined_models_df: pd.DataFrame,
    cnn_meta: dict,
    out_path: Path,
) -> None:
    """Write a transparent Markdown report strictly from measured offline outputs."""
    lines = [
        "# Báo cáo kết quả thực nghiệm offline trên PhysioMio (1000 Hz, 20–450 Hz + Notch 50 Hz)",
        "",
        "## 1. Phân nhóm bệnh nhân & Lưu ý khoa học về điểm FMA",
        "",
        f"> **LƯU Ý BẮT BUỘC:** {cohort_summary['proxy_disclaimer']}",
        "",
        "| Nhóm đối tượng (proxy từ 15 động tác tay, tối đa 30 điểm) | Số BN | Trung vị FMA tay proxy (%) | Khoảng (%) | Tay lành ≥2 lượt (loại 1 lượt) | Tay liệt ≥2 lượt (loại 1 lượt) | Tay liệt ≥3 lượt (cho Cal-2) |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    labels_map = {
        "fma_ext_1": "`FMA(MassExtension) = 1` (mở tay một phần)",
        "fma_hand_30_80": "`FMA tay proxy ∈ [30%, 80%]` (mức trung bình)",
        "all_48": "Toàn bộ 48 bệnh nhân",
    }
    for key in ("fma_ext_1", "fma_hand_30_80", "all_48"):
        g = cohort_summary["groups"][key]
        lines.append(
            f"| {labels_map[key]} | {g['n_patients']} | {g['fma_hand_proxy_pct_median']:.1f}% | "
            f"{g['fma_hand_proxy_pct_min']:.1f}–{g['fma_hand_proxy_pct_max']:.1f}% | "
            f"{g['n_healthy_ge2_recs']} (loại {g['n_healthy_only1_rec_excluded_cal']}) | "
            f"{g['n_impaired_ge2_recs']} (loại {g['n_impaired_only1_rec_excluded_cal']}) | "
            f"{g['n_impaired_ge3_recs_for_cal2']} |"
        )

    lines += [
        "",
        "## 2. Cấu hình kênh giải phẫu trên lưới 4×16 (đã lật gương theo cột 15 = xương trụ)",
        "",
        "- `ch64`: Toàn bộ 64 kênh đơn cực (4×16) trừ trung bình chung (CAR).",
        "- `ch16`: 16 kênh lưỡng cực dọc cẳng tay (`hàng 1 − hàng 3`, đủ 16 cột 1..16).",
        "- `ch8`: 8 kênh lưỡng cực cách đều (`hàng 1 − hàng 3`, cột `1, 3, 5, 7, 9, 11, 13, 15`).",
        "- `ch4`: 4 kênh lưỡng cực cặp gấp–duỗi (`hàng 1 − hàng 3`, cơ gấp FDS/FCR cột `2, 3` + cơ duỗi EDC cột `15, 16`).",
        "- `ch2`: 2 kênh lưỡng cực tối thiểu (`hàng 1 − hàng 3`, cơ gấp cột `3` + cơ duỗi cột `15`).",
        "",
        "## 3. Kết quả thí nghiệm giảm kênh (64 → 16 → 8 → 4 → 2) — Balanced Accuracy (%)",
        "",
        "Giao thức cross-recording chặt (KHÔNG cắt trong cùng đoạn 4 s): Zero-shot LOSO và Cal-1 (`01.parquet`) đều chấm trên các lượt ghi độc lập `rec ≥ 2`; Cal-2 (`01–02.parquet`, chỉ có ở tay liệt có ≥ 3 lượt) chấm trên `rec ≥ 3`.",
        "",
    ]

    for ckey in ("fma_ext_1", "fma_hand_30_80", "all_48"):
        lines.append(f"### 3.{['fma_ext_1','fma_hand_30_80','all_48'].index(ckey)+1}. {labels_map[ckey]}")
        lines.append("")
        lines.append(
            "| Tay | Kịch bản | n BN | 64 kênh | 16 kênh | 8 kênh | 4 kênh (2,3,15,16) | 2 kênh (3,15) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        sub = ablation_df[ablation_df["cohort"] == ckey]
        for arm, arm_lbl in (("healthy_arm", "Tay lành"), ("impaired_arm", "Tay liệt")):
            for proto, proto_lbl in (
                ("zero_shot_eval_rec2plus", "LOSO Zero-shot (eval rec≥2)"),
                ("cal1_eval_rec2plus", "LOSO + Cal-1 (01.pq → rec≥2)"),
                ("zero_shot_eval_rec3plus", "LOSO Zero-shot (eval rec≥3)"),
                ("cal1_eval_rec3plus", "LOSO + Cal-1 (01.pq → rec≥3)"),
                ("cal2_eval_rec3plus", "LOSO + Cal-2 (01-02.pq → rec≥3)"),
            ):
                s = sub[(sub["arm_type"] == arm) & (sub["protocol"] == proto)]
                if s.empty:
                    continue
                s = s.set_index("channel_config")
                n_p = int(s.iloc[0]["n_patients"])
                vals = [
                    f"{s.loc[c, 'bal_acc_mean']:.1f}% (F1 {s.loc[c, 'macro_f1_mean']:.1f}%)"
                    if c in s.index
                    else "—"
                    for c in ("ch64", "ch16", "ch8", "ch4", "ch2")
                ]
                lines.append(f"| {arm_lbl} | {proto_lbl} | {n_p} | " + " | ".join(vals) + " |")
        lines.append("")

    lines += [
        "### 3.4. Hiệu chuẩn ngắn có giúp không? (tay liệt, LDA, so cặp trên cùng lượt test)",
        "",
        "Số dương là tốt hơn zero-shot. p chưa hiệu chỉnh cho so sánh nhiều lần, nên p < 0.05 ở một ô riêng lẻ chưa phải bằng chứng.",
        "",
        "| Nhóm | Kênh | Kịch bản | n BN | Δ Bal Acc (điểm) | Số BN kém đi | Wilcoxon p |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for _, r in calibration_df.iterrows():
        lines.append(
            f"| `{r['cohort']}` | `{r['channel_config']}` | `{r['protocol']}` | {r['n_patients']} | "
            f"{r['delta_bal_acc_points']:+.1f} | {r['n_patients_worse']} | {r['wilcoxon_p_uncorrected']:.3g} |"
        )
    lines.append("")

    lines += [
        "## 4. Chỉ số đồng co cơ gấp–duỗi (Co-activation Index — CI)",
        "",
        "| Nhóm FMA tay proxy | Cặp kênh | n cặp | CI_FW khi Mở (Lành) | CI_FW khi Mở (Liệt) | Δ (Liệt − Lành) | Wilcoxon p | Tỷ lệ gấp cản duỗi (Lành → Liệt) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in ci_df.iterrows():
        lines.append(
            f"| {labels_map.get(r['cohort'], r['cohort'])} | `{r['channel_pair']}` | {int(r['n_paired_patients'])} | "
            f"{r['ci_fw_ext_healthy_mean']:.3f} ± {r['ci_fw_ext_healthy_sd']:.3f} | "
            f"{r['ci_fw_ext_impaired_mean']:.3f} ± {r['ci_fw_ext_impaired_sd']:.3f} | "
            f"{r['ci_fw_ext_diff_imp_minus_hlt']:+.3f} | {r['wilcoxon_p_ci_fw_ext']:.4g} | "
            f"{r['antag_ratio_ext_healthy_mean']:.3f} → {r['antag_ratio_ext_impaired_mean']:.3f} (p={r['wilcoxon_p_antag_ext']:.4g}) |"
        )

    lines += [
        "",
        "CI tính từ hai vị trí này chưa phân biệt được tay liệt với tay lành, nên không được dùng làm chỉ số co cứng; trong firmware nó chỉ dùng để giảm bớt lực hỗ trợ.",
        "",
        "## 5. So sánh mô hình nhẹ: ML cổ điển (5 đặc trưng TD) vs. 1D-CNN lượng tử hóa int8 (TFLite Micro)",
        "",
        "> **Ghi chú giao thức & độ trễ:** ML cổ điển đánh giá bằng LOSO (47 BN huấn luyện); 1D-CNN đánh giá bằng 5-fold Stratified Subject-Grouped CV (0 trùng lặp bệnh nhân giữa train/test). Độ trễ suy luận ESP32-S3 là **ước tính phân tích** từ số phép toán (MACs/nút cây), chưa đo trên mạch thật.",
        ">",
        "> **`Firmware`** = mô hình quần thể + chuẩn hóa bằng lượt hiệu chuẩn của bệnh nhân. Đây là cấu hình găng thật chạy (với LDA). `Cal-1` còn trộn thêm mô hình riêng của bệnh nhân, firmware chưa có phần này.",
        "",
        "| Nhóm | Kênh | Kịch bản | Mô hình | Bal Acc (%) | Macro F1 (%) | Ext Recall (%) | Kích thước (KB) | MACs/Ops | Độ trễ ESP32-S3 ước tính (ms) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    protocol_labels = {"patient_norm_eval_rec2plus": "Firmware", "cal1_eval_rec2plus": "Cal-1"}
    for _, r in combined_models_df.iterrows():
        if r["protocol"] not in protocol_labels:
            continue
        lines.append(
            f"| `{r['cohort']}` | `{r['channel_config']}` | {protocol_labels[r['protocol']]} | `{r['model']}` | "
            f"{r['bal_acc_mean']:.1f}% [{r['bal_acc_ci95_lo']:.1f}; {r['bal_acc_ci95_hi']:.1f}] | "
            f"{r['macro_f1_mean']:.1f}% | {r['ext_recall_mean']:.1f}% | "
            f"{r['model_size_kb']} | {int(r['macs_or_ops']):,} | {r['est_esp32s3_latency_ms']} |"
        )

    lines += [
        "",
        "### Chi tiết đóng gói TFLite Micro int8 (1D-CNN)",
        "",
    ]
    for ch_key, m in cnn_meta.items():
        lines.append(
            f"- **{ch_key}**: `{m['tflite_path']}` — kích thước thật **{m['size_kb']} KB** "
            f"({m['size_bytes']} bytes, đạt mục tiêu < 50 KB), {m['total_params']} tham số, "
            f"{m['macs']:,} MACs, Tensor Arena ước tính ~{m['est_tensor_arena_kb']} KB, "
            f"độ trễ suy luận ước tính trên ESP32-S3: {m['est_esp32s3_latency_esp_nn_ms']}–{m['est_esp32s3_latency_scalar_ms']} ms."
        )

    g = cohort_summary["groups"]["all_48"]
    lines += [
        "",
        "## 6. Giới hạn bắt buộc phải nêu khi trích dẫn các số trên",
        "",
        "- **Một lần thử mỗi động tác:** mỗi lượt ghi chỉ có một đoạn giữ khoảng 4 giây cho mỗi lớp. Các cửa sổ 200 ms trong đoạn chồng lấn 75%, nên cỡ mẫu thật là số bệnh nhân, không phải số cửa sổ.",
        "- **Thứ tự cố định:** cả 329 lượt ghi có cùng thứ tự động tác (Nghỉ đứng đầu, Nắm thứ 2, Mở thứ 12). Không tách được ý định khỏi thời điểm đo, ví dụ mỏi cơ hay điện cực trôi. Khi tự thu dữ liệu phải xáo thứ tự.",
        f"- **Cùng ngày đo:** lượt 1 và lượt 2 cùng ngày ở {g['n_healthy_rec1_rec2_same_day']}/{g['n_healthy_ge2_recs']} tay lành và {g['n_impaired_rec1_rec2_same_day']}/{g['n_impaired_ge2_recs']} tay liệt. Vì vậy kết quả hiệu chuẩn của tay lành chưa đo ảnh hưởng của việc đeo lại điện cực sang ngày khác. Với tay liệt, phần lớn các lượt chấm là khác ngày; so sánh cùng ngày và khác ngày có trong `results/report_numbers.txt`.",
        "- **Không có lúc chuyển động tác:** dữ liệu chỉ có đoạn giữ ổn định. Khi dùng thật độ chính xác có thể thấp hơn.",
        "- **Chọn cột kênh trên toàn bộ 48 bệnh nhân:** vị trí ch4 và ch2 lấy từ bản đồ biên độ gồm cả người test, nên hai cấu hình này lạc quan nhẹ.",
        "- **Phần cứng khác:** PhysioMio dùng điện cực và bộ khuếch đại khác SEN0240. Chưa có số nào ở đây đo trên găng thật.",
        "",
        "## 7. Nguồn dữ liệu",
        "",
        "Ilg J., Oldemeier A.C.R., Fieweger M., Deuschel L., Rieckmann P., Young P., Krause S., Lueth T.C. *PhysioMio: bilateral and longitudinal HD-sEMG dataset of 16 hand gestures from 48 stroke patients.* Scientific Data 13 (2026). https://www.nature.com/articles/s41597-026-06557-0",
        "",
        "Dữ liệu dùng theo PhysioMio Data Use Agreement: nghiên cứu phải có chấp thuận của hội đồng đạo đức, không phân phối lại dữ liệu, trích dẫn nguồn, và xóa bản sao khi kết thúc đề tài.",
    ]

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    cfg = load_config()
    results_dir = Path(cfg["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    cohort_df = build_cohort_table(cfg)
    save_cohort_artifacts(cohort_df, results_dir)
    cohort_summary = summarize_cohort(cohort_df)

    records = preprocess_all_recordings(cfg)
    ablation_out = run_channel_ablation_pipeline(cfg, records=records, cohort_df=cohort_df)
    _, ml_summary = run_ml_benchmark(cfg, records=records, cohort_df=cohort_df)
    _, cnn_summary, cnn_meta = run_cnn_tflite_benchmark(cfg, records=records, cohort_df=cohort_df)

    combined = pd.concat([ml_summary, cnn_summary], ignore_index=True)
    combined.to_csv(results_dir / "models_comparison_combined.csv", index=False)
    with open(results_dir / "cnn_export_metadata.json", "w", encoding="utf-8") as f:
        json.dump(cnn_meta, f, indent=2, ensure_ascii=False)

    plot_model_comparison(combined, results_dir / "model_comparison_ch4.png")
    write_research_report(
        cohort_summary=cohort_summary,
        ablation_df=ablation_out["ablation_summary"],
        calibration_df=ablation_out["calibration_effect"],
        ci_df=ablation_out["coactivation_summary"],
        combined_models_df=combined,
        cnn_meta=cnn_meta,
        out_path=results_dir / "OFFLINE_RESEARCH_REPORT.md",
    )
    print(f"\nAll offline research experiments complete! Report: {results_dir / 'OFFLINE_RESEARCH_REPORT.md'}")


if __name__ == "__main__":
    main()
