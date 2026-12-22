"""Quantitative comparison tool: Ag/AgCl wet electrodes vs. reusable dry electrodes.

  Given two CSV recordings collected on the SAME forearm flexor/extensor sites (with columns
  `time_s`, `label` in {Rest, Grasp, Extension} (anything else is ignored), and `ch0..chK` in uV at fs=1000 Hz):
  Computes per-channel:
    - Filtered Active-vs-Rest SNR (dB): 10 * log10((P_active - P_rest) / P_rest) and 20 * log10(RMS_active / RMS_rest)
    - Raw 50 Hz mains interference ratio (%) & peak dB above local floor
    - Low-frequency (< 20 Hz) motion/skin-electrode drift ratio (%)
    - Baseline Rest noise RMS (uV) after 20-450 Hz + 50 Hz notch filtering
  Produces a side-by-side comparison CSV table and diagnostic PNG figure.

IMPORTANT: Pass real hardware CSV files via `--wet-csv` and `--dry-csv` once electrodes are tested.
The `--demo-synthetic` flag exists ONLY to self-test the tool offline and clearly stamps all outputs
as SYNTHETIC DEMO (NOT real electrode measurements).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import sosfilt

from research.cohort import ROOT
from research.preprocess import design_emg_sos_filters
from tools.live_diagnostics import analyze_fft_and_50hz
from tools.mock_glove_stream import generate_synthetic_emg_recording


def compute_electrode_channel_metrics(
    raw_signal_uv: np.ndarray,
    labels: np.ndarray,
    fs_hz: float = 1000.0,
) -> dict[str, float]:
    """Compute SNR, 50 Hz contamination, motion drift, and rest floor on one channel."""
    raw = np.asarray(raw_signal_uv, dtype=np.float64)
    lbl = np.asarray(labels, dtype=object)

    raw_fft = analyze_fft_and_50hz(raw, fs_hz=fs_hz)
    _, _, sos = design_emg_sos_filters(fs_hz=fs_hz)
    filt = sosfilt(sos, raw)

    # Skip first 0.25 s startup transient
    skip = int(round(0.25 * fs_hz))
    filt_s = filt[skip:]
    lbl_s = lbl[skip:]

    rest_mask = lbl_s == "Rest"
    active_mask = np.isin(lbl_s, ["Grasp", "Extension"])

    if not np.any(rest_mask) or not np.any(active_mask):
        raise ValueError(
            "Recording needs both 'Rest' and 'Grasp'/'Extension' labels. Record it with: "
            "tools.live_diagnostics --mode udp --cue Rest:5,Grasp:5,Extension:5"
        )

    rms_rest = float(np.sqrt(np.mean(filt_s[rest_mask] ** 2)))
    rms_active = float(np.sqrt(np.mean(filt_s[active_mask] ** 2)))
    p_rest = rms_rest**2
    p_active = rms_active**2

    snr_rms_db = float(20.0 * np.log10(max(rms_active, 1e-9) / max(rms_rest, 1e-9)))
    snr_excess_db = (
        float(10.0 * np.log10(max(p_active - p_rest, 1e-12) / max(p_rest, 1e-12)))
        if p_active > p_rest
        else -np.inf
    )

    return {
        "rest_rms_filt_uv": round(rms_rest, 2),
        "active_rms_filt_uv": round(rms_active, 2),
        "snr_rms_db": round(snr_rms_db, 2),
        "snr_excess_power_db": round(snr_excess_db, 2),
        "raw_50hz_ratio_pct": raw_fft["mains_50hz_ratio_pct"],
        "raw_50hz_peak_db": raw_fft["peak_50hz_db_above_floor"],
        "raw_motion_drift_pct": raw_fft["low_freq_drift_pct"],
    }


def compare_wet_vs_dry(
    df_wet: pd.DataFrame,
    df_dry: pd.DataFrame,
    fs_hz: float = 1000.0,
    out_dir: Path = ROOT / "results/electrode_comparison",
    is_synthetic_demo: bool = False,
) -> pd.DataFrame:
    """Compare Ag/AgCl wet vs. dry recordings across matching channels."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ch_cols = sorted(
        set(c for c in df_wet.columns if c.startswith("ch"))
        & set(c for c in df_dry.columns if c.startswith("ch"))
    )
    if not ch_cols:
        raise ValueError("No matching ch* columns found between wet and dry recordings.")

    rows = []
    for ch in ch_cols:
        m_wet = compute_electrode_channel_metrics(df_wet[ch].to_numpy(), df_wet["label"].to_numpy(), fs_hz)
        m_dry = compute_electrode_channel_metrics(df_dry[ch].to_numpy(), df_dry["label"].to_numpy(), fs_hz)
        rows.append(
            {
                "channel": ch,
                "wet_agcl_snr_db": m_wet["snr_rms_db"],
                "dry_snr_db": m_dry["snr_rms_db"],
                "delta_snr_dry_minus_wet_db": round(m_dry["snr_rms_db"] - m_wet["snr_rms_db"], 2),
                "wet_rest_rms_uv": m_wet["rest_rms_filt_uv"],
                "dry_rest_rms_uv": m_dry["rest_rms_filt_uv"],
                "wet_50hz_ratio_pct": m_wet["raw_50hz_ratio_pct"],
                "dry_50hz_ratio_pct": m_dry["raw_50hz_ratio_pct"],
                "wet_drift_pct": m_wet["raw_motion_drift_pct"],
                "dry_drift_pct": m_dry["raw_motion_drift_pct"],
                "data_source": "SYNTHETIC_DEMO_ONLY" if is_synthetic_demo else "REAL_HARDWARE",
            }
        )

    res_df = pd.DataFrame(rows)
    suffix = "_SYNTHETIC_DEMO" if is_synthetic_demo else ""
    res_df.to_csv(out_dir / f"electrode_snr_comparison{suffix}.csv", index=False)

    # Bar comparison figure
    x = np.arange(len(ch_cols))
    w = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    axes[0].bar(x - w / 2, res_df["wet_agcl_snr_db"], width=w, label="Ag/AgCl", color="#1f78b4")
    axes[0].bar(x + w / 2, res_df["dry_snr_db"], width=w, label="Điện cực khô", color="#e31a1c")
    axes[0].set_title("So sánh SNR sau lọc 20–450 Hz + Notch 50 Hz (dB)")
    axes[0].set_ylabel("SNR (dB)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ch_cols)
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)
    axes[0].legend()

    axes[1].bar(x - w / 2, res_df["wet_50hz_ratio_pct"], width=w, label="Ag/AgCl", color="#1f78b4")
    axes[1].bar(x + w / 2, res_df["dry_50hz_ratio_pct"], width=w, label="Điện cực khô", color="#e31a1c")
    axes[1].set_title("Tỷ lệ năng lượng nhiễu lưới 50 Hz thô (%)")
    axes[1].set_ylabel("Công suất 48–52 Hz / dải EMG (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ch_cols)
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)
    axes[1].legend()

    banner = " [DỮ LIỆU GIẢ LẬP KIỂM THỬ TOOL — KHÔNG PHẢI ĐO THẬT]" if is_synthetic_demo else ""
    fig.suptitle(f"Đối chiếu điện cực Ag/AgCl vs. điện cực khô{banner}", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_dir / f"electrode_snr_comparison{suffix}.png", dpi=160)
    plt.close(fig)
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Ag/AgCl vs. dry electrode SNR & 50 Hz noise.")
    parser.add_argument("--wet-csv", type=Path, default=None)
    parser.add_argument("--dry-csv", type=Path, default=None)
    parser.add_argument("--fs", type=float, default=1000.0)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/electrode_comparison")
    parser.add_argument(
        "--demo-synthetic",
        action="store_true",
        help="Run self-test with synthetic signals (explicitly tagged as synthetic demo).",
    )
    args = parser.parse_args()

    if args.demo_synthetic:
        df_wet = generate_synthetic_emg_recording(
            duration_sec=12.0, baseline_noise_uv=10.0, active_emg_uv=100.0, mains_50hz_uv=20.0, motion_drift_uv=5.0, seed=1
        )
        df_dry = generate_synthetic_emg_recording(
            duration_sec=12.0, baseline_noise_uv=18.0, active_emg_uv=95.0, mains_50hz_uv=65.0, motion_drift_uv=25.0, seed=2
        )
        res = compare_wet_vs_dry(df_wet, df_dry, fs_hz=args.fs, out_dir=args.out_dir, is_synthetic_demo=True)
    else:
        if args.wet_csv is None or args.dry_csv is None:
            raise SystemExit("Provide --wet-csv and --dry-csv (or pass --demo-synthetic to verify tool).")
        df_wet = pd.read_csv(args.wet_csv)
        df_dry = pd.read_csv(args.dry_csv)
        res = compare_wet_vs_dry(df_wet, df_dry, fs_hz=args.fs, out_dir=args.out_dir, is_synthetic_demo=False)

    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
