"""Wireless glove recorder (UDP) + FFT 50 Hz analyzer.

Matches DOCX Section 3.1 ("Kiểm tra tín hiệu thô không dây"):
  - Records raw sEMG and control telemetry over Wi-Fi UDP, or reads CSV/mock data.
  - Reports samples lost on the way (gap in the glove's own millisecond counter).
  - Plots raw vs. digitally filtered (20-450 Hz + 50 Hz notch) time-domain waveforms.
  - Plots FFT Power Spectral Density (0-500 Hz) with explicit 50 Hz / 100 Hz / 150 Hz markers.
  - Quantifies 50 Hz mains interference ratio and flags PASS / WARN / FAIL automatically.
"""

from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import sosfilt, welch

from research.cohort import ROOT
from research.preprocess import design_emg_sos_filters
from tools.mock_glove_stream import generate_synthetic_emg_recording


def analyze_fft_and_50hz(
    signal_uv: np.ndarray,
    fs_hz: float = 1000.0,
) -> dict[str, Any]:
    """Compute Welch PSD and quantify 50 Hz mains contamination on a 1D EMG channel."""
    x = np.asarray(signal_uv, dtype=np.float64)
    x = x - np.mean(x)
    nperseg = min(len(x), int(fs_hz))
    freqs, psd = welch(x, fs=fs_hz, nperseg=nperseg)

    band_emg = (freqs >= 20.0) & (freqs <= 450.0)
    band_50 = (freqs >= 48.0) & (freqs <= 52.0)
    band_local = ((freqs >= 35.0) & (freqs <= 45.0)) | ((freqs >= 55.0) & (freqs <= 65.0))
    band_drift = (freqs >= 0.5) & (freqs < 20.0)

    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    p_emg = float(np.sum(psd[band_emg]) * df)
    p_50 = float(np.sum(psd[band_50]) * df)
    p_drift = float(np.sum(psd[band_drift]) * df)

    mains_ratio_pct = 100.0 * p_50 / max(p_emg, 1e-12)
    drift_ratio_pct = 100.0 * p_drift / max(p_emg + p_drift, 1e-12)

    peak_50 = float(np.max(psd[band_50])) if np.any(band_50) else 1e-12
    floor_local = float(np.median(psd[band_local])) if np.any(band_local) else 1e-12
    peak_50_db_above_floor = float(10.0 * np.log10(max(peak_50, 1e-12) / max(floor_local, 1e-12)))

    if mains_ratio_pct < 5.0 and peak_50_db_above_floor < 10.0:
        status = "PASS"
    elif mains_ratio_pct < 20.0:
        status = "WARN_NEEDS_NOTCH"
    else:
        status = "FAIL_HEAVY_50HZ"

    return {
        "freqs": freqs,
        "psd": psd,
        "rms_uv": float(np.sqrt(np.mean(x * x))),
        "emg_band_power_uv2": p_emg,
        "mains_50hz_power_uv2": p_50,
        "mains_50hz_ratio_pct": round(mains_ratio_pct, 2),
        "peak_50hz_db_above_floor": round(peak_50_db_above_floor, 2),
        "low_freq_drift_pct": round(drift_ratio_pct, 2),
        "status": status,
    }


TRANSITION_SEC = 1.0  # reaction time after each cue: labelled "Transition", ignored by the SNR tool
CUE_TEXT = {"Rest": "THẢ LỎNG", "Grasp": "NẮM TAY", "Extension": "MỞ TAY"}
INTENTS = ("Rest", "Grasp", "Extension")  # ai_state / cal_cue codes of the firmware


def parse_cues(text: str) -> list[tuple[str, float]]:
    """"Rest:5,Grasp:5" -> [("Rest", 5.0), ("Grasp", 5.0)]"""
    cues = [(name, float(sec)) for name, sec in (item.split(":") for item in text.split(","))]
    unknown = {name for name, _ in cues} - set(INTENTS)
    if unknown:
        raise ValueError(f"Unknown cue {sorted(unknown)}, use {INTENTS}")
    return cues


def current_cue(cues: list[tuple[str, float]], elapsed_sec: float) -> tuple[int, str]:
    """Index of the cue on screen, and the label for the samples arriving now."""
    i, start = 0, 0.0
    while i < len(cues) - 1 and elapsed_sec >= start + cues[i][1]:
        start += cues[i][1]
        i += 1
    return i, cues[i][0] if elapsed_sec >= start + TRANSITION_SEC else "Transition"


def record_udp(
    out_path: Path,
    port: int = 5055,
    duration_sec: float = 6.0,
    timeout_sec: float = 5.0,
    cues: list[tuple[str, float]] | None = None,
    commands: list[str] | None = None,
    glove: tuple[str, int] = ("192.168.4.1", 5056),
) -> None:
    """Append every glove packet to a JSON-lines file as it arrives, so a crash loses nothing.

    Refuses to overwrite an existing recording. Stops `duration_sec` after the first packet, or after
    `timeout_sec` if none arrives.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        open(out_path, "x", encoding="utf-8") as f,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock,
    ):
        sock.bind(("0.0.0.0", port))
        for command in commands or []:
            sock.sendto(command.encode(), glove)
        start = None
        deadline = time.monotonic() + timeout_sec
        shown_cue = shown_cal = None
        while (left := deadline - time.monotonic()) > 0:
            sock.settimeout(left)
            try:
                pkt = json.loads(sock.recv(65535))
                kind = pkt["type"]
            except socket.timeout:
                break
            except (ValueError, KeyError, TypeError):
                continue  # not a glove packet
            now = time.monotonic()
            if start is None:
                start, deadline = now, now + duration_sec
            if cues:
                i, pkt["label"] = current_cue(cues, now - start)
                if i != shown_cue:
                    shown_cue = i
                    print(f">>> {CUE_TEXT[cues[i][0]]} ({cues[i][1]:g} s)", flush=True)
            if kind == "telemetry":
                cal = (pkt.get("cal_status"), pkt.get("cal_cue"))
                if cal != shown_cal:
                    shown_cal = cal
                    print(">>> HIỆU CHUẨN: " + {
                        0: "chưa làm", 1: CUE_TEXT[INTENTS[cal[1] or 0]], 2: "xong", 3: "HỎNG, kiểm tra điện cực rồi làm lại",
                    }.get(cal[0], "?"), flush=True)
            f.write(json.dumps(pkt) + "\n")
            f.flush()
    if start is None:
        out_path.unlink()  # empty file created above
        raise RuntimeError(f"No glove packets received on UDP port {port}")


def load_recording(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a JSON-lines recording into (raw EMG samples in µV, telemetry rows)."""
    with open(path, encoding="utf-8") as f:
        packets = [json.loads(line) for line in f]
    # UDP may reorder packets
    packets.sort(key=lambda p: p["ts_ms"])
    chunks = [p for p in packets if p["type"] == "emg_chunk"]
    telemetry = pd.DataFrame([p for p in packets if p["type"] == "telemetry"]).drop(columns="type", errors="ignore")
    if not chunks:
        return pd.DataFrame(), telemetry
    samples = np.concatenate([np.asarray(p["samples_uv"], dtype=np.float64) for p in chunks])
    time_s = np.concatenate(
        [(p["ts_ms"] - chunks[0]["ts_ms"]) / 1000.0 + np.arange(len(p["samples_uv"])) / p["fs_hz"] for p in chunks]
    )
    labels = np.repeat([p.get("label", "Unknown") for p in chunks], [len(p["samples_uv"]) for p in chunks])
    emg = pd.DataFrame({"time_s": time_s, "label": labels})
    for ch in range(samples.shape[1]):
        emg[f"ch{ch}"] = samples[:, ch]
    return emg, telemetry


def run_diagnostics_report(
    df: pd.DataFrame,
    fs_hz: float = 1000.0,
    out_dir: Path = ROOT / "results/diagnostics",
    tag: str = "session",
) -> dict[str, Any]:
    """Run raw vs. filtered time-domain + FFT 50 Hz diagnostics and save PNG + JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ch_cols = [c for c in df.columns if c.startswith("ch")]
    if not ch_cols:
        raise ValueError("Input DataFrame must have columns named ch0, ch1, ...")

    _, _, sos_combined = design_emg_sos_filters(fs_hz=fs_hz)
    t = df["time_s"].to_numpy() if "time_s" in df else np.arange(len(df)) / fs_hz

    n_expected = int(round((t[-1] - t[0]) * fs_hz)) + 1
    summary: dict[str, Any] = {
        "tag": tag,
        "fs_hz": fs_hz,
        "n_samples": len(df),
        "lost_samples_pct": round(100.0 * max(0, n_expected - len(df)) / n_expected, 2),
        "channels": {},
    }

    n_ch = len(ch_cols)
    fig, axes = plt.subplots(n_ch, 2, figsize=(14, 3.0 * n_ch), squeeze=False)

    for i, col in enumerate(ch_cols):
        raw = df[col].to_numpy(dtype=np.float64)
        filt = sosfilt(sos_combined, raw)

        raw_stats = analyze_fft_and_50hz(raw, fs_hz=fs_hz)
        filt_stats = analyze_fft_and_50hz(filt[int(0.25 * fs_hz) :], fs_hz=fs_hz)

        summary["channels"][col] = {
            "raw_rms_uv": round(raw_stats["rms_uv"], 2),
            "raw_50hz_ratio_pct": raw_stats["mains_50hz_ratio_pct"],
            "raw_50hz_peak_db": raw_stats["peak_50hz_db_above_floor"],
            "raw_drift_pct": raw_stats["low_freq_drift_pct"],
            "raw_status": raw_stats["status"],
            "filtered_rms_uv": round(filt_stats["rms_uv"], 2),
            "filtered_50hz_ratio_pct": filt_stats["mains_50hz_ratio_pct"],
            "filtered_status": filt_stats["status"],
        }

        # Left panel: Raw vs Filtered waveform
        ax_t = axes[i, 0]
        ax_t.plot(t, raw, color="#999999", alpha=0.55, linewidth=0.7, label="Thô (raw)")
        ax_t.plot(t, filt, color="#1f78b4", linewidth=0.9, label="Lọc 20-450 Hz + Notch 50 Hz")
        ax_t.set_title(
            f"{col} — Thời gian | Raw 50Hz={raw_stats['mains_50hz_ratio_pct']:.1f}% [{raw_stats['status']}]",
            fontsize=9.5,
        )
        ax_t.set_ylabel("Biên độ (µV)")
        ax_t.grid(True, linestyle=":", alpha=0.5)
        if i == 0:
            ax_t.legend(loc="upper right", fontsize=8)

        # Right panel: Welch PSD / FFT spectrum
        ax_f = axes[i, 1]
        ax_f.semilogy(
            raw_stats["freqs"],
            np.maximum(raw_stats["psd"], 1e-6),
            color="#e31a1c",
            alpha=0.75,
            linewidth=1.0,
            label="Phổ thô",
        )
        ax_f.semilogy(
            filt_stats["freqs"],
            np.maximum(filt_stats["psd"], 1e-6),
            color="#1f78b4",
            linewidth=1.1,
            label="Phổ sau lọc",
        )
        for harm in (50, 100, 150):
            ax_f.axvline(harm, color="orange", linestyle="--", linewidth=0.8, alpha=0.7)
        ax_f.set_xlim(0, min(500, fs_hz / 2.0))
        ax_f.set_title(
            f"{col} — Phổ PSD/FFT | Sau lọc 50Hz={filt_stats['mains_50hz_ratio_pct']:.2f}% [{filt_stats['status']}]",
            fontsize=9.5,
        )
        ax_f.set_ylabel("PSD (µV²/Hz)")
        ax_f.grid(True, linestyle=":", alpha=0.5)
        if i == 0:
            ax_f.legend(loc="upper right", fontsize=8)

    axes[-1, 0].set_xlabel("Thời gian (s)")
    axes[-1, 1].set_xlabel("Tần số (Hz)")
    fig.suptitle(f"Chẩn đoán tín hiệu sEMG & kiểm tra nhiễu lưới 50 Hz ({tag})", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    png_path = out_dir / f"diagnostics_{tag}.png"
    json_path = out_dir / f"diagnostics_{tag}.json"
    csv_path = out_dir / f"recording_{tag}.csv"
    plt.savefig(png_path, dpi=160)
    plt.close(fig)
    df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    summary["figure_path"] = str(png_path)
    summary["json_path"] = str(json_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="sEMG live/offline diagnostics & 50 Hz FFT checker.")
    parser.add_argument("--mode", choices=["udp", "csv", "mock"], default="mock")
    parser.add_argument("--port", type=int, default=5055)
    parser.add_argument("--cue", type=parse_cues, default=None,
                        help='udp: show cues and label the data, e.g. "Rest:5,Grasp:5,Extension:5" (sets the duration)')
    parser.add_argument("--send", action="append", default=[], metavar="CMD",
                        help='udp: command sent to the glove first, e.g. --send "FMAX 6" --send CAL')
    parser.add_argument("--input-csv", type=Path, default=None)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--fs", type=float, default=1000.0)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/diagnostics")
    parser.add_argument("--tag", default="mock_demo")
    args = parser.parse_args()

    if args.mode == "udp":
        packets = args.out_dir / f"packets_{args.tag}.jsonl"
        if packets.exists():
            raise SystemExit(f"{packets} already exists: choose another --tag")
        duration = sum(sec for _, sec in args.cue) if args.cue else args.duration
        record_udp(packets, port=args.port, duration_sec=duration, cues=args.cue, commands=args.send)
        df, telemetry = load_recording(packets)
        if not telemetry.empty:
            telemetry.to_csv(args.out_dir / f"telemetry_{args.tag}.csv", index=False)
        if df.empty:
            raise SystemExit(f"Only telemetry received, no raw EMG. Saved in {args.out_dir}")
    elif args.mode == "csv":
        if args.input_csv is None:
            raise SystemExit("--input-csv is required in csv mode")
        df = pd.read_csv(args.input_csv)
    else:
        df = generate_synthetic_emg_recording(duration_sec=args.duration, mains_50hz_uv=50.0)

    res = run_diagnostics_report(df, fs_hz=args.fs, out_dir=args.out_dir, tag=args.tag)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if res["lost_samples_pct"] > 1.0:
        print(f"CẢNH BÁO: mất {res['lost_samples_pct']}% mẫu EMG, không dùng bản ghi này để đánh giá.")


if __name__ == "__main__":
    main()
