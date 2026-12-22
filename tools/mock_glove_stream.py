"""Mock ESP32-S3 wireless UDP data streamer & synthetic recording generator.

Allows end-to-end verification of `tools/live_diagnostics.py` and
`tools/compare_electrodes_snr.py` BEFORE physical hardware is purchased.
Data source: synthetic 1000 Hz 4-channel sEMG (Rest / Grasp / Extension bursts + 50 Hz & white noise).

NOTE: Synthetic outputs are strictly for software pipeline verification, NEVER clinical/hardware evidence.
"""

from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_emg_recording(
    duration_sec: float = 12.0,
    fs_hz: int = 1000,
    n_channels: int = 4,
    baseline_noise_uv: float = 12.0,
    active_emg_uv: float = 95.0,
    mains_50hz_uv: float = 35.0,
    motion_drift_uv: float = 10.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic 1000 Hz sEMG recording (in uV) with Rest / Grasp / Extension blocks."""
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * fs_hz))
    t = np.arange(n_samples, dtype=np.float64) / float(fs_hz)

    # 3 equal blocks: Rest -> Grasp (flexors ch0,ch1 active) -> Extension (extensors ch2,ch3 active)
    b1 = n_samples // 3
    b2 = (2 * n_samples) // 3
    labels = np.array(["Rest"] * n_samples, dtype=object)
    labels[b1:b2] = "Grasp"
    labels[b2:] = "Extension"

    # Band-limited realistic EMG carrier (~60-220 Hz modulated noise)
    from scipy.signal import butter, filtfilt

    b_emg, a_emg = butter(4, [40.0, 250.0], btype="bandpass", fs=fs_hz)
    data = np.zeros((n_samples, n_channels), dtype=np.float64)

    for ch in range(n_channels):
        white = rng.normal(0.0, 1.0, size=n_samples)
        emg_carrier = filtfilt(b_emg, a_emg, white)
        emg_carrier /= max(np.std(emg_carrier), 1e-9)

        env = np.full(n_samples, baseline_noise_uv, dtype=np.float64)
        if ch < n_channels // 2:
            # Flexor channels
            env[b1:b2] = active_emg_uv
            env[b2:] = 0.25 * active_emg_uv  # mild physiological co-activation
        else:
            # Extensor channels
            env[b1:b2] = 0.20 * active_emg_uv
            env[b2:] = active_emg_uv

        mains = mains_50hz_uv * np.sqrt(2.0) * np.sin(2.0 * np.pi * 50.0 * t + 0.3 * ch)
        harm100 = 0.2 * mains_50hz_uv * np.sqrt(2.0) * np.sin(2.0 * np.pi * 100.0 * t)
        drift = motion_drift_uv * np.sqrt(2.0) * np.sin(2.0 * np.pi * 1.5 * t + ch)
        sensor_floor = rng.normal(0.0, baseline_noise_uv * 0.5, size=n_samples)

        data[:, ch] = env * emg_carrier + mains + harm100 + drift + sensor_floor

    cols = {"time_s": t, "label": labels}
    for ch in range(n_channels):
        cols[f"ch{ch}"] = data[:, ch]
    return pd.DataFrame(cols)


def stream_udp_packets(
    df: pd.DataFrame,
    host: str = "127.0.0.1",
    port: int = 5055,
    fs_hz: int = 1000,
    chunk_samples: int = 25,
    realtime: bool = True,
) -> int:
    """Stream 25-sample chunks (25 ms) over UDP JSON, the same packets as the ESP32-S3 firmware."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    ch_cols = [c for c in df.columns if c.startswith("ch")]
    n_sent = 0
    try:
        for start in range(0, len(df), chunk_samples):
            chunk = df.iloc[start : start + chunk_samples]
            if chunk.empty:
                break
            payload = {
                "type": "emg_chunk",
                "fs_hz": fs_hz,
                "ts_ms": int(round(float(chunk["time_s"].iloc[0]) * 1000.0)),
                "label": str(chunk["label"].iloc[0]) if "label" in chunk else "Unknown",
                "samples_uv": chunk[ch_cols].round(3).values.tolist(),
            }
            sock.sendto(json.dumps(payload).encode("utf-8"), (host, port))
            n_sent += 1
            if realtime:
                time.sleep(chunk_samples / float(fs_hz))
    finally:
        sock.close()
    return n_sent


def main() -> None:
    parser = argparse.ArgumentParser(description="Mock ESP32-S3 sEMG UDP streamer / CSV generator.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5055)
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--mains-50hz-uv", type=float, default=45.0)
    parser.add_argument("--noise-uv", type=float, default=12.0)
    parser.add_argument("--save-csv", type=Path, default=None, help="Optionally save synthetic CSV instead of/before streaming")
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--fast", action="store_true", help="Send UDP without real-time sleep")
    args = parser.parse_args()

    df = generate_synthetic_emg_recording(
        duration_sec=args.duration,
        mains_50hz_uv=args.mains_50hz_uv,
        baseline_noise_uv=args.noise_uv,
    )
    if args.save_csv:
        args.save_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.save_csv, index=False)
        print(f"Saved synthetic demo recording ({len(df)} samples) to {args.save_csv}")
    if not args.no_stream:
        n_pkt = stream_udp_packets(df, host=args.host, port=args.port, realtime=not args.fast)
        print(f"Streamed {n_pkt} UDP packets to {args.host}:{args.port}")


if __name__ == "__main__":
    main()
