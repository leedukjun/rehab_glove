"""Unit & integration tests verifying offline DSP, features, CI, zero-leakage splits, and diagnostic tools."""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research import channel_ablation, preprocess
from research.channel_ablation import CHANNEL_ORDER
from research.cohort import build_cohort_table, get_cohort_subsets, load_config
from research.features import (
    compute_recording_coactivation,
    extract_td_features,
    transform_features_for_ml,
)
from research.firmware_sim import debounce
from research.preprocess import (
    design_emg_sos_filters,
    filter_emg_causal,
    resample_2048_to_1000,
    segment_windows,
)
from tools.compare_electrodes_snr import compute_electrode_channel_metrics
from tools.live_diagnostics import (
    analyze_fft_and_50hz,
    current_cue,
    load_recording,
    parse_cues,
    record_udp,
    run_diagnostics_report,
)
from tools.mock_glove_stream import generate_synthetic_emg_recording, stream_udp_packets


def test_resample_2048_to_1000_preserves_frequency_and_length() -> None:
    fs_orig = 2048
    dur_s = 2.0
    t = np.arange(int(fs_orig * dur_s)) / fs_orig
    sig = np.sin(2.0 * np.pi * 120.0 * t)[None, :]  # (1, 4096)
    res = resample_2048_to_1000(sig)
    assert res.shape == (1, 2000)
    # Dominant FFT peak at 1000 Hz must stay at 120 Hz
    freqs = np.fft.rfftfreq(res.shape[1], d=1.0 / 1000.0)
    mag = np.abs(np.fft.rfft(res[0]))
    peak_hz = freqs[int(np.argmax(mag))]
    assert abs(peak_hz - 120.0) <= 1.0


def test_causal_emg_filter_rejects_50hz_and_dc_passes_120hz() -> None:
    _, _, sos = design_emg_sos_filters(fs_hz=1000.0)
    t = np.arange(2000) / 1000.0
    x_dc = 5.0 + np.sin(2.0 * np.pi * 0.5 * t)
    x_50 = np.sin(2.0 * np.pi * 50.0 * t)
    x_120 = np.sin(2.0 * np.pi * 120.0 * t)

    y_dc = filter_emg_causal(x_dc[None, :], sos)[0, 500:]
    y_50 = filter_emg_causal(x_50[None, :], sos)[0, 500:]
    y_120 = filter_emg_causal(x_120[None, :], sos)[0, 500:]

    assert np.sqrt(np.mean(y_dc**2)) < 0.01
    assert np.sqrt(np.mean(y_50**2)) < 0.02
    assert 0.65 < np.sqrt(np.mean(y_120**2)) < 0.75


def test_sliding_windows_and_td_features_accuracy() -> None:
    t = np.arange(1000) / 1000.0
    sig = (0.1 * np.sin(2.0 * np.pi * 100.0 * t))[None, :]  # 1 ch, 1000 samples
    wins = segment_windows(sig, window_samples=200, step_samples=50, skip_samples=250)
    # Remaining 750 samples -> (750 - 200) // 50 + 1 = 12 windows
    assert wins.shape == (12, 1, 200)

    feats = extract_td_features(wins, zc_ssc_threshold=0.0)
    assert feats.shape == (12, 1, 5)
    # RMS of 0.1*sin is ~0.0707; ZC of 100 Hz over 0.2s is ~40
    assert np.allclose(feats[:, 0, 1], 0.1 / np.sqrt(2.0), atol=0.003)
    assert np.all((feats[:, 0, 3] >= 36) & (feats[:, 0, 3] <= 44))

    ml_mat = transform_features_for_ml(feats, log_amplitude=True)
    assert ml_mat.shape == (12, 5)
    assert np.all(np.isfinite(ml_mat))


def test_coactivation_index_monotonicity_and_bounds() -> None:
    # 60 windows: 20 Rest, 20 Grasp, 20 Extension; 4 channels (0,1=flex, 2,3=ext)
    labels = np.array([0] * 20 + [1] * 20 + [2] * 20)

    # Healthy pattern: clean Extension (low flex, high ext)
    rms_healthy = np.zeros((60, 4))
    rms_healthy[:20, :] = 0.01
    rms_healthy[20:40, :2] = 0.12
    rms_healthy[20:40, 2:] = 0.02
    rms_healthy[40:, :2] = 0.02
    rms_healthy[40:, 2:] = 0.12

    # Spastic/co-activated pattern: during Extension, flexors fire almost as strongly as extensors
    rms_spastic = rms_healthy.copy()
    rms_spastic[40:, :2] = 0.10

    ci_h = compute_recording_coactivation(rms_healthy, labels, [0, 1], [2, 3])
    ci_s = compute_recording_coactivation(rms_spastic, labels, [0, 1], [2, 3])

    assert 0.0 <= ci_h["ci_fw_extension"] <= 1.0
    assert 0.0 <= ci_s["ci_fw_extension"] <= 1.0
    assert ci_s["ci_fw_extension"] > ci_h["ci_fw_extension"] + 0.4
    assert ci_s["antagonist_ratio_extension"] > ci_h["antagonist_ratio_extension"] + 0.25


def test_fft_50hz_detector_and_electrode_snr_ordering() -> None:
    df_clean = generate_synthetic_emg_recording(
        duration_sec=9.0, baseline_noise_uv=10.0, active_emg_uv=100.0, mains_50hz_uv=2.0, seed=10
    )
    df_noisy = generate_synthetic_emg_recording(
        duration_sec=9.0, baseline_noise_uv=22.0, active_emg_uv=90.0, mains_50hz_uv=80.0, seed=11
    )

    fft_clean = analyze_fft_and_50hz(df_clean["ch0"].to_numpy(), fs_hz=1000.0)
    fft_noisy = analyze_fft_and_50hz(df_noisy["ch0"].to_numpy(), fs_hz=1000.0)
    assert fft_clean["status"] == "PASS"
    assert fft_noisy["status"] == "FAIL_HEAVY_50HZ"
    assert fft_noisy["mains_50hz_ratio_pct"] > fft_clean["mains_50hz_ratio_pct"] + 20.0

    m_clean = compute_electrode_channel_metrics(df_clean["ch0"].to_numpy(), df_clean["label"].to_numpy())
    m_noisy = compute_electrode_channel_metrics(df_noisy["ch0"].to_numpy(), df_noisy["label"].to_numpy())
    assert m_clean["snr_rms_db"] > m_noisy["snr_rms_db"] + 3.0


def _tagged_records(n_patients: int = 4, n_recs: int = 3) -> tuple[list[dict], dict[int, tuple[int, int]]]:
    """Recording k has 6 * 2**k windows, so the size of a training set tells exactly what is in it."""
    rng = np.random.default_rng(0)
    records, contents = [], {}
    for k in range(n_patients * n_recs):
        pid, rec_idx = k // n_recs + 1, k % n_recs + 1
        y = np.repeat([0, 1, 2], 2 * 2**k)
        records.append(
            {
                "patient_id": pid,
                "arm_type": "impaired_arm",
                "days_after_stroke": float(rec_idx),
                "recording_index": rec_idx,
                "y": y,
                "feats_16": rng.uniform(1.0, 2.0, size=(len(y), 16, 5)) + y[:, None, None],
            }
        )
        contents[k] = (pid, rec_idx)
    return records, contents


def _decode(n_windows: int, contents: dict[int, tuple[int, int]]) -> set[tuple[int, int]]:
    assert n_windows % 6 == 0
    return {rec for k, rec in contents.items() if (n_windows // 6) >> k & 1}


def test_loso_never_trains_on_the_tested_recordings(monkeypatch: pytest.MonkeyPatch) -> None:
    records, contents = _tagged_records()
    everyone = set(contents.values())
    trained_on: list[set[tuple[int, int]]] = []
    fit = channel_ablation._fit_lda

    def spy(x: np.ndarray, y: np.ndarray):
        trained_on.append(_decode(len(y), contents))
        return fit(x, y)

    monkeypatch.setattr(channel_ablation, "_fit_lda", spy)
    monkeypatch.setattr(channel_ablation, "CHANNEL_ORDER", ("ch2",))
    cohorts = {"all": [1, 2, 3, 4]}
    channel_ablation.run_ablation_for_arm(records, cohorts, "impaired_arm", load_config())
    expected = []
    for pid in range(1, 5):
        others = {rec for rec in everyone if rec[0] != pid}
        # zero-shot, population model for calibration, Cal-1, Cal-2
        expected += [others, others, {(pid, 1)}, {(pid, 1), (pid, 2)}]
    assert trained_on == expected


def test_simulated_debounce_follows_the_firmware_rule() -> None:
    # Same sequence as testDebounce() in firmware/sim_host/test_firmware_core.cpp
    assert debounce(np.array([2, 2, 1, 2, 1, 0, 1, 2])).tolist() == [0, 2, 2, 2, 2, 0, 0, 0]


def test_cache_is_recomputed_when_config_changes() -> None:
    cfg = load_config()
    before = json.loads(json.dumps(preprocess._cache_fingerprint(cfg)))  # as stored in the key file
    assert preprocess._cache_fingerprint(cfg) == before
    cfg["signal_processing"]["zc_ssc_threshold"] += 0.001
    assert preprocess._cache_fingerprint(cfg) != before


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _send_later(port: int, packets: list[bytes]) -> threading.Thread:
    def run() -> None:
        time.sleep(0.2)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            for p in packets:
                s.sendto(p, ("127.0.0.1", port))

    thread = threading.Thread(target=run)
    thread.start()
    return thread


def test_udp_recording_reports_lost_samples_and_keeps_telemetry(tmp_path: Path) -> None:
    def chunk(ts_ms: int) -> bytes:
        return json.dumps(
            {"type": "emg_chunk", "fs_hz": 1000, "ts_ms": ts_ms, "samples_uv": [[ts_ms + i, 0] for i in range(25)]}
        ).encode()

    telemetry = json.dumps({"type": "telemetry", "ts_ms": 60, "f_target_n": 1.5, "cal_status": 2, "cal_cue": 0})
    # 40 chunks, the one at 500 ms never arrives, two arrive swapped, plus packets that are not ours
    times = [t for t in range(0, 1000, 25) if t != 500]
    times[3], times[4] = times[4], times[3]
    port = _free_udp_port()
    sender = _send_later(port, [b"junk", b"[1]", telemetry.encode(), *map(chunk, times)])
    path = tmp_path / "packets.jsonl"
    record_udp(path, port=port, duration_sec=0.5, timeout_sec=5.0)
    sender.join()

    emg, tele = load_recording(path)
    assert tele["f_target_n"].tolist() == [1.5]
    assert len(emg) == 975
    np.testing.assert_allclose(emg["time_s"] * 1000.0, emg["ch0"])  # back in order, gap kept
    summary = run_diagnostics_report(emg, out_dir=tmp_path, tag="t")
    assert summary["lost_samples_pct"] == 2.5
    with pytest.raises(FileExistsError):
        record_udp(path, port=port)


def test_udp_recording_does_not_hang(tmp_path: Path) -> None:
    """Telemetry-only streams used to block forever."""
    port = _free_udp_port()
    path = tmp_path / "p.jsonl"
    start = time.monotonic()
    with pytest.raises(RuntimeError):
        record_udp(path, port=port, timeout_sec=0.3)
    assert time.monotonic() - start < 2.0
    assert not path.exists()


def test_mock_stream_uses_the_recorder_format(tmp_path: Path) -> None:
    port = _free_udp_port()
    df = generate_synthetic_emg_recording(duration_sec=0.75)  # label changes fall on packet borders

    def send() -> None:
        time.sleep(0.2)
        stream_udp_packets(df, port=port, realtime=True)

    sender = threading.Thread(target=send)
    sender.start()
    record_udp(tmp_path / "p.jsonl", port=port, duration_sec=1.2)
    sender.join()
    emg, _ = load_recording(tmp_path / "p.jsonl")
    np.testing.assert_allclose(emg["ch0"], df["ch0"], atol=1e-3)
    assert emg["label"].tolist() == df["label"].tolist()


def test_cues_label_the_recording() -> None:
    cues = parse_cues("Rest:5,Extension:3")
    assert current_cue(cues, 0.5) == (0, "Transition")
    assert current_cue(cues, 4.9) == (0, "Rest")
    assert current_cue(cues, 5.1) == (1, "Transition")
    assert current_cue(cues, 6.5) == (1, "Extension")
    assert current_cue(cues, 99.0) == (1, "Extension")
    with pytest.raises(ValueError):
        parse_cues("Open:5")

    # Transition windows must not count as muscle activity
    df = generate_synthetic_emg_recording(duration_sec=9.0)
    clean = compute_electrode_channel_metrics(df["ch0"].to_numpy(), df["label"].to_numpy())
    labels = df["label"].to_numpy().copy()
    labels[2500:3000] = "Transition"
    marked = compute_electrode_channel_metrics(df["ch0"].to_numpy(), labels)
    assert marked["active_rms_filt_uv"] == clean["active_rms_filt_uv"]


def test_cnn_validation_split_is_by_patient() -> None:
    models_cnn = pytest.importorskip("research.models_cnn_tflite")
    pids = np.repeat(np.arange(20), 50)
    val = models_cnn._patient_val_mask(pids, seed=1)
    assert set(pids[val]).isdisjoint(pids[~val])
    assert len(set(pids[val])) == 2


def test_cohort_proxy_groups_and_no_single_rec_in_cross_rec_ablation() -> None:
    cfg = load_config()
    cohort_df = build_cohort_table(cfg)
    subsets = get_cohort_subsets(cohort_df)

    assert len(subsets["all_48"]) == 48
    assert len(subsets["fma_ext_1"]) == 10
    assert len(subsets["fma_hand_30_80"]) > 10
    assert set(subsets["fma_ext_1"]).issubset(set(subsets["all_48"]))
    assert set(subsets["fma_hand_30_80"]).issubset(set(subsets["all_48"]))

    # If ablation output exists, verify single-recording patients are strictly excluded
    ablation_pat_path = Path(cfg["output"]["results_dir"]) / "ablation_per_patient.csv"
    if ablation_pat_path.exists():
        ab = pd.read_csv(ablation_pat_path)
        single_h = set(cohort_df.loc[cohort_df["n_healthy_recs"] < 2, "patient_id"])
        single_i = set(cohort_df.loc[cohort_df["n_impaired_recs"] < 2, "patient_id"])
        eval_h = set(ab.loc[ab["arm_type"] == "healthy_arm", "patient_id"])
        eval_i = set(ab.loc[ab["arm_type"] == "impaired_arm", "patient_id"])
        assert eval_h.isdisjoint(single_h)
        assert eval_i.isdisjoint(single_i)
        assert set(ab["channel_config"].unique()) == set(CHANNEL_ORDER)


def test_tflite_int8_artifacts_size_and_inference() -> None:
    """Verify exported TFLite Micro int8 flatbuffers are < 50 KB and run real int8 inference."""
    cfg = load_config()
    res_dir = Path(cfg["output"]["results_dir"])
    p4 = res_dir / "tiny_emg_1dcnn_ch4_int8.tflite"
    p2 = res_dir / "tiny_emg_1dcnn_ch2_int8.tflite"
    if not (p4.exists() and p2.exists()):
        pytest.skip("TFLite artifacts not yet generated")

    import warnings
    import tensorflow as tf
    from research.models_cnn_tflite import predict_tflite_int8

    for path, n_ch in ((p4, 4), (p2, 2)):
        raw = path.read_bytes()
        size_kb = len(raw) / 1024.0
        assert size_kb < 50.0, f"{path.name} is {size_kb:.2f} KB (>= 50 KB limit)"

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            interp = tf.lite.Interpreter(model_content=raw)
            interp.allocate_tensors()
            in_det = interp.get_input_details()[0]
            out_det = interp.get_output_details()[0]
            assert in_det["dtype"] == np.int8
            assert out_det["dtype"] == np.int8
            assert list(in_det["shape"]) == [1, 200, n_ch]
            assert list(out_det["shape"]) == [1, 3]

        dummy = np.random.default_rng(0).normal(0.0, 1.0, size=(5, 200, n_ch)).astype(np.float32)
        preds = predict_tflite_int8(raw, dummy)
        assert preds.shape == (5,)
        assert np.all((preds >= 0) & (preds <= 2))

