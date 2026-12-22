"""Builds the firmware core with g++ and checks it, for both channel counts, against the Python training code."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.special import softmax

from research.cohort import ROOT, load_config
from research.features import extract_td_features, transform_features_for_ml
from research.preprocess import design_emg_sos_filters, filter_emg_causal, segment_windows

FW = ROOT / "firmware"
pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")


def _build(main: str, n_ch: int, out: Path) -> Path:
    sources = [p for p in sorted((FW / "src").glob("*.cpp")) if p.name != "main.cpp"]
    subprocess.run(
        ["g++", "-std=c++17", "-O1", "-g", "-fsanitize=address,undefined", "-Wall", "-Wextra", "-Werror",
         f"-DGLOVE_EMG_CHANNELS={n_ch}", f"-I{FW / 'include'}", *sources, FW / "sim_host" / main, "-o", out],
        check=True,
    )
    return out


def _header_values(n_ch: int, name: str) -> np.ndarray:
    text = (FW / f"include/lda_weights_{n_ch}ch.h").read_text(encoding="utf-8")
    body = re.search(rf"{name}[^=]*=\s*([^;]+);", text)[1]
    return np.array([float(v) for v in re.findall(r"-?\d+\.\d+(?:e-?\d+)?", body)])


@pytest.mark.parametrize("n_ch", [2, 4])
def test_firmware_core(n_ch: int, tmp_path: Path) -> None:
    exe = _build("test_firmware_core.cpp", n_ch, tmp_path / "core")
    subprocess.run([exe], check=True)


@pytest.mark.parametrize("n_ch", [2, 4])
def test_firmware_matches_python_training_code(n_ch: int, tmp_path: Path) -> None:
    threshold = load_config()["signal_processing"]["zc_ssc_threshold"]
    assert _header_values(n_ch, "kZcSscThresholdMv") == pytest.approx([threshold])

    # Synthetic EMG in mV: rest, then flexor, then extensor bursts, plus mains
    rng = np.random.default_rng(3)
    n = 6000
    amp = np.full((n_ch, n), 0.008)
    amp[: n_ch // 2, 2000:4000] = 0.08
    amp[n_ch // 2 :, 4000:] = 0.08
    x = amp * rng.normal(size=(n_ch, n)) + 0.02 * np.sin(2 * np.pi * 50 * np.arange(n) / 1000)

    _, _, sos = design_emg_sos_filters(fs_hz=1000.0)
    windows = segment_windows(filter_emg_causal(x, sos), window_samples=200, step_samples=50, skip_samples=0)
    feats = transform_features_for_ml(extract_td_features(windows, zc_ssc_threshold=threshold), log_amplitude=True)
    mean, std = feats.mean(axis=0), feats.std(axis=0)
    weights = _header_values(n_ch, "kLdaWeights").reshape(3, -1)
    probs = softmax((feats - mean) / std @ weights.T + _header_values(n_ch, "kLdaBias"), axis=1)
    assert len(set(probs.argmax(axis=1))) == 3  # the signal exercises all classes

    exe = _build("parity.cpp", n_ch, tmp_path / "parity")
    numbers = np.concatenate([mean, std, x.T.ravel()])
    out = subprocess.run([exe], input=" ".join(f"{v:.9g}" for v in numbers), capture_output=True, text=True, check=True)
    cpp = np.array([[float(v) for v in line.split()] for line in out.stdout.splitlines()])

    assert cpp.shape == (len(feats), n_ch * 5 + 4)
    amplitude = [i for i in range(n_ch * 5) if i % 5 < 3]
    counts = [i for i in range(n_ch * 5) if i % 5 >= 3]
    np.testing.assert_allclose(cpp[:, amplitude], feats[:, amplitude], atol=1e-3)
    np.testing.assert_allclose(cpp[:, counts], feats[:, counts], atol=1)  # float32 rounding at the deadband
    np.testing.assert_allclose(cpp[:, -4:-1], probs, atol=0.02)
    np.testing.assert_array_equal(cpp[:, -1], probs.argmax(axis=1))
