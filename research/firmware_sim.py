"""Simulate the firmware decision chain on patients it was not trained on (impaired arm, recordings >= 2).

Chain: population LDA + normalization from the patient's recording 1 -> 0.55 confidence gate -> debounce.
Each trial joins the Rest segment to the Extension segment of the same recording, so it measures the
algorithm delay only: NOT the servo, and NOT a real rest-to-open movement (PhysioMio has none).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from research.channel_ablation import _fit_lda, _group_recordings_by_patient, _zscore_fit, extract_channel_matrix
from research.cohort import load_config
from research.features import extract_td_features, transform_features_for_ml
from research.preprocess import get_channel_subset_indices, preprocess_all_recordings

MIN_CONFIDENCE = 0.55  # kMinIntentConfidence in firmware/include/config.h
RAW_CH4_INDEX = {"ch2": [1, 2], "ch4": [0, 1, 2, 3]}  # columns 3, 15 inside raw_ch4 = columns 2, 3, 15, 16


def debounce(raw: np.ndarray, required: int = 2) -> np.ndarray:
    """Same rule as IntentDebouncer in firmware/src/intent_classifier.cpp."""
    stable, candidate, count, out = 0, 0, 0, []
    for r in raw:
        if r == stable:
            candidate, count = r, 0
        else:
            leaving_extension = stable == 2 and count > 0
            count = count + 1 if r == candidate or leaving_extension else 1
            candidate = r
            if count >= required:
                stable, count = r, 0
        out.append(stable)
    return np.array(out)


def _continuous(windows: np.ndarray) -> np.ndarray:
    """(n, ch, 200) windows with a 50-sample hop -> (ch, time)."""
    return np.concatenate([windows[:-1, :, :50].transpose(1, 0, 2).reshape(windows.shape[1], -1), windows[-1]], axis=1)


def simulate(records: list[dict], config: dict, ch_name: str, test_arm: str = "impaired_arm") -> pd.DataFrame:
    """Always trains on the impaired arms of OTHER patients, like the weights in the firmware."""
    threshold = float(config["signal_processing"]["zc_ssc_threshold"])
    subset = get_channel_subset_indices(config)
    by_p = _group_recordings_by_patient(records, "impaired_arm")
    feats = {p: [extract_channel_matrix(r, ch_name, subset) for r in recs] for p, recs in by_p.items()}
    z = {p: [(x - _zscore_fit(x)[0]) / _zscore_fit(x)[1] for x in xs] for p, xs in feats.items()}
    rng = np.random.default_rng(int(config["evaluation"]["random_seed"]))
    rows = []
    for pid, recs in _group_recordings_by_patient(records, test_arm).items():
        if len(recs) < 2:
            continue
        others = [q for q in by_p if q != pid]
        clf = _fit_lda(
            np.concatenate([x for q in others for x in z[q]]), np.concatenate([r["y"] for q in others for r in by_p[q]])
        )
        mu, sd = _zscore_fit(extract_channel_matrix(recs[0], ch_name, subset))
        for rec in recs[1:]:
            raw = rec["raw_ch4"][:, RAW_CH4_INDEX[ch_name]].astype(np.float64)
            rest = _continuous(raw[rec["y"] == 0])[:, -1000:]
            x = np.concatenate([rest, _continuous(raw[rec["y"] == 2])[:, :2000]], axis=1)
            onset = rest.shape[1]
            ends = np.arange(200 + int(rng.integers(0, 50)), x.shape[1] + 1, 50)
            windows = np.stack([x[:, e - 200 : e] for e in ends])
            f = transform_features_for_ml(extract_td_features(windows, zc_ssc_threshold=threshold))
            probs = clf.predict_proba((f - mu) / sd)
            intent = debounce(np.where(probs.max(axis=1) >= MIN_CONFIDENCE, probs.argmax(axis=1), 0))
            hits = ends[(ends > onset) & (intent == 2)]
            delay = float(hits[0] - onset) if len(hits) and hits[0] - onset <= 1000 else np.nan
            rows.append(
                {
                    "channel_config": ch_name,
                    "patient_id": pid,
                    "delay_ms": delay,
                    "rest_time_assisting_pct": 100.0 * float(np.mean(intent[ends <= onset] == 2)),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    config = load_config()
    records = preprocess_all_recordings(config)
    summary = []
    for ch_name in ("ch2", "ch4"):
        d = simulate(records, config, ch_name)
        summary.append(
            {
                "channel_config": ch_name,
                "n_trials": len(d),
                "n_patients": d["patient_id"].nunique(),
                "delay_ms_median": round(d["delay_ms"].median(), 0),
                "delay_ms_p90": round(d["delay_ms"].quantile(0.9), 0),
                "not_detected_within_1s_pct": round(100.0 * d["delay_ms"].isna().mean(), 1),
                "rest_time_assisting_pct": round(d["rest_time_assisting_pct"].mean(), 1),
            }
        )
    df = pd.DataFrame(summary)
    df.to_csv(Path(config["output"]["results_dir"]) / "firmware_simulation.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
