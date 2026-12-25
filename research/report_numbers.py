"""Numbers quoted in the Word report (sections 6 and 8) that no other results file holds.

Writes results/report_numbers.txt. Run after channel_ablation and models_ml: it reads their per-patient CSVs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from research.channel_ablation import (
    _bootstrap_ci,
    _fit_lda,
    _group_recordings_by_patient,
    _zscore_fit,
    extract_channel_matrix,
)
from research.cohort import load_config
from research.firmware_sim import simulate
from research.preprocess import get_channel_subset_indices, preprocess_all_recordings

ZERO_SHOT, FIRMWARE = "zero_shot_eval_rec2plus", "patient_norm_eval_rec2plus"


def confusion(records: list[dict], config: dict, ch_name: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Firmware setup, impaired arm.

    Returns % of windows (row = real class, column = predicted: Rest, Grasp, Extension) and the accuracy of each
    test recording, marked by whether it was made on the same day as the calibration recording.
    """
    subset = get_channel_subset_indices(config)
    by_p = _group_recordings_by_patient(records, "impaired_arm")
    x = {p: [extract_channel_matrix(r, ch_name, subset) for r in recs] for p, recs in by_p.items()}
    z = {p: [(m - _zscore_fit(m)[0]) / _zscore_fit(m)[1] for m in ms] for p, ms in x.items()}
    per_patient, by_day = [], []
    for pid, recs in by_p.items():
        if len(recs) < 2:
            continue
        others = [q for q in by_p if q != pid]
        clf = _fit_lda(
            np.concatenate([m for q in others for m in z[q]]), np.concatenate([r["y"] for q in others for r in by_p[q]])
        )
        mu, sd = _zscore_fit(x[pid][0])
        per_rec = []
        for m, rec in zip(x[pid][1:], recs[1:]):
            pred = clf.predict((m - mu) / sd)
            per_rec.append([[np.mean(pred[rec["y"] == i] == j) for j in range(3)] for i in range(3)])
            same_day = rec["days_after_stroke"] == recs[0]["days_after_stroke"]
            by_day.append({"patient_id": pid, "same_day": same_day, "accuracy": np.trace(per_rec[-1]) / 3})
        per_patient.append(np.mean(per_rec, axis=0))
    return 100.0 * np.mean(per_patient, axis=0), pd.DataFrame(by_day)


def paired(a: pd.Series, b: pd.Series) -> str:
    """Mean of a - b over the same patients, with a bootstrap 95% CI."""
    d = 100.0 * (a - b).to_numpy() if max(a.max(), b.max()) <= 1.0 else (a - b).to_numpy()
    assert not np.isnan(d).any(), "patients do not match"
    lo, hi = _bootstrap_ci(d)
    return f"{d.mean():+.1f} [{lo:+.1f}; {hi:+.1f}] (n={len(d)})"


def main() -> None:
    config = load_config()
    results = Path(config["output"]["results_dir"])
    records = preprocess_all_recordings(config)
    ablation = pd.read_csv(results / "ablation_per_patient.csv").set_index(
        ["arm_type", "protocol", "channel_config", "patient_id"]
    ).sort_index()
    ml = pd.read_csv(results / "ml_benchmark_per_patient.csv").set_index(
        ["channel_config", "model", "protocol", "patient_id"]
    ).sort_index()
    out = []
    for ch in ("ch2", "ch4"):
        lda, svm = ml.loc[(ch, "LDA", FIRMWARE)], ml.loc[(ch, "LinearSVM", FIRMWARE)]
        acc = lda["balanced_accuracy"] * (100.0 if lda["balanced_accuracy"].max() <= 1.0 else 1.0)
        cm, by_day = confusion(records, config, ch)
        # one value per patient and day type, then only patients who have both
        day = by_day.groupby(["patient_id", "same_day"])["accuracy"].mean().unstack()
        both = day.dropna()
        assert abs(np.trace(cm) / 3 - acc.mean()) < 0.05, "confusion table disagrees with models_ml"
        zero_shot = ablation["balanced_accuracy"].loc["impaired_arm", ZERO_SHOT]
        healthy = simulate(records, config, ch, test_arm="healthy_arm")
        out += [
            f"== {ch} ==",
            "Confusion, impaired arm, firmware setup (% of windows):",
            pd.DataFrame(cm.round(1), ["Rest", "Grasp", "Extension"], ["->Rest", "->Grasp", "->Extension"]).to_string(),
            f"LDA per patient: min {acc.min():.0f}, max {acc.max():.0f}, below 60%: {(acc < 60).sum()} of {len(acc)}",
            (f"Same day as calibration: {100 * day[True].mean():.1f}% ({day[True].count()} people), other day: "
            f"{100 * day[False].mean():.1f}% ({day[False].count()} people, {(~by_day['same_day']).sum()} of {len(by_day)} "
            f"recordings)"),
            f"Other day - same day, same people: {paired(both[False], both[True])}",
            f"{ch} - ch64, LDA zero-shot, impaired: {paired(zero_shot[ch], zero_shot['ch64'])}",
            f"LinearSVM - LDA, balanced accuracy: {paired(svm['balanced_accuracy'], lda['balanced_accuracy'])}",
            f"LinearSVM - LDA, Extension recall: {paired(svm['extension_recall'], lda['extension_recall'])}",
            (f"Firmware simulation on HEALTHY arms ({healthy['patient_id'].nunique()} people): Extension detected within "
            f"1 s {100 * healthy['delay_ms'].notna().mean():.0f}%, assisting at rest "
            f"{healthy['rest_time_assisting_pct'].mean():.1f}% of the time"),
            "",
        ]
    text = "\n".join(out)
    (results / "report_numbers.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
