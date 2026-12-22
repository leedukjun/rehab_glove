"""Cohort extraction and transparent FMA hand-proxy stratification for PhysioMio.

IMPORTANT SCIENTIFIC NOTE:
PhysioMio does NOT provide total clinical FMA-UE (0-66) scores.
Instead, each impaired recording contains per-movement FMA item scores (0, 1, or 2)
for 15 hand/wrist/forearm movements (excluding Rest), yielding a maximum sum of 30 points.
All stratification in this module explicitly labels these metrics as
'FMA hand proxy (15 movements, max 30 pts)' and NEVER as FMA-UE (0-66).
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class PatientCohortRecord:
    patient_id: int
    age_in_years: int
    gender: str
    impaired_arm: str
    dominant_arm: str
    days_after_stroke_first: float
    n_healthy_recs: int
    n_impaired_recs: int
    n_impaired_days: int
    # Proxy FMA from 15 hand movements in first impaired recording (max 30 pts)
    fma_hand_proxy_sum: int
    fma_hand_proxy_max: int
    fma_hand_proxy_pct: float
    fma_mass_extension: int
    fma_mass_flexion: int
    # Group flags
    is_fma_ext_1: bool
    is_fma_hand_moderate_30_80: bool
    has_cross_rec_healthy: bool
    has_cross_rec_impaired: bool
    has_cal2_impaired: bool
    # First two recordings on the same day: electrodes most likely not re-donned in between
    healthy_rec1_rec2_same_day: bool
    impaired_rec1_rec2_same_day: bool


def load_config(config_path: str | Path = ROOT / "configs/default.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    for section, key in (
        ("dataset", "physiomio_root"),
        ("dataset", "metadata_csv"),
        ("output", "cache_dir"),
        ("output", "results_dir"),
    ):
        config[section][key] = str((ROOT / config[section][key]).resolve())
    return config


def _rec1_rec2_same_day(rows: list[dict[str, str]]) -> bool:
    return len(rows) >= 2 and float(rows[0]["days_after_stroke"]) == float(
        rows[1]["days_after_stroke"]
    )


def build_cohort_table(config: dict[str, Any]) -> pd.DataFrame:
    """Build per-patient cohort metadata with transparent FMA hand-proxy metrics."""
    data_root = Path(config["dataset"]["physiomio_root"])
    meta_csv = Path(config["dataset"]["metadata_csv"])
    mod_min = float(config["cohort"]["moderate_pct_min"])
    mod_max = float(config["cohort"]["moderate_pct_max"])

    with open(meta_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_patient: dict[int, dict[str, list[dict[str, str]]]] = {}
    for row in rows:
        pid = int(row["patient"].replace("patient", ""))
        by_patient.setdefault(pid, {"healthy_arm": [], "impaired_arm": []})
        by_patient[pid][row["arm_type"]].append(row)

    records: list[PatientCohortRecord] = []
    for pid in sorted(by_patient):
        h_rows = sorted(
            by_patient[pid]["healthy_arm"],
            key=lambda r: (float(r["days_after_stroke"]), int(r["recording_index"])),
        )
        i_rows = sorted(
            by_patient[pid]["impaired_arm"],
            key=lambda r: (float(r["days_after_stroke"]), int(r["recording_index"])),
        )
        if not i_rows:
            continue

        first_imp = i_rows[0]
        pq_path = data_root / first_imp["file_path"]
        table = pq.read_table(pq_path, columns=["movement_type", "fma"])
        mv = np.asarray(table["movement_type"].to_pylist())
        fma_vals = table["fma"].to_pylist()

        # First occurrence per movement type
        per_move_fma: dict[str, int | None] = {}
        for move_name in dict.fromkeys(mv.tolist()):
            idx = int(np.where(mv == move_name)[0][0])
            val = fma_vals[idx]
            per_move_fma[move_name] = None if val is None else int(val)

        scored_items = [
            v for k, v in per_move_fma.items() if k != "Rest" and v is not None
        ]
        fma_sum = int(sum(scored_items))
        fma_max = int(2 * len(scored_items))
        fma_pct = (100.0 * fma_sum / fma_max) if fma_max > 0 else 0.0
        fma_ext = int(per_move_fma.get("MassExtension") or 0)
        fma_flex = int(per_move_fma.get("MassFlexion") or 0)
        n_imp_days = len({float(r["days_after_stroke"]) for r in i_rows})

        records.append(
            PatientCohortRecord(
                patient_id=pid,
                age_in_years=int(float(first_imp["age_in_years"])),
                gender=first_imp["gender"],
                impaired_arm=first_imp["impaired_arm"],
                dominant_arm=first_imp["dominant_arm"],
                days_after_stroke_first=float(first_imp["days_after_stroke"]),
                n_healthy_recs=len(h_rows),
                n_impaired_recs=len(i_rows),
                n_impaired_days=n_imp_days,
                fma_hand_proxy_sum=fma_sum,
                fma_hand_proxy_max=fma_max,
                fma_hand_proxy_pct=round(fma_pct, 2),
                fma_mass_extension=fma_ext,
                fma_mass_flexion=fma_flex,
                is_fma_ext_1=(fma_ext == 1),
                is_fma_hand_moderate_30_80=(mod_min <= fma_pct <= mod_max),
                has_cross_rec_healthy=(len(h_rows) >= 2),
                has_cross_rec_impaired=(len(i_rows) >= 2),
                has_cal2_impaired=(len(i_rows) >= 3),
                healthy_rec1_rec2_same_day=_rec1_rec2_same_day(h_rows),
                impaired_rec1_rec2_same_day=_rec1_rec2_same_day(i_rows),
            )
        )

    return pd.DataFrame([asdict(r) for r in records])


def get_cohort_subsets(cohort_df: pd.DataFrame) -> dict[str, list[int]]:
    """Return the three explicitly separated cohort groups requested for reporting."""
    return {
        "fma_ext_1": sorted(
            cohort_df.loc[cohort_df["is_fma_ext_1"], "patient_id"].astype(int).tolist()
        ),
        "fma_hand_30_80": sorted(
            cohort_df.loc[cohort_df["is_fma_hand_moderate_30_80"], "patient_id"]
            .astype(int)
            .tolist()
        ),
        "all_48": sorted(cohort_df["patient_id"].astype(int).tolist()),
    }


def summarize_cohort(cohort_df: pd.DataFrame) -> dict[str, Any]:
    """Produce structured cohort statistics with explicit proxy notes."""
    subsets = get_cohort_subsets(cohort_df)
    summary: dict[str, Any] = {
        "proxy_disclaimer": (
            "PhysioMio khong co tong diem FMA-UE (0-66). Cac chi so FMA trong bao cao nay "
            "la proxy tu 15 dong tac ban tay/co tay (diem 0-2 moi dong tac, toi da 30 diem) "
            "lay tu luot do tay liet dau tien."
        ),
        "total_patients": int(len(cohort_df)),
        "fma_mass_extension_counts": {
            str(k): int(v)
            for k, v in cohort_df["fma_mass_extension"].value_counts().sort_index().items()
        },
        "groups": {},
    }
    for name, pids in subsets.items():
        sub = cohort_df[cohort_df["patient_id"].isin(pids)]
        summary["groups"][name] = {
            "n_patients": int(len(sub)),
            "patient_ids": pids,
            "fma_hand_proxy_pct_median": float(round(sub["fma_hand_proxy_pct"].median(), 1)),
            "fma_hand_proxy_pct_min": float(round(sub["fma_hand_proxy_pct"].min(), 1)),
            "fma_hand_proxy_pct_max": float(round(sub["fma_hand_proxy_pct"].max(), 1)),
            "total_healthy_recs": int(sub["n_healthy_recs"].sum()),
            "total_impaired_recs": int(sub["n_impaired_recs"].sum()),
            "n_healthy_ge2_recs": int(sub["has_cross_rec_healthy"].sum()),
            "n_healthy_only1_rec_excluded_cal": int((~sub["has_cross_rec_healthy"]).sum()),
            "n_impaired_ge2_recs": int(sub["has_cross_rec_impaired"].sum()),
            "n_impaired_only1_rec_excluded_cal": int((~sub["has_cross_rec_impaired"]).sum()),
            "n_impaired_ge3_recs_for_cal2": int(sub["has_cal2_impaired"].sum()),
            "n_healthy_rec1_rec2_same_day": int(sub["healthy_rec1_rec2_same_day"].sum()),
            "n_impaired_rec1_rec2_same_day": int(sub["impaired_rec1_rec2_same_day"].sum()),
        }
    return summary


def save_cohort_artifacts(
    cohort_df: pd.DataFrame, results_dir: str | Path
) -> tuple[Path, Path]:
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "cohort_summary.csv"
    json_path = out_dir / "cohort_summary.json"
    cohort_df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summarize_cohort(cohort_df), f, indent=2, ensure_ascii=False)
    return csv_path, json_path


if __name__ == "__main__":
    cfg = load_config()
    df = build_cohort_table(cfg)
    csv_p, json_p = save_cohort_artifacts(df, cfg["output"]["results_dir"])
    print(f"Saved cohort summary to {csv_p} and {json_p}")
    print(json.dumps(summarize_cohort(df), indent=2, ensure_ascii=False))
