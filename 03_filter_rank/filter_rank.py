#!/usr/bin/env python3
"""
Node 03 — Filter & Rank

Two-stage process:
  1. Hard safety filters — remove molecules that fail toxicity thresholds
     (thresholds defined in FILTER_PRESETS below, using the same calibration
     as admet_utils._classify_property so both stages agree on what is "safe")
  2. MPO scoring — rank survivors by a weighted composite score that rewards
     desirable properties and penalizes risky ones, then return top N

Outputs:
  filtered_candidates.csv — top N ranked molecules with mpo_score column
  analysis_summary.json   — filter statistics and scoring parameters
"""

import argparse
import json
import os
import sys

import pandas as pd
from admet_utils import _classify_property

# ---------------------------------------------------------------------------
# Safety filter presets
# Each entry: property_id → (operator, threshold)
# ---------------------------------------------------------------------------
FILTER_PRESETS = {
    "safe": {
        "hERG":    ("<", 0.5),
        "DILI":    ("<", 0.5),
        "AMES":    ("<", 0.5),
        "ClinTox": ("<", 0.3),
    },
    "strict": {
        "hERG":    ("<", 0.3),
        "DILI":    ("<", 0.3),
        "AMES":    ("<", 0.3),
        "ClinTox": ("<", 0.2),
        "Carcinogens_Lagunin": ("<", 0.5),
    },
    "none": {},
}

# ---------------------------------------------------------------------------
# MPO weights
# Positive: higher value is better
# Negative: lower value is better (penalty for risk)
# ---------------------------------------------------------------------------
MPO_WEIGHTS = {
    "BBB_Martins":     1.0,
    "Bioavailability_Ma": 1.0,
    "HIA_Hou":         1.0,
    "QED":             1.0,
    "Lipinski":        0.5,
    "Caco2_Wang":      0.5,
    "hERG":           -1.0,
    "DILI":           -1.0,
    "AMES":           -1.0,
    "ClinTox":        -1.0,
}

# Map classification label to a 0–1 quality score
_QUALITY = {"good": 1.0, "okay": 0.5, "bad": 0.0}


def compute_mpo_score(row: pd.Series) -> float:
    """Compute a weighted MPO score using property classifications from admet_utils."""
    score = 0.0
    for prop, weight in MPO_WEIGHTS.items():
        if prop in row and pd.notna(row[prop]):
            cls = _classify_property(prop, float(row[prop]))
            quality = _QUALITY.get(cls, 0.5)
            score += weight * quality
    return round(score, 4)


def apply_filter(df: pd.DataFrame, prop: str, op: str, threshold: float) -> tuple[pd.DataFrame, int]:
    """Apply a single threshold filter, returning filtered df and count removed."""
    if prop not in df.columns:
        print(f"  WARNING: '{prop}' not found in predictions — filter skipped.", flush=True)
        return df, 0
    before = len(df)
    ops = {
        "<":  lambda s, t: s < t,
        "<=": lambda s, t: s <= t,
        ">":  lambda s, t: s > t,
        ">=": lambda s, t: s >= t,
    }
    mask = ops[op](df[prop], threshold) | df[prop].isna()
    filtered = df[mask]
    return filtered, before - len(filtered)


def main():
    parser = argparse.ArgumentParser(description="Filter and rank ADMET candidates.")
    parser.add_argument("--top_n", type=int, default=20)
    parser.add_argument("--filter_preset", default="safe")
    args = parser.parse_args()

    # --- Load input ---
    input_path = "./inputs/raw_predictions.csv"
    if not os.path.exists(input_path):
        print("ERROR: raw_predictions.csv not found in inputs/", flush=True)
        sys.exit(1)

    df = pd.read_csv(input_path)
    initial_count = len(df)
    print(f"Loaded {initial_count} candidates.", flush=True)

    # --- Apply safety filters ---
    filters = FILTER_PRESETS.get(args.filter_preset, FILTER_PRESETS["safe"])
    if not filters:
        print("No filters applied (preset: 'none').", flush=True)

    filter_stats = {}
    for prop, (op, threshold) in filters.items():
        df, removed = apply_filter(df, prop, op, threshold)
        filter_stats[prop] = {"op": op, "threshold": threshold, "removed": removed}
        print(f"  Filter {prop} {op} {threshold}: removed {removed}, {len(df)} remaining.", flush=True)

    filtered_count = len(df)
    if filtered_count == 0:
        print("WARNING: All candidates were filtered out. Try 'none' or 'safe' preset.", flush=True)

    # --- MPO scoring & ranking ---
    df = df.copy()
    df["mpo_score"] = df.apply(compute_mpo_score, axis=1)
    df = df.sort_values("mpo_score", ascending=False).head(args.top_n).reset_index(drop=True)

    # --- Save outputs ---
    df.to_csv("./outputs/filtered_candidates.csv", index=False)

    summary = {
        "initial_count": initial_count,
        "after_filter_count": filtered_count,
        "top_n_returned": len(df),
        "filter_preset": args.filter_preset,
        "filters_applied": filter_stats,
        "mpo_weights": MPO_WEIGHTS,
        "top_candidates": df["name"].tolist() if "name" in df.columns else [],
        "mpo_score_range": {
            "best": round(df["mpo_score"].max(), 4) if len(df) else None,
            "worst": round(df["mpo_score"].min(), 4) if len(df) else None,
            "mean": round(df["mpo_score"].mean(), 4) if len(df) else None,
        },
    }
    with open("./outputs/analysis_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"Ranking complete: {len(df)} candidates returned "
        f"(best MPO: {summary['mpo_score_range']['best']}, "
        f"mean MPO: {summary['mpo_score_range']['mean']}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
