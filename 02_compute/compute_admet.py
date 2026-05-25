#!/usr/bin/env python3
"""
Node 02 — Compute ADMET

Runs ADMET-AI predictions using the ADMETModel Python API (not the CLI),
which gives direct access to the DrugBank reference set for percentile scoring.

Outputs raw_predictions.csv with:
  - All 49 ADMET properties per molecule
  - DrugBank percentile columns (e.g. hERG_drugbank_percentile)
  - Original name column preserved
"""

import argparse
import os
import sys

import pandas as pd
from scipy.stats import percentileofscore
from admet_ai import ADMETModel
from admet_utils import (
    _create_atc_reference_mapping,
    _filter_drugbank_by_reference,
    _ORDER,
    _NON_NEGATIVE_IDS,
)


def main():
    parser = argparse.ArgumentParser(description="Run ADMET-AI predictions.")
    parser.add_argument("--smiles_column", default="smiles")
    parser.add_argument("--atc_code", default="all")
    args = parser.parse_args()

    # --- Load input ---
    input_path = "./inputs/standardized_molecules.csv"
    if not os.path.exists(input_path):
        print("ERROR: standardized_molecules.csv not found in inputs/", flush=True)
        sys.exit(1)

    df = pd.read_csv(input_path)
    if args.smiles_column not in df.columns:
        print(f"ERROR: Column '{args.smiles_column}' not found in input.", flush=True)
        sys.exit(1)

    smiles_list = df[args.smiles_column].tolist()
    names_list = df["name"].tolist() if "name" in df.columns else [""] * len(df)
    print(f"Running ADMET-AI on {len(smiles_list)} molecules...", flush=True)

    # --- Run predictions ---
    model = ADMETModel()

    # Optionally set ATC reference filter on the model
    if args.atc_code and args.atc_code.strip().lower() != "all":
        try:
            model.atc_code = args.atc_code.strip().lower()
        except Exception:
            pass

    preds = model.predict(smiles=smiles_list)
    print(f"Predictions complete: {len(preds)} molecules × {len(preds.columns)} properties.", flush=True)

    # --- Compute DrugBank percentiles ---
    ref_df = None
    if getattr(model, "drugbank", None) is not None:
        ref_map = _create_atc_reference_mapping(model.drugbank)
        ref_df = _filter_drugbank_by_reference(args.atc_code, model.drugbank, ref_map)
        print(
            f"Computing DrugBank percentiles against {len(ref_df):,} reference molecules "
            f"(ATC filter: '{args.atc_code}').",
            flush=True,
        )

    if ref_df is not None:
        for prop_id in _ORDER:
            if prop_id not in preds.columns or prop_id not in ref_df.columns:
                continue
            ref_values = ref_df[prop_id].dropna().tolist()
            if not ref_values:
                continue
            percentiles = []
            for val in preds[prop_id]:
                if pd.isna(val):
                    percentiles.append(None)
                    continue
                # Clamp non-negative properties
                if prop_id in _NON_NEGATIVE_IDS and float(val) < 0:
                    val = 0.0
                percentiles.append(round(percentileofscore(ref_values, float(val)), 1))
            preds[f"{prop_id}_drugbank_percentile"] = percentiles
    else:
        print("WARNING: DrugBank reference not available — percentiles will not be computed.", flush=True)

    # --- Add name column and save ---
    preds.insert(0, "name", names_list)
    preds.to_csv("./outputs/raw_predictions.csv", index=True, index_label="smiles")

    print(f"Saved raw_predictions.csv: {len(preds)} rows, {len(preds.columns)} columns.", flush=True)


if __name__ == "__main__":
    main()
