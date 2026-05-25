#!/bin/bash
set -e

echo "=== Node 02: Compute ADMET ==="
mkdir -p outputs

SMILES_COLUMN="${PARAM_SMILES_COLUMN:-smiles}"
ATC_CODE="${PARAM_ATC_CODE:-all}"

echo "Parameters: smiles_column='$SMILES_COLUMN', atc_code='$ATC_CODE'"

python compute_admet.py \
  --smiles_column "$SMILES_COLUMN" \
  --atc_code "$ATC_CODE"

echo "=== Node 02 complete ==="
