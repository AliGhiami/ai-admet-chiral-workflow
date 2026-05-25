#!/bin/bash
set -e

echo "=== Node 01: Resolve & Validate ==="
mkdir -p outputs

SMILES_COLUMN="${PARAM_SMILES_COLUMN:-smiles}"
NAME_COLUMN="${PARAM_NAME_COLUMN:-name}"

echo "Parameters: smiles_column='$SMILES_COLUMN', name_column='$NAME_COLUMN'"

python resolve_validate.py \
  --smiles_column "$SMILES_COLUMN" \
  --name_column "$NAME_COLUMN"

echo "=== Node 01 complete ==="
