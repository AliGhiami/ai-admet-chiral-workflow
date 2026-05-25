#!/bin/bash
set -e

echo "=== Node 04: Visualize Results ==="
mkdir -p outputs

python generate_report.py

echo "=== Node 04 complete ==="
