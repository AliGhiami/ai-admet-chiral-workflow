#!/usr/bin/env python3
"""
Node 04 — Generate Report

Reads filtered_candidates.csv and analysis_summary.json, then produces a
self-contained HTML report with:
  - Summary cards (candidate count, MPO scores, filter preset)
  - Per-molecule tables organized by ADMET category
  - Green / yellow / red color coding using the same thresholds as admet_utils._classify_property
  - DrugBank percentile column (when available from Node 02)
  - No server or external dependencies — open directly in any browser
"""

import json
import os
import sys

import pandas as pd
from admet_utils import _classify_property, _ORDER, _META_BY_ID

COLOR_MAP = {"good": "#c8e6c9", "okay": "#fff9c4", "bad": "#ffcdd2"}
CATEGORIES = ["Physicochemical", "Absorption", "Distribution", "Metabolism", "Excretion", "Toxicity"]


def _cell_style(cls: str | None, align: str = "left") -> str:
    bg = f"background:{COLOR_MAP[cls]};" if cls in COLOR_MAP else ""
    return f"border:1px solid #d1d5db;padding:7px 10px;text-align:{align};{bg}"


def build_summary_html(summary: dict) -> str:
    top_n = summary.get("top_n_returned", "—")
    preset = summary.get("filter_preset", "—")
    scores = summary.get("mpo_score_range", {})
    best = scores.get("best", "—")
    mean = scores.get("mean", "—")
    initial = summary.get("initial_count", "—")
    after_filter = summary.get("after_filter_count", "—")

    def chip(label, value):
        return (
            f"<div class='chip'>"
            f"<div class='chip-label'>{label}</div>"
            f"<div class='chip-value'>{value}</div>"
            f"</div>"
        )

    return (
        chip("Input molecules", initial)
        + chip("After safety filter", after_filter)
        + chip("Returned (top N)", top_n)
        + chip("Filter preset", preset)
        + chip("Best MPO score", best)
        + chip("Mean MPO score", mean)
    )


def build_molecule_html(row: pd.Series) -> str:
    name = row.get("name", "") or "—"
    mpo = row.get("mpo_score", "")
    mpo_str = f"{float(mpo):.3f}" if pd.notna(mpo) and mpo != "" else "—"

    html = (
        f"<div class='mol-card'>"
        f"<div class='mol-header'>"
        f"<span class='mol-name'>{name}</span>"
        f"<span class='mol-mpo'>MPO Score: {mpo_str}</span>"
        f"</div>"
    )

    for category in CATEGORIES:
        props_in_category = [p for p in _ORDER if _META_BY_ID.get(p, {}).get("category") == category]
        available = [p for p in props_in_category if p in row.index]
        if not available:
            continue

        html += (
            f"<div class='category-label'>{category}</div>"
            f"<table>"
            f"<thead><tr>"
            f"<th style='{_cell_style(None)}'>Property</th>"
            f"<th style='{_cell_style(None, 'right')}'>Value</th>"
            f"<th style='{_cell_style(None)}'>Units</th>"
            f"<th style='{_cell_style(None, 'right')}'>DrugBank %ile</th>"
            f"</tr></thead><tbody>"
        )

        for prop_id in available:
            meta = _META_BY_ID[prop_id]
            value = row.get(prop_id)
            pct_col = f"{prop_id}_drugbank_percentile"
            pct = row.get(pct_col, None)

            cls = None
            val_str = ""
            if pd.notna(value):
                cls = _classify_property(prop_id, float(value))
                val_str = f"{float(value):.3f}"

            pct_str = f"{float(pct):.1f}%" if pct is not None and pd.notna(pct) else "—"

            html += (
                f"<tr>"
                f"<td style='{_cell_style(cls)}'>{meta.get('display_name', prop_id)}</td>"
                f"<td style='{_cell_style(cls, 'right')}'>{val_str}</td>"
                f"<td style='{_cell_style(cls)}'>{meta.get('units', '')}</td>"
                f"<td style='{_cell_style(None, 'right')}'>{pct_str}</td>"
                f"</tr>"
            )

        html += "</tbody></table>"

    html += "</div>"
    return html


def main():
    candidates_path = "./inputs/filtered_candidates.csv"
    summary_path = "./inputs/analysis_summary.json"

    if not os.path.exists(candidates_path):
        print("ERROR: filtered_candidates.csv not found in inputs/", flush=True)
        sys.exit(1)

    df = pd.read_csv(candidates_path)
    print(f"Building report for {len(df)} candidates...", flush=True)

    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)

    # --- HTML skeleton ---
    css = """
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: system-ui, -apple-system, sans-serif; background: #f3f4f6; color: #111827; }
    .container { max-width: 1100px; margin: 0 auto; padding: 24px; }
    .header { background: linear-gradient(120deg, #0f172a, #1e293b); color: white;
              border-radius: 12px; padding: 22px 28px; margin-bottom: 24px; }
    .header h1 { font-size: 1.5rem; margin-bottom: 4px; }
    .header p { color: #94a3b8; font-size: 0.875rem; }
    .chips { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 28px; }
    .chip { background: white; border-radius: 10px; padding: 12px 18px;
            box-shadow: 0 1px 4px rgba(0,0,0,0.08); min-width: 120px; }
    .chip-label { font-size: 0.7rem; color: #6b7280; text-transform: uppercase;
                  letter-spacing: 0.05em; margin-bottom: 3px; }
    .chip-value { font-size: 1.25rem; font-weight: 700; color: #0f172a; }
    .legend { display: flex; gap: 16px; margin-bottom: 24px; font-size: 0.8rem; }
    .legend-item { display: flex; align-items: center; gap: 6px; }
    .legend-dot { width: 14px; height: 14px; border-radius: 3px; }
    .mol-card { background: white; border-radius: 10px; margin-bottom: 28px;
                box-shadow: 0 1px 6px rgba(0,0,0,0.07); overflow: hidden; }
    .mol-header { display: flex; justify-content: space-between; align-items: center;
                  background: #1e293b; color: white; padding: 12px 18px; }
    .mol-name { font-size: 1.05rem; font-weight: 600; }
    .mol-mpo { font-size: 0.85rem; color: #94a3b8; }
    .category-label { background: #f8fafc; color: #374151; font-size: 0.78rem;
                      font-weight: 600; text-transform: uppercase; letter-spacing: 0.07em;
                      padding: 8px 12px; border-top: 1px solid #e5e7eb; }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    th { background: #f9fafb; font-weight: 600; font-size: 0.78rem; color: #374151; }
    """

    summary_html = build_summary_html(summary)
    molecules_html = "".join(build_molecule_html(row) for _, row in df.iterrows())

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AI-ADMET Report</title>
  <style>{css}</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>AI-ADMET Screening Report</h1>
    <p>ADMET property predictions · Chemprop neural networks · DrugBank percentile scoring</p>
  </div>
  <div class="chips">{summary_html}</div>
  <div class="legend">
    <span style="font-size:0.8rem;color:#6b7280;margin-right:4px;">Color key:</span>
    <div class="legend-item"><div class="legend-dot" style="background:#c8e6c9;"></div>Good</div>
    <div class="legend-item"><div class="legend-dot" style="background:#fff9c4;"></div>Okay</div>
    <div class="legend-item"><div class="legend-dot" style="background:#ffcdd2;"></div>Bad</div>
  </div>
  {molecules_html}
</div>
</body>
</html>"""

    with open("./outputs/report.html", "w", encoding="utf-8") as f:
        f.write(html)

    print(f"report.html written ({len(html):,} characters).", flush=True)


if __name__ == "__main__":
    main()
