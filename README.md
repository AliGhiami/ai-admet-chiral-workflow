# AI-ADMET Chiral Workflow

A modular drug discovery pipeline for predicting ADMET (Absorption, Distribution, Metabolism, Excretion, and Toxicity) properties of molecules, built for the [Silva](https://github.com/chiral-data/silva) platform.

**HuggingFace Space (interactive UI):** https://huggingface.co/spaces/AliGhiami/admet  
**Author:** Ali Ghiami — Computational Chemist

---

## Attribution

This workflow uses [ADMET-AI](https://github.com/swansonk14/admet_ai), a machine learning ADMET prediction platform developed by Kyle Swanson and co-workers ([paper](https://academic.oup.com/bioinformatics/article/40/7/btae416/7698030), [blog post](https://portal.valencelabs.com/blogs/post/admet-ai-a-machine-learning-admet-platform-for-evaluation-of-large-scale-QPEa0j5OTYYHTaA)). All ADMET predictions in this workflow are generated using their models and reference datasets.

---

## What this workflow does

Takes a CSV of molecule names and/or SMILES strings and produces:
- `filtered_candidates.csv` — top N drug candidates ranked by MPO score
- `report.html` — a self-contained, color-coded HTML report organized by ADMET category

Key differentiators from other ADMET pipelines:
- **DrugBank percentile scoring** — each predicted value is contextualized against approved drugs
- **ATC-code subsetting** — compare against a specific therapeutic class (e.g. CNS drugs, cardiovascular agents)
- **Name resolution** — accepts drug names (resolved via PubChem) in addition to SMILES
- **Calibrated thresholds** — good/okay/bad classification encodes established pharmaceutical chemistry criteria

---

## Pipeline Architecture

```
input_files/molecules.csv
        │
        ▼
01_resolve_validate/        Resolve names via PubChem · Validate & canonicalize SMILES (RDKit)
        │ standardized_molecules.csv
        ▼
02_compute/                 ADMETModel Python API · 49 properties · DrugBank percentiles
        │ raw_predictions.csv
        ▼
03_filter_rank/             Safety filters (hERG, DILI, AMES, ClinTox) · MPO scoring · Top N
        │ filtered_candidates.csv + analysis_summary.json
        ▼
04_visualize/               Color-coded HTML report by ADMET category
        │
        ▼
report.html
```

Each node is an independent execution unit. Silva wires each node's `outputs/` directory into the next node's `inputs/` directory.

---

## Inputs

Place your input file at `input_files/molecules.csv`. The CSV must have at least one of:

| Column | Description |
|--------|-------------|
| `smiles` | SMILES string for the molecule |
| `name`   | Drug or compound name (resolved via PubChem if SMILES is absent) |

Both columns can be present simultaneously. A sample file with 10 well-known drugs is included.

---

## Parameters

| Parameter | Default | Node | Description |
|-----------|---------|------|-------------|
| `PARAM_SMILES_COLUMN` | `smiles` | 01, 02 | Column name for SMILES |
| `PARAM_NAME_COLUMN` | `name` | 01 | Column name for molecule names |
| `PARAM_ATC_CODE` | `all` | 02 | ATC category for DrugBank reference (e.g. `cardiovascular agents`) |
| `PARAM_TOP_N` | `20` | 03 | Number of top candidates to return |
| `PARAM_FILTER_PRESET` | `safe` | 03 | Safety preset: `safe`, `strict`, or `none` |

**Filter presets:**
- `safe` — hERG < 0.5, DILI < 0.5, AMES < 0.5, ClinTox < 0.3
- `strict` — tighter thresholds + carcinogenicity filter
- `none` — no filtering, rank all molecules

---

## Shared Core Module

`admet_utils.py` is the canonical source of truth for property definitions and classification thresholds. It is shared between this Silva workflow and the HuggingFace interactive app — both import from the same file so that scientific logic stays in sync.

The file is baked into the Docker image at `/opt/admet/admet_utils.py`. When you update thresholds or add new properties:
1. Edit `admet_utils.py` at the repo root
2. Rebuild the Docker image: `docker build -t admet-pipeline:latest .`
3. Update the copy in the HuggingFace space

---

## Running

### Prerequisites
- [Docker](https://www.docker.com/)
- [Silva](https://github.com/chiral-data/silva)

### Steps

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/ai-admet-chiral-workflow
cd ai-admet-chiral-workflow

# 2. Build the Docker image
docker build -t admet-pipeline:latest .

# 3. Set Silva workflow directory
export SILVA_WORKFLOW_HOME=$(pwd)

# 4. Launch Silva
silva
```

Then in the Silva UI:
1. Navigate to **Workflows**
2. Select **ai-admet-chiral-workflow**
3. Click **Run**

---

## Output Files

| File | Description |
|------|-------------|
| `standardized_molecules.csv` | Validated, canonical SMILES after Node 01 |
| `validation_report.json` | Counts of invalid/duplicate/resolved molecules |
| `raw_predictions.csv` | All 49 ADMET properties + DrugBank percentiles per molecule |
| `filtered_candidates.csv` | Top N ranked molecules with MPO scores |
| `analysis_summary.json` | Filter statistics, MPO weights, top candidate list |
| `report.html` | Self-contained HTML dashboard (open in any browser) |

---

## Repository Structure

```
ai-admet-chiral-workflow/
├── .chiral/
│   └── workflow.toml           # Silva DAG definition
├── Dockerfile                  # Single image for all nodes
├── admet_utils.py              # Shared scientific core (thresholds, metadata, helpers)
├── global_params.json          # Default parameter values
├── input_files/
│   └── sample_molecules.csv    # 10 example FDA-approved drugs
├── 01_resolve_validate/
│   ├── .chiral/job.toml
│   ├── run.sh
│   └── resolve_validate.py
├── 02_compute/
│   ├── .chiral/job.toml
│   ├── run.sh
│   └── compute_admet.py
├── 03_filter_rank/
│   ├── .chiral/job.toml
│   ├── run.sh
│   └── filter_rank.py
└── 04_visualize/
    ├── .chiral/job.toml
    ├── run.sh
    └── generate_report.py
```
