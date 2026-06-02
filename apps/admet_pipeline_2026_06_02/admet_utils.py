"""
admet_utils.py — Shared scientific core for the AI-ADMET Chiral Workflow.

This module contains the pure scientific logic extracted from the HuggingFace
space (https://huggingface.co/spaces/AliGhiami/admet). Both the HF Gradio app
and the Silva pipeline nodes import from here so that property definitions,
classification thresholds, and helper functions stay in sync.

To update thresholds or add new properties: edit this file, then:
  - Rebuild the Docker image (docker build -t admet-pipeline:latest .)
  - Redeploy the HuggingFace space with the updated copy
"""

import math
import requests
import pandas as pd
from io import StringIO

# ---------------------------------------------------------------------------
# ADMET property metadata — 49 properties across 6 categories
# ---------------------------------------------------------------------------

_ADMET_META_CSV = """id,category,display_name,units
molecular_weight,Physicochemical,Molecular Weight,Dalton
logP,Physicochemical,LogP,log-ratio
hydrogen_bond_acceptors,Physicochemical,Hydrogen Bond Acceptors,#
hydrogen_bond_donors,Physicochemical,Hydrogen Bond Donors,#
Lipinski,Physicochemical,Lipinski Rule of 5,# of 4
QED,Physicochemical,Quantitative Estimate of Druglikeness (QED),-
stereo_centers,Physicochemical,Stereo Centers,#
tpsa,Physicochemical,Topological Polar Surface Area (TPSA),Å²
HIA_Hou,Absorption,Human Intestinal Absorption,-
Bioavailability_Ma,Absorption,Oral Bioavailability,-
Solubility_AqSolDB,Absorption,Aqueous Solubility,log(mol/L)
Lipophilicity_AstraZeneca,Absorption,Lipophilicity,log-ratio
HydrationFreeEnergy_FreeSolv,Absorption,Hydration Free Energy,kcal/mol
Caco2_Wang,Absorption,Cell Effective Permeability,log(10⁻⁶ cm/s)
PAMPA_NCATS,Absorption,PAMPA Permeability,-
Pgp_Broccatelli,Absorption,P-glycoprotein Inhibition,-
BBB_Martins,Distribution,Blood-Brain Barrier Penetration,-
PPBR_AZ,Distribution,Plasma Protein Binding Rate,%
VDss_Lombardo,Distribution,Volume of Distribution at Steady State,L/kg
CYP1A2_Veith,Metabolism,CYP1A2 Inhibition,-
CYP2C19_Veith,Metabolism,CYP2C19 Inhibition,-
CYP2C9_Veith,Metabolism,CYP2C9 Inhibition,-
CYP2D6_Veith,Metabolism,CYP2D6 Inhibition,-
CYP3A4_Veith,Metabolism,CYP3A4 Inhibition,-
CYP2C9_Substrate_CarbonMangels,Metabolism,CYP2C9 Substrate,-
CYP2D6_Substrate_CarbonMangels,Metabolism,CYP2D6 Substrate,-
CYP3A4_Substrate_CarbonMangels,Metabolism,CYP3A4 Substrate,-
Half_Life_Obach,Excretion,Half Life,hr
Clearance_Hepatocyte_AZ,Excretion,Drug Clearance (Hepatocyte),uL/min/10⁶ cells
Clearance_Microsome_AZ,Excretion,Drug Clearance (Microsome),uL/min/mg
hERG,Toxicity,hERG Blocking,-
ClinTox,Toxicity,Clinical Toxicity,-
AMES,Toxicity,Mutagenicity,-
DILI,Toxicity,Drug Induced Liver Injury,-
Carcinogens_Lagunin,Toxicity,Carcinogenicity,-
LD50_Zhu,Toxicity,Acute Toxicity LD50,log(1/(mol/kg))
Skin_Reaction,Toxicity,Skin Reaction,-
NR-AR,Toxicity,Androgen Receptor (Full Length),-
NR-AR-LBD,Toxicity,Androgen Receptor (Ligand Binding Domain),-
NR-AhR,Toxicity,Aryl Hydrocarbon Receptor,-
NR-Aromatase,Toxicity,Aromatase,-
NR-ER,Toxicity,Estrogen Receptor (Full Length),-
NR-ER-LBD,Toxicity,Estrogen Receptor (Ligand Binding Domain),-
NR-PPAR-gamma,Toxicity,Peroxisome Proliferator-Activated Receptor Gamma,-
SR-ARE,Toxicity,Nuclear Factor (Erythroid-Derived 2)-Like 2 / Antioxidant Responsive Element,-
SR-ATAD5,Toxicity,ATPase Family AAA Domain-Containing Protein 5 (ATAD5),-
SR-HSE,Toxicity,Heat Shock Factor Response Element,-
SR-MMP,Toxicity,Mitochondrial Membrane Potential,-
SR-p53,Toxicity,Tumor Protein p53,-
"""

_META = pd.read_csv(StringIO(_ADMET_META_CSV))
_META_BY_ID = _META.set_index("id").to_dict(orient="index")
_ORDER = _META["id"].tolist()

# Properties where negative values are clamped to 0
_NON_NEGATIVE_IDS = {"VDss_Lombardo", "Half_Life_Obach"}

# Properties with known lower model accuracy
_LOW_ACCURACY_IDS = {
    "PPBR_AZ",
    "Half_Life_Obach",
    "Clearance_Hepatocyte_AZ",
    "Clearance_Microsome_AZ",
}


# ---------------------------------------------------------------------------
# Formatting helper
# ---------------------------------------------------------------------------

def _fmt2(x):
    """Format a numeric value to 2 decimal places, or return as-is."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return f"{float(x):.2f}"
    return x


# ---------------------------------------------------------------------------
# Property classification — Good / Okay / Bad
# These thresholds are the canonical source of truth shared between the
# HuggingFace app and the Silva pipeline filter node.
# ---------------------------------------------------------------------------

def _classify_property(prop_id: str, value) -> str | None:
    """Classify a property value as 'good', 'okay', or 'bad'.

    Returns None if the value is missing or the property has no rule.
    """
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return None
    v = float(value)

    if prop_id == "molecular_weight":
        if 0 <= v <= 500: return "good"
        elif 500 < v <= 1000: return "okay"
        else: return "bad"
    elif prop_id == "logP":
        if 0 <= v <= 5: return "good"
        elif (-1 <= v < 0) or (5 < v <= 6): return "okay"
        else: return "bad"
    elif prop_id == "hydrogen_bond_acceptors":
        if 0 <= v <= 10: return "good"
        elif 10 < v <= 12: return "okay"
        else: return "bad"
    elif prop_id == "hydrogen_bond_donors":
        if 0 <= v <= 5: return "good"
        elif 5 < v <= 7: return "okay"
        else: return "bad"
    elif prop_id == "QED":
        if 0.6 <= v <= 1.0: return "good"
        elif 0.3 <= v < 0.6: return "okay"
        else: return "bad"
    elif prop_id == "tpsa":
        if 0 <= v <= 140: return "good"
        elif 140 < v <= 200: return "okay"
        else: return "bad"
    elif prop_id == "PAMPA_NCATS":
        if 0.6 <= v <= 1.0: return "good"
        elif 0.3 <= v < 0.6: return "okay"
        else: return "bad"
    elif prop_id == "Caco2_Wang":
        if v >= -5: return "good"
        elif -6.3 <= v < -5: return "okay"
        else: return "bad"
    elif prop_id == "HIA_Hou":
        if 0.6 <= v <= 1.0: return "good"
        elif 0.3 <= v < 0.6: return "okay"
        else: return "bad"
    elif prop_id == "Pgp_Broccatelli":
        if 0 <= v <= 0.3: return "good"
        elif 0.3 < v <= 0.6: return "okay"
        else: return "bad"
    elif prop_id == "Bioavailability_Ma":
        if 0.6 <= v <= 1.0: return "good"
        elif 0.3 <= v < 0.6: return "okay"
        else: return "bad"
    elif prop_id == "Lipophilicity_AstraZeneca":
        if 0 <= v <= 5: return "good"
        elif (-1 <= v < 0) or (5 < v <= 6): return "okay"
        else: return "bad"
    elif prop_id == "Solubility_AqSolDB":
        if v >= -2: return "good"
        elif -4 <= v < -2: return "okay"
        else: return "bad"
    elif prop_id == "BBB_Martins":
        if 0.6 <= v <= 1.0: return "good"
        elif 0.3 <= v < 0.6: return "okay"
        else: return "bad"
    elif prop_id == "Clearance_Hepatocyte_AZ":
        if 0 <= v <= 50: return "good"
        elif 50 < v <= 100: return "okay"
        else: return "bad"
    elif prop_id == "Clearance_Microsome_AZ":
        if 0 <= v <= 2: return "good"
        elif 2 < v <= 5: return "okay"
        else: return "bad"
    elif prop_id == "Half_Life_Obach":
        if v >= 8: return "good"
        elif 3 <= v < 8: return "okay"
        else: return "bad"
    elif prop_id in {
        "CYP1A2_Veith", "CYP2C19_Veith", "CYP2C9_Veith", "CYP2D6_Veith", "CYP3A4_Veith",
        "CYP2C9_Substrate_CarbonMangels", "CYP2D6_Substrate_CarbonMangels",
        "CYP3A4_Substrate_CarbonMangels",
    }:
        if 0 <= v <= 0.3: return "good"
        elif 0.3 < v <= 0.6: return "okay"
        else: return "bad"
    elif prop_id in {
        "hERG", "AMES", "DILI", "Skin_Reaction", "ClinTox", "Carcinogens_Lagunin",
        "NR-AR-LBD", "NR-AR", "NR-AhR", "NR-Aromatase", "NR-ER-LBD", "NR-ER",
        "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
    }:
        if 0 <= v <= 0.3: return "good"
        elif 0.3 < v <= 0.6: return "okay"
        else: return "bad"
    return None


# ---------------------------------------------------------------------------
# Name → SMILES resolver via PubChem
# ---------------------------------------------------------------------------

def _resolve_smiles(name: str, smiles: str) -> str | None:
    """Return SMILES: uses provided smiles if non-empty, otherwise queries PubChem by name."""
    smiles = (smiles or "").strip()
    if smiles:
        return smiles
    name = (name or "").strip()
    if not name:
        return None
    try:
        url = (
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            f"{name}/property/CanonicalSMILES/TXT"
        )
        resp = requests.get(url, timeout=8)
        if resp.status_code == 200:
            txt = resp.text.strip()
            if txt:
                return txt.splitlines()[0].strip()
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# DrugBank ATC reference helpers
# ---------------------------------------------------------------------------

def _create_atc_reference_mapping(drugbank: pd.DataFrame) -> dict:
    """Build a mapping from ATC name → list of row indices in the DrugBank DataFrame."""
    if drugbank is None or len(drugbank) == 0:
        return {}
    cols = [c for c in drugbank.columns if str(c).lower().startswith("atc_name")]
    if not cols:
        cols = [c for c in drugbank.columns if str(c).lower().startswith("atc")]
    mapping: dict = {}
    for col in cols:
        s = drugbank[col].dropna()
        for idx, cell in s.items():
            for item in str(cell).split(";"):
                key = item.strip().lower()
                if not key:
                    continue
                mapping.setdefault(key, set()).add(int(idx))
    return {k: sorted(v) for k, v in mapping.items()}


def _filter_drugbank_by_reference(
    reference: str,
    drugbank: pd.DataFrame,
    mapping: dict,
) -> pd.DataFrame:
    """Filter the DrugBank DataFrame to a specific ATC code, or return all if 'all'."""
    if drugbank is None:
        return None
    if reference is None or reference.strip().lower() == "all":
        return drugbank
    key = reference.strip().lower()
    idxs = mapping.get(key)
    if not idxs:
        return drugbank
    return drugbank.loc[idxs]
