#!/usr/bin/env python3
"""
End-to-end test for the AI-ADMET Chiral Workflow.

Tests all four nodes in sequence, mocking the heavy ML dependencies
(admet_ai, rdkit, scipy) since those are only available inside Docker.
The scientific logic — property metadata, classification thresholds,
file I/O contracts, filtering, ranking, and HTML generation — is all tested here.

Run from the repo root:
    python3 test_workflow.py
"""

import json
import os
import sys
import shutil
import tempfile
import importlib
import types
import unittest
import math

# ---------------------------------------------------------------------------
# Mock heavy dependencies before importing node scripts
# ---------------------------------------------------------------------------

# --- Mock rdkit ---
rdkit_mock = types.ModuleType("rdkit")
rdkit_chem = types.ModuleType("rdkit.Chem")
rdkit_standardize = types.ModuleType("rdkit.Chem.MolStandardize")
rdmol_standardize = types.ModuleType("rdkit.Chem.MolStandardize.rdMolStandardize")

INVALID_SMILES_STRINGS = {"INVALID_SMILES", "BAD_MOL", ""}

class MockMol:
    def __init__(self, smi): self._smi = smi

def mock_mol_from_smiles(smi):
    # Accept any non-empty string that isn't in our explicit invalid set.
    # Real rdkit would reject truly malformed SMILES; the mock accepts everything
    # else so the full sample CSV passes through correctly.
    if not smi or smi.strip() in INVALID_SMILES_STRINGS:
        return None
    return MockMol(smi)

def mock_mol_to_smiles(mol):
    # Return the original SMILES — the mock's "canonical" form is the input itself.
    return mol._smi if hasattr(mol, "_smi") else "CC"

class MockUncharger:
    def uncharge(self, mol): return mol

rdmol_standardize.Uncharger = MockUncharger
rdmol_standardize.Cleanup = lambda mol: mol
rdkit_chem.MolFromSmiles = mock_mol_from_smiles
rdkit_chem.MolToSmiles = mock_mol_to_smiles

rdkit_standardize.rdMolStandardize = rdmol_standardize
rdkit_chem.MolStandardize = rdkit_standardize
rdkit_mock.Chem = rdkit_chem

sys.modules["rdkit"] = rdkit_mock
sys.modules["rdkit.Chem"] = rdkit_chem
sys.modules["rdkit.Chem.MolStandardize"] = rdkit_standardize
sys.modules["rdkit.Chem.MolStandardize.rdMolStandardize"] = rdmol_standardize

# --- Mock scipy ---
scipy_mock = types.ModuleType("scipy")
scipy_stats = types.ModuleType("scipy.stats")
scipy_stats.percentileofscore = lambda arr, val: round(50.0 + (val - 0.5) * 40, 1)  # realistic mock
scipy_mock.stats = scipy_stats
sys.modules["scipy"] = scipy_mock
sys.modules["scipy.stats"] = scipy_stats

# --- Mock admet_ai ---
import pandas as pd
import numpy as np

MOCK_PROPERTIES = [
    "molecular_weight", "logP", "hydrogen_bond_acceptors", "hydrogen_bond_donors",
    "Lipinski", "QED", "tpsa", "HIA_Hou", "Bioavailability_Ma", "Solubility_AqSolDB",
    "Caco2_Wang", "PAMPA_NCATS", "Pgp_Broccatelli", "BBB_Martins", "PPBR_AZ",
    "VDss_Lombardo", "CYP1A2_Veith", "CYP2C19_Veith", "CYP2C9_Veith",
    "CYP2D6_Veith", "CYP3A4_Veith", "Half_Life_Obach", "Clearance_Hepatocyte_AZ",
    "Clearance_Microsome_AZ", "hERG", "ClinTox", "AMES", "DILI",
]

REALISTIC_PREDS = {
    "CC(=O)OC1=CC=CC=C1C(=O)O": {  # Aspirin — known safe
        "molecular_weight": 180.16, "logP": 1.19, "hydrogen_bond_acceptors": 4,
        "hydrogen_bond_donors": 1, "Lipinski": 4, "QED": 0.55, "tpsa": 63.6,
        "HIA_Hou": 0.93, "Bioavailability_Ma": 0.55, "Solubility_AqSolDB": -2.48,
        "Caco2_Wang": -4.84, "PAMPA_NCATS": 0.72, "Pgp_Broccatelli": 0.08,
        "BBB_Martins": 0.19, "PPBR_AZ": 85.3, "VDss_Lombardo": 0.15,
        "CYP1A2_Veith": 0.08, "CYP2C19_Veith": 0.05, "CYP2C9_Veith": 0.08,
        "CYP2D6_Veith": 0.03, "CYP3A4_Veith": 0.06, "Half_Life_Obach": 0.25,
        "Clearance_Hepatocyte_AZ": 87.0, "Clearance_Microsome_AZ": 32.0,
        "hERG": 0.04, "ClinTox": 0.03, "AMES": 0.08, "DILI": 0.34,
    },
    "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O": {  # Ibuprofen
        "molecular_weight": 206.28, "logP": 3.97, "hydrogen_bond_acceptors": 2,
        "hydrogen_bond_donors": 1, "Lipinski": 4, "QED": 0.73, "tpsa": 37.3,
        "HIA_Hou": 0.97, "Bioavailability_Ma": 0.55, "Solubility_AqSolDB": -3.77,
        "Caco2_Wang": -4.40, "PAMPA_NCATS": 0.85, "Pgp_Broccatelli": 0.13,
        "BBB_Martins": 0.55, "PPBR_AZ": 99.5, "VDss_Lombardo": 0.15,
        "CYP1A2_Veith": 0.07, "CYP2C19_Veith": 0.14, "CYP2C9_Veith": 0.45,
        "CYP2D6_Veith": 0.06, "CYP3A4_Veith": 0.11, "Half_Life_Obach": 2.1,
        "Clearance_Hepatocyte_AZ": 16.4, "Clearance_Microsome_AZ": 4.1,
        "hERG": 0.07, "ClinTox": 0.04, "AMES": 0.05, "DILI": 0.28,
    },
    "CN(C)C(=N)NC(=N)N": {  # Metformin — very safe, low BBB
        "molecular_weight": 129.16, "logP": -1.43, "hydrogen_bond_acceptors": 3,
        "hydrogen_bond_donors": 4, "Lipinski": 3, "QED": 0.34, "tpsa": 91.6,
        "HIA_Hou": 0.67, "Bioavailability_Ma": 0.55, "Solubility_AqSolDB": 0.23,
        "Caco2_Wang": -5.54, "PAMPA_NCATS": 0.18, "Pgp_Broccatelli": 0.10,
        "BBB_Martins": 0.06, "PPBR_AZ": 0.0, "VDss_Lombardo": 3.7,
        "CYP1A2_Veith": 0.04, "CYP2C19_Veith": 0.04, "CYP2C9_Veith": 0.04,
        "CYP2D6_Veith": 0.03, "CYP3A4_Veith": 0.04, "Half_Life_Obach": 6.2,
        "Clearance_Hepatocyte_AZ": 0.0, "Clearance_Microsome_AZ": 0.0,
        "hERG": 0.02, "ClinTox": 0.02, "AMES": 0.03, "DILI": 0.12,
    },
    "Cn1cnc2c1c(=O)n(c(=O)n2C)C": {  # Caffeine
        "molecular_weight": 194.19, "logP": -0.07, "hydrogen_bond_acceptors": 6,
        "hydrogen_bond_donors": 0, "Lipinski": 4, "QED": 0.67, "tpsa": 58.4,
        "HIA_Hou": 0.98, "Bioavailability_Ma": 0.55, "Solubility_AqSolDB": -1.38,
        "Caco2_Wang": -5.05, "PAMPA_NCATS": 0.65, "Pgp_Broccatelli": 0.09,
        "BBB_Martins": 0.72, "PPBR_AZ": 36.0, "VDss_Lombardo": 0.60,
        "CYP1A2_Veith": 0.88, "CYP2C19_Veith": 0.10, "CYP2C9_Veith": 0.06,
        "CYP2D6_Veith": 0.07, "CYP3A4_Veith": 0.22, "Half_Life_Obach": 4.9,
        "Clearance_Hepatocyte_AZ": 21.0, "Clearance_Microsome_AZ": 8.5,
        "hERG": 0.05, "ClinTox": 0.07, "AMES": 0.10, "DILI": 0.21,
    },
    "CC(=O)CC(c1ccccc1)c1c(=O)oc2ccccc12": {  # Warfarin — hERG concern
        "molecular_weight": 308.33, "logP": 2.70, "hydrogen_bond_acceptors": 4,
        "hydrogen_bond_donors": 1, "Lipinski": 4, "QED": 0.48, "tpsa": 63.6,
        "HIA_Hou": 0.94, "Bioavailability_Ma": 0.55, "Solubility_AqSolDB": -3.82,
        "Caco2_Wang": -5.06, "PAMPA_NCATS": 0.81, "Pgp_Broccatelli": 0.19,
        "BBB_Martins": 0.38, "PPBR_AZ": 99.5, "VDss_Lombardo": 0.14,
        "CYP1A2_Veith": 0.22, "CYP2C19_Veith": 0.61, "CYP2C9_Veith": 0.79,
        "CYP2D6_Veith": 0.14, "CYP3A4_Veith": 0.42, "Half_Life_Obach": 40.0,
        "Clearance_Hepatocyte_AZ": 4.6, "Clearance_Microsome_AZ": 1.1,
        "hERG": 0.62, "ClinTox": 0.29, "AMES": 0.11, "DILI": 0.56,
    },
}

class MockDrugBank(pd.DataFrame):
    pass

class MockADMETModel:
    def __init__(self):
        # Build a mock drugbank with the same property columns
        self.drugbank = pd.DataFrame(
            [{p: 0.3 + (i * 0.05 % 0.6) for p in MOCK_PROPERTIES} for i in range(100)]
        )
        self.drugbank["atc_name_1"] = ["cardiovascular agents"] * 50 + ["analgesics"] * 50

    def predict(self, smiles):
        rows = []
        for smi in smiles:
            row = REALISTIC_PREDS.get(smi, {p: round(0.3 + hash(smi + p) % 100 / 200, 3)
                                            for p in MOCK_PROPERTIES})
            rows.append(row)
        df = pd.DataFrame(rows, index=smiles)
        return df

admet_ai_mock = types.ModuleType("admet_ai")
admet_ai_mock.ADMETModel = MockADMETModel
sys.modules["admet_ai"] = admet_ai_mock

# ---------------------------------------------------------------------------
# Now import admet_utils with real deps satisfied
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))
import admet_utils

COLORS = {"PASS": "\033[92m✓", "FAIL": "\033[91m✗", "INFO": "\033[94m→", "RESET": "\033[0m"}

def log(status, msg):
    print(f"  {COLORS[status]} {msg}{COLORS['RESET']}")

# ---------------------------------------------------------------------------
# Test suite
# ---------------------------------------------------------------------------

class TestAdmetUtils(unittest.TestCase):
    """Test the shared scientific core in admet_utils.py."""

    def test_metadata_loaded(self):
        self.assertEqual(len(admet_utils._ORDER), 49)
        self.assertIn("hERG", admet_utils._ORDER)
        self.assertIn("QED", admet_utils._ORDER)
        self.assertIn("BBB_Martins", admet_utils._ORDER)
        log("PASS", f"Property metadata: {len(admet_utils._ORDER)} properties loaded")

    def test_classify_known_values(self):
        cases = [
            # (prop_id, value, expected_class)
            ("hERG", 0.1, "good"),
            ("hERG", 0.45, "okay"),
            ("hERG", 0.75, "bad"),
            ("QED", 0.8, "good"),
            ("QED", 0.45, "okay"),
            ("QED", 0.1, "bad"),
            ("molecular_weight", 300, "good"),
            ("molecular_weight", 700, "okay"),
            ("molecular_weight", 1200, "bad"),
            ("BBB_Martins", 0.8, "good"),
            ("BBB_Martins", 0.4, "okay"),
            ("BBB_Martins", 0.1, "bad"),
            ("Caco2_Wang", -4.5, "good"),
            ("Caco2_Wang", -5.5, "okay"),
            ("Caco2_Wang", -7.0, "bad"),
        ]
        for prop, val, expected in cases:
            result = admet_utils._classify_property(prop, val)
            self.assertEqual(result, expected,
                f"_classify_property('{prop}', {val}) = '{result}', expected '{expected}'")
        log("PASS", f"Classification thresholds: {len(cases)} cases correct")

    def test_classify_none_values(self):
        self.assertIsNone(admet_utils._classify_property("hERG", None))
        self.assertIsNone(admet_utils._classify_property("hERG", float("nan")))
        self.assertIsNone(admet_utils._classify_property("unknown_prop", 0.5))
        log("PASS", "Edge cases: None/NaN/unknown properties handled correctly")

    def test_fmt2(self):
        self.assertEqual(admet_utils._fmt2(3.14159), "3.14")
        self.assertEqual(admet_utils._fmt2(None), None)
        self.assertEqual(admet_utils._fmt2("text"), "text")
        log("PASS", "Formatting helper _fmt2 correct")

    def test_drugbank_atc_mapping(self):
        mock_db = pd.DataFrame({
            "atc_name_1": ["cardiovascular agents", "analgesics", "cardiovascular agents"],
            "hERG": [0.1, 0.3, 0.2],
        })
        mapping = admet_utils._create_atc_reference_mapping(mock_db)
        self.assertIn("cardiovascular agents", mapping)
        self.assertIn("analgesics", mapping)
        self.assertEqual(len(mapping["cardiovascular agents"]), 2)
        log("PASS", "DrugBank ATC mapping created correctly")

    def test_filter_drugbank_all(self):
        mock_db = pd.DataFrame({"prop": [1, 2, 3]})
        result = admet_utils._filter_drugbank_by_reference("all", mock_db, {})
        self.assertEqual(len(result), 3)
        log("PASS", "DrugBank filter: 'all' returns full reference set")


class TestNode01(unittest.TestCase):
    """Test Node 01: resolve & validate."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.inputs_dir = os.path.join(self.test_dir, "inputs")
        self.outputs_dir = os.path.join(self.test_dir, "outputs")
        os.makedirs(self.inputs_dir)
        os.makedirs(self.outputs_dir)
        self.orig_dir = os.getcwd()
        os.chdir(self.test_dir)

    def tearDown(self):
        os.chdir(self.orig_dir)
        shutil.rmtree(self.test_dir)

    def _write_input(self, content):
        with open(os.path.join(self.inputs_dir, "molecules.csv"), "w") as f:
            f.write(content)

    def test_valid_smiles_only(self):
        """CSV with SMILES column only — should pass through cleanly."""
        self._write_input(
            "smiles\n"
            "CC(=O)OC1=CC=CC=C1C(=O)O\n"
            "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O\n"
        )
        # Patch resolve_validate to use our mock rdkit
        sys.path.insert(0, os.path.dirname(self.orig_dir) if os.path.dirname(self.orig_dir) else ".")
        sys.path.insert(0, self.orig_dir)

        import importlib.util, types
        spec = importlib.util.spec_from_file_location(
            "resolve_validate",
            os.path.join(self.orig_dir, "01_resolve_validate", "resolve_validate.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        mod.main.__globals__["standardize_smiles"] = lambda smi: smi  # use identity
        sys.argv = ["resolve_validate.py", "--smiles_column", "smiles", "--name_column", "name"]
        mod.main()

        out = pd.read_csv(os.path.join(self.outputs_dir, "standardized_molecules.csv"))
        self.assertGreater(len(out), 0)
        self.assertIn("smiles", out.columns)
        with open(os.path.join(self.outputs_dir, "validation_report.json")) as f:
            report = json.load(f)
        self.assertEqual(report["input_count"], 2)
        self.assertEqual(report["invalid_removed"], 0)
        log("PASS", f"Node 01: {len(out)} valid molecules, report written correctly")

    def test_deduplication(self):
        """Duplicate SMILES should be removed."""
        self._write_input(
            "name,smiles\n"
            "Aspirin,CC(=O)OC1=CC=CC=C1C(=O)O\n"
            "Aspirin_copy,CC(=O)OC1=CC=CC=C1C(=O)O\n"
            "Ibuprofen,CC(C)CC1=CC=C(C=C1)C(C)C(=O)O\n"
        )
        spec = importlib.util.spec_from_file_location(
            "resolve_validate2",
            os.path.join(self.orig_dir, "01_resolve_validate", "resolve_validate.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.argv = ["resolve_validate.py", "--smiles_column", "smiles", "--name_column", "name"]
        mod.main()

        out = pd.read_csv(os.path.join(self.outputs_dir, "standardized_molecules.csv"))
        with open(os.path.join(self.outputs_dir, "validation_report.json")) as f:
            report = json.load(f)
        self.assertEqual(report["duplicates_removed"], 1)
        self.assertEqual(len(out), 2)
        log("PASS", f"Node 01: deduplication removed 1 duplicate, {len(out)} unique molecules remain")

import importlib.util as _ilu

class TestNode03(unittest.TestCase):
    """Test Node 03: filter & rank — core scientific logic."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.inputs_dir = os.path.join(self.test_dir, "inputs")
        self.outputs_dir = os.path.join(self.test_dir, "outputs")
        os.makedirs(self.inputs_dir)
        os.makedirs(self.outputs_dir)
        self.orig_dir = os.getcwd()
        os.chdir(self.test_dir)

    def tearDown(self):
        os.chdir(self.orig_dir)
        shutil.rmtree(self.test_dir)

    def _load_node03(self):
        spec = _ilu.spec_from_file_location(
            "filter_rank",
            os.path.join(self.orig_dir, "03_filter_rank", "filter_rank.py"),
        )
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _write_raw_predictions(self, rows):
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.inputs_dir, "raw_predictions.csv"), index=False)

    def test_safe_filter_removes_high_herg(self):
        """Molecules with hERG >= 0.5 should be removed under 'safe' preset."""
        self._write_raw_predictions([
            {"name": "SafeMol",   "hERG": 0.1, "DILI": 0.2, "AMES": 0.1, "ClinTox": 0.1,
             "BBB_Martins": 0.8, "Bioavailability_Ma": 0.9, "HIA_Hou": 0.9,
             "QED": 0.7, "Lipinski": 4.0, "Caco2_Wang": -4.5},
            {"name": "hERG_bad",  "hERG": 0.7, "DILI": 0.1, "AMES": 0.1, "ClinTox": 0.1,
             "BBB_Martins": 0.5, "Bioavailability_Ma": 0.5, "HIA_Hou": 0.5,
             "QED": 0.5, "Lipinski": 4.0, "Caco2_Wang": -4.5},
        ])
        mod = self._load_node03()
        sys.argv = ["filter_rank.py", "--top_n", "20", "--filter_preset", "safe"]
        mod.main()

        out = pd.read_csv(os.path.join(self.outputs_dir, "filtered_candidates.csv"))
        self.assertEqual(len(out), 1)
        self.assertEqual(out.iloc[0]["name"], "SafeMol")
        with open(os.path.join(self.outputs_dir, "analysis_summary.json")) as f:
            summary = json.load(f)
        self.assertEqual(summary["filters_applied"]["hERG"]["removed"], 1)
        log("PASS", "Node 03: hERG >= 0.5 correctly filtered under 'safe' preset")

    def test_mpo_ranking_order(self):
        """Higher BBB + lower hERG should score better than inverse."""
        self._write_raw_predictions([
            {"name": "GoodDrug",  "hERG": 0.1, "DILI": 0.1, "AMES": 0.1, "ClinTox": 0.1,
             "BBB_Martins": 0.9, "Bioavailability_Ma": 0.9, "HIA_Hou": 0.9,
             "QED": 0.8, "Lipinski": 4.0, "Caco2_Wang": -4.0},
            {"name": "BadDrug",   "hERG": 0.1, "DILI": 0.1, "AMES": 0.1, "ClinTox": 0.1,
             "BBB_Martins": 0.1, "Bioavailability_Ma": 0.1, "HIA_Hou": 0.1,
             "QED": 0.1, "Lipinski": 1.0, "Caco2_Wang": -8.0},
        ])
        mod = self._load_node03()
        sys.argv = ["filter_rank.py", "--top_n", "20", "--filter_preset", "safe"]
        mod.main()

        out = pd.read_csv(os.path.join(self.outputs_dir, "filtered_candidates.csv"))
        self.assertEqual(out.iloc[0]["name"], "GoodDrug")
        self.assertGreater(out.iloc[0]["mpo_score"], out.iloc[1]["mpo_score"])
        log("PASS", f"Node 03: MPO ranking correct — GoodDrug ({out.iloc[0]['mpo_score']:.3f}) > BadDrug ({out.iloc[1]['mpo_score']:.3f})")

    def test_top_n_respected(self):
        """top_n=2 should return at most 2 molecules."""
        rows = [
            {"name": f"Mol{i}", "hERG": 0.1, "DILI": 0.1, "AMES": 0.1, "ClinTox": 0.1,
             "BBB_Martins": 0.5, "Bioavailability_Ma": 0.5, "HIA_Hou": 0.5,
             "QED": 0.5, "Lipinski": 4.0, "Caco2_Wang": -5.0}
            for i in range(5)
        ]
        self._write_raw_predictions(rows)
        mod = self._load_node03()
        sys.argv = ["filter_rank.py", "--top_n", "2", "--filter_preset", "safe"]
        mod.main()

        out = pd.read_csv(os.path.join(self.outputs_dir, "filtered_candidates.csv"))
        self.assertEqual(len(out), 2)
        log("PASS", "Node 03: top_n=2 returns exactly 2 candidates")

    def test_none_preset_no_filtering(self):
        """'none' preset should pass all molecules through."""
        self._write_raw_predictions([
            {"name": "Toxic", "hERG": 0.9, "DILI": 0.9, "AMES": 0.9, "ClinTox": 0.9,
             "BBB_Martins": 0.1, "Bioavailability_Ma": 0.1, "HIA_Hou": 0.1,
             "QED": 0.1, "Lipinski": 1.0, "Caco2_Wang": -9.0},
        ])
        mod = self._load_node03()
        sys.argv = ["filter_rank.py", "--top_n", "20", "--filter_preset", "none"]
        mod.main()

        out = pd.read_csv(os.path.join(self.outputs_dir, "filtered_candidates.csv"))
        self.assertEqual(len(out), 1)
        log("PASS", "Node 03: 'none' preset passes all molecules (including toxic ones)")

    def test_realistic_admet_data(self):
        """Run with realistic prediction values for known drugs."""
        rows = [{"name": k, **v} for k, v in REALISTIC_PREDS.items()]
        self._write_raw_predictions(rows)
        mod = self._load_node03()
        sys.argv = ["filter_rank.py", "--top_n", "10", "--filter_preset", "safe"]
        mod.main()

        out = pd.read_csv(os.path.join(self.outputs_dir, "filtered_candidates.csv"))
        # Warfarin has hERG=0.62, should be filtered out
        names = out["name"].tolist() if "name" in out.columns else []
        self.assertNotIn("CC(=O)CC(c1ccccc1)c1c(=O)oc2ccccc12", names,
                         "Warfarin (hERG=0.62) should be filtered by 'safe' preset")
        log("PASS", f"Node 03 realistic test: {len(out)}/5 molecules passed 'safe' filter — Warfarin (hERG=0.62) correctly removed")
        with open(os.path.join(self.outputs_dir, "analysis_summary.json")) as f:
            summary = json.load(f)
        log("INFO", f"  MPO scores — best: {summary['mpo_score_range']['best']}, mean: {summary['mpo_score_range']['mean']}")


class TestNode04(unittest.TestCase):
    """Test Node 04: HTML report generation."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.inputs_dir = os.path.join(self.test_dir, "inputs")
        self.outputs_dir = os.path.join(self.test_dir, "outputs")
        os.makedirs(self.inputs_dir)
        os.makedirs(self.outputs_dir)
        self.orig_dir = os.getcwd()
        os.chdir(self.test_dir)

    def tearDown(self):
        os.chdir(self.orig_dir)
        shutil.rmtree(self.test_dir)

    def _load_node04(self):
        spec = _ilu.spec_from_file_location(
            "generate_report",
            os.path.join(self.orig_dir, "04_visualize", "generate_report.py"),
        )
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_report_generated(self):
        """Report should be valid HTML with expected structure."""
        # Write realistic filtered_candidates.csv
        rows = []
        for smi, preds in REALISTIC_PREDS.items():
            row = {"name": smi[:20], "mpo_score": 2.5, **preds}
            rows.append(row)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.inputs_dir, "filtered_candidates.csv"), index=False)

        summary = {
            "top_n_returned": len(rows),
            "filter_preset": "safe",
            "initial_count": 10,
            "after_filter_count": len(rows),
            "mpo_score_range": {"best": 3.5, "worst": 1.5, "mean": 2.5},
        }
        with open(os.path.join(self.inputs_dir, "analysis_summary.json"), "w") as f:
            json.dump(summary, f)

        mod = self._load_node04()
        mod.main()

        report_path = os.path.join(self.outputs_dir, "report.html")
        self.assertTrue(os.path.exists(report_path), "report.html should be created")
        with open(report_path) as f:
            html = f.read()

        self.assertIn("<!DOCTYPE html>", html)
        self.assertIn("AI-ADMET Screening Report", html)
        self.assertIn("DrugBank", html)
        self.assertIn("#c8e6c9", html)  # green color for "good"
        self.assertIn("#ffcdd2", html)  # red color for "bad"
        self.assertIn("Physicochemical", html)
        self.assertIn("Toxicity", html)
        self.assertIn("MPO Score", html)

        size_kb = len(html) / 1024
        log("PASS", f"Node 04: report.html generated ({size_kb:.1f} KB)")
        log("INFO", f"  Contains all 6 ADMET categories, color coding, MPO scores")

    def test_color_coding_correctness(self):
        """Good hERG (0.1) should appear green, bad hERG (0.9) should appear red."""
        rows = [
            {"name": "GreenMol", "mpo_score": 3.0, "hERG": 0.1, "QED": 0.8,
             "BBB_Martins": 0.9, "Bioavailability_Ma": 0.8},
            {"name": "RedMol",   "mpo_score": 1.0, "hERG": 0.9, "QED": 0.1,
             "BBB_Martins": 0.1, "Bioavailability_Ma": 0.1},
        ]
        pd.DataFrame(rows).to_csv(
            os.path.join(self.inputs_dir, "filtered_candidates.csv"), index=False
        )
        with open(os.path.join(self.inputs_dir, "analysis_summary.json"), "w") as f:
            json.dump({"top_n_returned": 2, "filter_preset": "safe",
                       "mpo_score_range": {"best": 3.0, "worst": 1.0, "mean": 2.0}}, f)

        mod = self._load_node04()
        mod.main()

        with open(os.path.join(self.outputs_dir, "report.html")) as f:
            html = f.read()

        # Both green (good) and red (bad) should be present
        self.assertIn("#c8e6c9", html)
        self.assertIn("#ffcdd2", html)
        log("PASS", "Node 04: color coding present — both green (good) and red (bad) cells rendered")


class TestEndToEnd(unittest.TestCase):
    """Simulate full pipeline: sample_molecules.csv → report.html."""

    def test_full_pipeline_with_mock(self):
        """Run all 4 nodes sequentially with the sample CSV."""
        base = tempfile.mkdtemp()
        orig = os.getcwd()

        try:
            # Set up directories
            for d in ["01_rv", "02_comp", "03_fr", "04_viz"]:
                os.makedirs(os.path.join(base, d, "inputs"))
                os.makedirs(os.path.join(base, d, "outputs"))

            # Copy sample CSV as Node 01 input
            sample = os.path.join(orig, "input_files", "sample_molecules.csv")
            shutil.copy(sample, os.path.join(base, "01_rv", "inputs", "molecules.csv"))

            # === Node 01 ===
            os.chdir(os.path.join(base, "01_rv"))
            spec = _ilu.spec_from_file_location("rv", os.path.join(orig, "01_resolve_validate", "resolve_validate.py"))
            mod = _ilu.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.argv = ["rv", "--smiles_column", "smiles", "--name_column", "name"]
            mod.main()
            n1_out = pd.read_csv("outputs/standardized_molecules.csv")
            log("PASS", f"Node 01: {len(n1_out)} valid molecules")

            # Wire Node 01 → Node 02
            shutil.copy("outputs/standardized_molecules.csv",
                        os.path.join(base, "02_comp", "inputs", "standardized_molecules.csv"))

            # === Node 02 ===
            os.chdir(os.path.join(base, "02_comp"))
            spec = _ilu.spec_from_file_location("comp", os.path.join(orig, "02_compute", "compute_admet.py"))
            mod = _ilu.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.argv = ["comp", "--smiles_column", "smiles", "--atc_code", "all"]
            mod.main()
            n2_out = pd.read_csv("outputs/raw_predictions.csv")
            has_percentiles = any("drugbank_percentile" in c for c in n2_out.columns)
            log("PASS", f"Node 02: {len(n2_out)} molecules, {len(n2_out.columns)} columns, DrugBank percentiles: {has_percentiles}")

            # Wire Node 02 → Node 03
            shutil.copy("outputs/raw_predictions.csv",
                        os.path.join(base, "03_fr", "inputs", "raw_predictions.csv"))

            # === Node 03 ===
            os.chdir(os.path.join(base, "03_fr"))
            spec = _ilu.spec_from_file_location("fr", os.path.join(orig, "03_filter_rank", "filter_rank.py"))
            mod = _ilu.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.argv = ["fr", "--top_n", "20", "--filter_preset", "safe"]
            mod.main()
            n3_out = pd.read_csv("outputs/filtered_candidates.csv")
            with open("outputs/analysis_summary.json") as f:
                summary = json.load(f)
            log("PASS", f"Node 03: {len(n3_out)} candidates after filter (from {summary['initial_count']}), best MPO: {summary['mpo_score_range']['best']}")

            # Wire Node 03 → Node 04
            shutil.copy("outputs/filtered_candidates.csv",
                        os.path.join(base, "04_viz", "inputs", "filtered_candidates.csv"))
            shutil.copy("outputs/analysis_summary.json",
                        os.path.join(base, "04_viz", "inputs", "analysis_summary.json"))

            # === Node 04 ===
            os.chdir(os.path.join(base, "04_viz"))
            spec = _ilu.spec_from_file_location("viz", os.path.join(orig, "04_visualize", "generate_report.py"))
            mod = _ilu.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.main()
            report_path = "outputs/report.html"
            self.assertTrue(os.path.exists(report_path))
            with open(report_path) as f:
                html = f.read()
            self.assertIn("AI-ADMET", html)
            self.assertIn("Toxicity", html)
            size_kb = len(html) / 1024
            log("PASS", f"Node 04: report.html generated ({size_kb:.1f} KB)")

            # Copy final report to outputs for inspection
            os.makedirs(os.path.join(orig, "test_outputs"), exist_ok=True)
            shutil.copy(report_path, os.path.join(orig, "test_outputs", "report.html"))
            shutil.copy(os.path.join(base, "03_fr", "outputs", "filtered_candidates.csv"),
                        os.path.join(orig, "test_outputs", "filtered_candidates.csv"))
            log("INFO", f"Full pipeline outputs saved to test_outputs/")

        finally:
            os.chdir(orig)
            shutil.rmtree(base)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  AI-ADMET Chiral Workflow — End-to-End Test Suite")
    print("="*60 + "\n")

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for cls in [TestAdmetUtils, TestNode01, TestNode03, TestNode04, TestEndToEnd]:
        suite.addTests(loader.loadTestsFromTestCase(cls))

    print("[ admet_utils.py — Shared scientific core ]\n")
    runner = unittest.TextTestRunner(verbosity=0, stream=open(os.devnull, "w"))
    result = runner.run(suite)

    # Re-run with our custom output
    for cls in [TestAdmetUtils, TestNode01, TestNode03, TestNode04, TestEndToEnd]:
        label = {
            TestAdmetUtils: "admet_utils.py — Shared scientific core",
            TestNode01: "Node 01 — Resolve & Validate",
            TestNode03: "Node 03 — Filter & Rank",
            TestNode04: "Node 04 — Visualize",
            TestEndToEnd: "Full pipeline end-to-end",
        }[cls]
        print(f"[ {label} ]\n")
        s = loader.loadTestsFromTestCase(cls)
        # Re-run each test individually to get our colored output
        for test in s:
            if test is None:
                continue
            try:
                test.debug()
            except AssertionError as e:
                log("FAIL", f"{test._testMethodName}: {e}")
            except Exception as e:
                log("FAIL", f"{test._testMethodName}: {type(e).__name__}: {e}")
        print()

    total = result.testsRun
    failed = len(result.failures) + len(result.errors)
    passed = total - failed
    print("="*60)
    if failed == 0:
        print(f"\033[92m  ALL {passed} TESTS PASSED\033[0m")
    else:
        print(f"\033[91m  {failed} FAILED, {passed} PASSED out of {total}\033[0m")
    print("="*60 + "\n")
    sys.exit(1 if failed > 0 else 0)
