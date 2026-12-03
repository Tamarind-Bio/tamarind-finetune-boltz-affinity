"""Fixtures are generated here, in code: example and test data files are never committed to this repo."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"

# Synthetic: the layout of a training table, not measurements.
TABLE_ROWS = [
    (UBIQUITIN, "CC(=O)Oc1ccccc1C(=O)O", 1.2, "smiles"),
    (UBIQUITIN, "CC(=O)Nc1ccc(O)cc1", 0.4, "smiles"),
    (UBIQUITIN, "Cn1cnc2c1c(=O)n(C)c(=O)n2C", -0.6, "smiles"),
    (UBIQUITIN, "ATP", 2.0, "ccd"),
]


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "training_table.csv"
    lines = ["protein,ligand,affinity,ligand_type"] + [",".join(str(c) for c in row) for row in TABLE_ROWS]
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def a3m(tmp_path):
    path = tmp_path / "ubiquitin.a3m"
    path.write_text(f">query\n{UBIQUITIN}\n>hit_1\n{UBIQUITIN}\n")
    return path
