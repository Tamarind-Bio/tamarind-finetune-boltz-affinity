"""The data preparation ported from tamarind-utils get_inputs.py (no GPU, no Boltz)."""

import pandas as pd
import pytest
import yaml
from conftest import UBIQUITIN

import boltz_affinity_prep as prep


def test_table_becomes_one_yaml_per_row_with_the_a3m_joined_by_query_sequence(tmp_path, table, a3m):
    n, rows = prep.prepare_training_set(table, [a3m], tmp_path / "yaml", tmp_path / "msa")
    assert n == 4 and [r["affinity"] for r in rows] == [1.2, 0.4, -0.6, 2.0]
    first = yaml.safe_load((tmp_path / "yaml" / "complex_1.yaml").read_text())
    protein, ligand = first["sequences"]
    assert protein["protein"]["sequence"] == UBIQUITIN and protein["protein"]["msa"].endswith("uploaded_0.a3m")
    assert ligand["ligand"] == {"id": "B", "smiles": "CC(=O)Oc1ccccc1C(=O)O"}
    assert first["properties"] == [{"affinity": {"binder": "B", "value": 1.2}}]
    last = yaml.safe_load((tmp_path / "yaml" / "complex_4.yaml").read_text())
    assert last["sequences"][1]["ligand"] == {"id": "B", "ccd": "ATP"}  # the ligand_type column wins


def test_a_protein_without_a_matching_a3m_runs_single_sequence_and_says_so(tmp_path, table):
    logs = []
    prep.prepare_training_set(table, [], tmp_path / "yaml", tmp_path / "msa", log=logs.append)
    assert yaml.safe_load((tmp_path / "yaml" / "complex_1.yaml").read_text())["sequences"][0]["protein"]["msa"] == "empty"
    assert any("single-sequence" in line for line in logs)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (f"{UBIQUITIN}:{UBIQUITIN},CCO,1.0", "Multi-chain"),
        (f"{UBIQUITIN},CCO,9.5", "outside the expected"),
        (f"{UBIQUITIN},CCO,abc", "not a number"),
    ],
)
def test_bad_rows_are_refused_with_the_built_in_messages(tmp_path, row, message):
    table = tmp_path / "t.csv"
    table.write_text("protein,ligand,affinity\n" + row + "\n")
    with pytest.raises(prep.TamarindInputError, match=message):
        prep.prepare_training_set(table, [], tmp_path / "y", tmp_path / "m")


def test_blank_rows_are_skipped_and_an_empty_table_is_refused(tmp_path):
    table = tmp_path / "t.csv"
    table.write_text(f"Protein ,LIGAND,Affinity\n{UBIQUITIN},,1.0\n,CCO,1.0\n")
    with pytest.raises(prep.TamarindInputError, match="No usable rows"):
        prep.prepare_training_set(table, [], tmp_path / "y", tmp_path / "m")
    table.write_text("protein,ligand\nAAA,CCO\n")
    with pytest.raises(prep.TamarindInputError, match="missing required column 'affinity'"):
        prep.prepare_training_set(table, [], tmp_path / "y", tmp_path / "m")


@pytest.mark.parametrize(
    ("suffix", "code"),
    [
        ("csv", "NA"),  # the keep_default_na case (sodium)
        ("csv", "001"), ("csv", "007"), ("csv", "1E5"),  # all-numeric-looking: inferred as 1, 7, 100000.0 before the text dtype
        ("xlsx", "001"),  # a text cell already survived; this row runs the xlsx branch of the one reader (nrows=0 header, dtype)
    ],
)
def test_ccd_codes_survive_the_table_reader_literally(tmp_path, suffix, code):
    """Codex 4788678164 (P2): a ligand column that is all numeric-looking was inferred numeric ("001" -> 1, a different
    ligand). One row, so the whole column is the code: the shape pandas infers a dtype for."""
    table = tmp_path / f"t.{suffix}"
    rows = pd.DataFrame({"protein": [UBIQUITIN], "ligand": [code], "affinity": [1.0], "ligand_type": ["ccd"]})
    if suffix == "csv":
        rows.to_csv(table, index=False)
    else:
        rows.to_excel(table, index=False)
    prep.prepare_training_set(table, [], tmp_path / "y", tmp_path / "m")
    assert yaml.safe_load((tmp_path / "y" / "complex_1.yaml").read_text())["sequences"][1]["ligand"]["ccd"] == code


def test_inference_yaml_follows_the_built_in_builder(tmp_path, a3m):
    settings = {"sequence": f"{UBIQUITIN}:{UBIQUITIN}", "ligands": "CO:ATP", "ligandType": "ccd", "binderChain": ""}
    out = tmp_path / "result.yaml"
    d = prep.build_inference_yaml(settings, [a3m], out, tmp_path)
    kinds = [next(iter(s)) for s in d["sequences"]]
    assert kinds == ["protein", "protein", "ligand", "ligand"]
    assert [s["ligand"]["id"] for s in d["sequences"][2:]] == ["C", "D"]
    assert d["sequences"][2]["ligand"] == {"id": "C", "ccd": "CO"}  # explicit type: CO is a CCD code, not a SMILES
    assert d["properties"] == [{"affinity": {"binder": "C"}}]
    assert yaml.safe_load(out.read_text()) == d
    with pytest.raises(prep.TamarindInputError, match="No protein sequence"):
        prep.build_inference_yaml({"ligands": "CCO"}, [], out, tmp_path)
    with pytest.raises(prep.TamarindInputError, match="needs a ligand"):
        prep.build_inference_yaml({"sequence": UBIQUITIN}, [], out, tmp_path)


def test_binder_salt_is_reduced_to_the_parent_molecule(tmp_path):
    pytest.importorskip("rdkit")
    settings = {"sequence": UBIQUITIN, "ligands": ["CC(=O)Nc1ccc(O)cc1.Cl"], "ligandType": "smiles"}
    d = prep.build_inference_yaml(settings, [], tmp_path / "r.yaml", tmp_path)
    assert d["sequences"][1]["ligand"]["smiles"] == "CC(=O)Nc1ccc(O)cc1"
    with pytest.raises(prep.TamarindInputError, match="separate molecules"):
        prep.build_inference_yaml({**settings, "ligands": ["c1ccccc1.c1ccncc1"]}, [], tmp_path / "r.yaml", tmp_path)
