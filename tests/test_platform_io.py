"""How inputs reach the script: the one-file shapes and the outputType choices."""

import json

import pytest

import predictor
from boltz_affinity_prep import TamarindInputError
from platform_io import single_path


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("/app/inputs/trainingDataFile.csv", "/app/inputs/trainingDataFile.csv"),  # a single-file input: a path
        (["/app/inputs/a.csv"], "/app/inputs/a.csv"),  # a one-element list
        (json.dumps(["/app/inputs/a.csv"]), "/app/inputs/a.csv"),  # a JSON array, the shape a list input is staged in
        ("['/app/inputs/a.csv']", "/app/inputs/a.csv"),  # its Python repr
        (None, None),
        ("", None),
        ("None", None),
        ([], None),
    ],
)
def test_single_path_unwraps_every_shape_a_file_input_can_arrive_in(value, expected):
    assert single_path(value) == expected


def test_single_path_refuses_several_files_with_the_callers_error():
    with pytest.raises(TamarindInputError, match="expected one file, got 2"):
        single_path(json.dumps(["/a.csv", "/b.csv"]), "trainingDataFile", TamarindInputError)


@pytest.mark.parametrize(("value", "ok"), [("pdb", True), ("mmcif", True), (" mmcif ", True), ("cif", False), ("PDB", False), ("npz", False)])
def test_output_type_is_one_of_the_boltz_cli_choices(value, ok):
    if ok:
        assert predictor.check_output_type(value) == value.strip()
    else:
        with pytest.raises(TamarindInputError, match="outputType must be one of pdb, mmcif"):
            predictor.check_output_type(value)


def test_predict_refuses_a_bad_output_type_before_any_boltz_work(tmp_path):
    (tmp_path / "boltz2_aff.ckpt").write_bytes(b"x")
    model = predictor.BoltzAffinityPredictor()
    model.load(tmp_path)
    with pytest.raises(TamarindInputError, match="outputType must be one of"):
        model.predict({"sequence": "MQIF", "ligands": "CCO", "outputType": "tiff"})
