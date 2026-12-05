"""config.json is the only declaration of this tool (no @tm decorators, see README): keep it consistent with the code
and with the limits the platform enforces (tamarind-website custom_tool_finetune.py at the contract pin)."""

import json
import re
from pathlib import Path

import pytest

import predictor as predictor_module
import train

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "config.json").read_text())
FINETUNE = CONFIG["finetune"]

MEMORY = {"8Gi", "12Gi", "24Gi", "32Gi", "48Gi", "64Gi", "90Gi", "96Gi", "180Gi"}
GPUS = {"T4", "L4", "L40S", "A100"}
RESERVED = {"model", "modelId", "baseModel", "trainingJob", "task"}
NAME_OK = re.compile(r"^[A-Za-z0-9_./:-]{1,100}$")
HP_OK = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def test_resources_are_platform_valid():
    assert CONFIG["gpuType"] in GPUS and CONFIG["memory"] in MEMORY and 1 <= CONFIG["cpu"] <= 8
    assert CONFIG["homeDiskGi"] <= 50
    predictor = FINETUNE["predictor"]
    assert predictor["gpuType"] in GPUS and predictor["memory"] in MEMORY
    assert 0 < FINETUNE["timeoutHours"] <= 24


def test_hyperparameters_match_the_built_in_form_and_the_code_defaults():
    hp = FINETUNE["hyperparameters"]
    assert set(hp) == set(train.DEFAULTS) and len(hp) <= 50
    for name, spec in hp.items():
        assert HP_OK.match(name)
        assert spec["default"] == train.DEFAULTS[name]
        assert spec["min"] == train.MINIMUMS[name]
    # job_settings.js at the pin: epochs 10 (min 1), samplesPerEpoch 500 (min 1), learningRate 1e-4 (min 0)
    assert (hp["epochs"]["default"], hp["samplesPerEpoch"]["default"], hp["learningRate"]["default"]) == (10, 500, 1e-4)


def test_objective_and_plots_name_logged_metrics():
    import tm_hooks

    assert (FINETUNE["objective"]["metric"], FINETUNE["objective"]["mode"]) == tm_hooks.OBJECTIVE
    assert NAME_OK.match(FINETUNE["objective"]["metric"])
    assert len(FINETUNE["plots"]) <= 12
    for plot in FINETUNE["plots"]:
        assert NAME_OK.match(plot["metric"])
        if plot["type"] == "scatter":
            assert plot["x"] in FINETUNE["hyperparameters"]


def test_predictor_inputs_are_valid_and_unreserved():
    names = [i["name"] for i in FINETUNE["predictor"]["inputs"]]
    assert len(names) == len(set(names))
    assert not RESERVED & set(names)
    assert not RESERVED & (set(FINETUNE["hyperparameters"]) | {i["name"] for i in CONFIG["inputs"]})
    for entry in FINETUNE["predictor"]["inputs"]:
        assert entry["type"] in {"file", "pdb", "sdf", "sequence", "smiles", "text", "number", "boolean", "dropdown"}
        if entry["type"] == "file":
            assert entry["extension"]
        if entry["type"] == "dropdown":
            assert entry["default"] in entry["options"]


def test_training_inputs_do_not_use_the_name_the_platform_reserves_for_its_msa_staging():
    """Staging 2026-12-03: a custom tool's job that carries `a3mFiles` goes through the platform's MSA staging
    (tamarind-utils get_inputs.stage_custom_msas), which refuses it without a `sequence` setting; the orchestrator then
    exits before /shared/env without stopping the job, and T2 re-enqueues it until the retries are spent."""
    assert "a3mFiles" not in {i["name"] for i in CONFIG["inputs"]}
    assert "trainingMsaFiles" in {i["name"] for i in CONFIG["inputs"]}


def test_produced_outputs_paths_are_valid_and_the_primary_csv_is_predictions():
    pattern = re.compile(r"^[A-Za-z0-9_\-*?][A-Za-z0-9._\-*?]*(?:/[A-Za-z0-9_\-*?][A-Za-z0-9._\-*?]*)*$")
    outputs = FINETUNE["predictor"]["producedOutputs"]
    for entry in outputs:
        assert pattern.match(entry["path"]), entry["path"]
    primary = [o for o in outputs if o.get("primary")]
    assert [o["path"] for o in primary] == ["predictions.csv"]
    import predictor

    assert {c["name"] for c in primary[0]["columns"]} == {predictor.PRED_COLUMN, predictor.PROB_COLUMN, predictor.KCAL_COLUMN}


@pytest.mark.parametrize(("output_type", "extension"), sorted(predictor_module.OUTPUT_FORMATS.items()))
def test_every_accepted_output_type_has_its_poses_declared(output_type, extension):
    """`outputType` pdb or mmcif both reach boltz; poses are only returned to the user when a produced output matches them."""
    paths = [o["path"] for o in FINETUNE["predictor"]["producedOutputs"] if o["type"] == "pdb"]
    assert f"predictions/result/result_model_*.{extension}" in paths, (output_type, paths)


def test_no_tm_decorators_so_the_build_does_not_compare_the_block_with_them():
    """tamarind-website custom_tool_finetune_compile.reconcile refuses a hand-written block that differs from the
    decorators' block; the file-returning predictor can only be declared by hand, so no @tm decorator may appear."""
    for path in ROOT.glob("*.py"):
        text = path.read_text()
        assert not re.search(r"^\s*@(tm|tamarind)\.(training_run|predictor|evaluator|splitter)\b", text, re.MULTILINE), path.name


@pytest.mark.parametrize("name", ["Dockerfile", "run.sh", "config.json", "train.py", "predictor.py", "tm_track.py"])
def test_files_the_platform_needs_exist(name):
    assert (ROOT / name).is_file()


def test_the_run_names_its_user_so_boltz_can_start_without_a_passwd_entry():
    """`import boltz.main` pulls in torch._dynamo, whose default_cache_dir() calls getpass.getuser(). The EKS
    cluster runs the pod as uid 1000 with no /etc/passwd entry, so that raised `KeyError: getpwuid(): uid not
    found: 1000` and killed every prediction before any model work. getpass reads these env names before it
    consults pwd, so naming the user is what makes it work at any uid. Asserted in BOTH places because the
    predictor spawns `boltz predict` as a subprocess: the value has to be in the environment, not in-process."""
    # Join line continuations so a multi-line ENV reads as one instruction.
    dockerfile = (ROOT / "Dockerfile").read_text().replace("\\\n", " ")
    run_sh = (ROOT / "run.sh").read_text()
    for var in ("USER", "LOGNAME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        assert re.search(rf"^ENV .*\b{var}=", dockerfile, re.MULTILINE), f"Dockerfile does not set {var}"
        assert re.search(rf"^export .*\b{var}=", run_sh, re.MULTILINE), f"run.sh does not re-export {var}"
    # An existing value must win, so a runner that sets a real user or cache dir is not overridden.
    assert 'USER="${USER:-' in run_sh and 'TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-' in run_sh
