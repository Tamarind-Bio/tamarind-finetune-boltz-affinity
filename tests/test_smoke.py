"""CPU smoke: the REAL train.py main() and the REAL predictor, then the conformance checker.

What is real: table -> YAML preparation, a3m matching, hyperparameter handling, the paths config written from an
upstream-shaped config directory, the subprocess call of the trainer with the overrides the built-in tool passes, the
tm_hooks callbacks inside a real pytorch_lightning Trainer (metrics.jsonl, checkpoints.jsonl, tm.log_dataset, sidecar,
a complete checkpoint directory), the predictor class run through the SDK's own predict() runner, the `boltz` command line
the predictor builds, and the output collection.
What is stubbed (needs a GPU and the 2 GB Boltz-2 weights): `boltz predict --write_embeddings` and data_collector.py
(skipped), the Boltz-2 LightningModule (dev/stub_trainv2.py trains a 5-parameter linear model through the same
build_callbacks() call vendor/trainv2.py makes), and the `boltz` executable the predictor calls (a fake script that writes
Boltz's output layout and asserts it was handed the finetuned checkpoint).
Skipped when torch / pytorch_lightning are not installed (CI installs neither).
"""

import ast
import fnmatch
import importlib.util
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
pytest.importorskip("pytorch_lightning")
pytest.importorskip("torch")

from conftest import UBIQUITIN

import predictor
import train

FAKE_BOLTZ = """#!{python}
import json, sys
from pathlib import Path
args = sys.argv[1:]
assert args[0] == "predict", args
opt = {{args[i]: args[i + 1] for i in range(2, len(args) - 1) if args[i].startswith("--")}}
ckpt = Path(opt["--affinity_checkpoint"])
assert ckpt.is_file() and ckpt.name == "boltz2_aff.ckpt", ckpt
assert opt["--diffusion_samples"] == "5" and opt["--output_format"] == "{fmt}"
assert "--write_full_pae" in args and "--write_full_pde" in args
pred = Path(opt["--out_dir"]) / "boltz_results_result" / "predictions" / "result"
pred.mkdir(parents=True)
for rank in range(5):
    (pred / f"result_model_{{rank}}.{ext}").write_text("ATOM\\n")
    (pred / f"confidence_result_model_{{rank}}.json").write_text(json.dumps({{"confidence_score": 0.5}}))
(pred / "pre_affinity_result.npz").write_bytes(b"x")
(pred / "affinity_result.json").write_text(json.dumps({{"affinity_pred_value": 1.5, "affinity_probability_binary": 0.25}}))
"""


def load_checker():
    spec = importlib.util.spec_from_file_location("check_conformance", ROOT / "dev" / "check_conformance.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run_dir(tmp_path, monkeypatch, table, a3m):
    run = tmp_path / "run"
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(run))
    monkeypatch.delenv("TAMARIND_HYPERPARAMETERS", raising=False)
    monkeypatch.setenv("TAMARIND_INPUTS_FILE", str(tmp_path / "no-inputs.json"))
    monkeypatch.setenv("BOLTZ_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("epochs", "3")
    monkeypatch.setenv("samplesPerEpoch", "40")
    monkeypatch.setenv("trainingDataFile", json.dumps([str(table)]))  # a one-element array: the list shape must be unwrapped
    monkeypatch.setenv("trainingMsaFiles", json.dumps([str(a3m)]))
    monkeypatch.chdir(ROOT)

    upstream = tmp_path / "upstream"
    config = upstream / "scripts" / "train" / "config_aff"
    (config / "paths").mkdir(parents=True)
    (config / "config.yaml").write_text("defaults:\n  - paths: local\n")
    (config / "paths" / "example.yaml").write_text("pretrained: /path\n")
    monkeypatch.setattr(train, "UPSTREAM", upstream)
    monkeypatch.setattr(train, "TRAINV2", ROOT / "dev" / "stub_trainv2.py")
    steps = []
    monkeypatch.setattr(train, "embed_complexes", lambda yaml_dir, embed_dir: steps.append(("embed", len(list(yaml_dir.glob("*.yaml"))))))
    monkeypatch.setattr(train, "collect_embeddings", lambda yaml_dir, embed_dir: steps.append(("collect", 0)))
    return run, steps


def test_training_run_reports_what_the_platform_reads(run_dir):
    run, steps = run_dir
    train.main()

    assert steps == [("embed", 4), ("collect", 0)]
    local = (Path(os.environ["BOLTZ_WORK_DIR"]) / "config_aff" / "paths" / "local.yaml").read_text()
    assert "split_file: null" in local and "samples_per_epoch: 40" in local and "boltz2_aff.ckpt" in local

    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    names = {k for m in metrics for k in m if k not in ("step", "time")}
    assert {"train/loss", "train/affinity_loss_model1", "train/lr", "train/loss_epoch", "epoch"} <= names
    # one point per optimizer step, not one per batch (16 batches share a global_step)
    steps_logged = [m["step"] for m in metrics if "train/loss" in m]
    assert len(steps_logged) == len(set(steps_logged))
    epoch_points = [m for m in metrics if "train/loss_epoch" in m and m.get("step") is not None]
    # three epochs, plus the duplicate point log_final writes at the best step so the model card carries the metric
    assert len({m["step"] for m in epoch_points}) == 3 and len(epoch_points) == 4
    assert any("final/train/loss_epoch" in m and "step" not in m for m in metrics)  # summary line

    datasets = [json.loads(line) for line in (run / "datasets.jsonl").read_text().splitlines()]
    assert [(d["role"], d["rows"], d["name"]) for d in datasets] == [("train", 4, "training table")]

    records = [json.loads(line) for line in (run / "checkpoints.jsonl").read_text().splitlines()]
    assert records and all("train/loss_epoch" in r["metrics"] for r in records)
    checker = load_checker()
    chosen_dir, _ = checker.chosen_checkpoint(records, ("train/loss_epoch", "min"), run)
    chosen = Path(chosen_dir)
    assert (chosen / "boltz2_aff.ckpt").stat().st_size > 0
    sidecar = json.loads((chosen / "tamarind_sidecar.json").read_text())
    assert sidecar["baseModel"] == "boltz2" and sidecar["hyperparameters"] == {
        "epochs": 3, "samplesPerEpoch": 40, "learningRate": 1e-4}

    done = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run), "--objective", "train/loss_epoch:min",
         "--require-file", "tamarind_sidecar.json", "--require-file", "boltz2_aff.ckpt"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("output_type", ["pdb", "mmcif"])
def test_predictor_serves_the_registered_directory(run_dir, tmp_path, monkeypatch, output_type):
    run, _ = run_dir
    train.main()
    records = [json.loads(line) for line in (run / "checkpoints.jsonl").read_text().splitlines()]
    weights, _ = load_checker().chosen_checkpoint(records, ("train/loss_epoch", "min"), run)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    boltz = bin_dir / "boltz"
    boltz.write_text(FAKE_BOLTZ.format(python=sys.executable, fmt=output_type, ext=predictor.OUTPUT_FORMATS[output_type]))
    boltz.chmod(boltz.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "predict-run"))

    from tamarind.finetune import predict as sdk_predict

    out = tmp_path / "predictions.csv"
    inputs = {"sequence": UBIQUITIN, "ligands": "CC(=O)Nc1ccc(O)cc1", "ligandType": "Auto-detect", "outputType": output_type}
    sdk_predict.run(predictor.BoltzAffinityPredictor, weights_dir=weights, inputs=inputs, out=out)

    lines = out.read_text().splitlines()
    assert lines[0] == "affinity_pred_value (log10(IC50)),Binding Probability,pIC50 Binding Affinity (kcal/mol)"
    value, prob, kcal = (float(x) for x in lines[1].split(","))
    assert (value, prob) == (1.5, 0.25) and kcal == pytest.approx(-1 * (6 - 1.5) * 1.364)
    result = tmp_path / "predict-run" / "predictions" / "result"
    ext = predictor.OUTPUT_FORMATS[output_type]
    assert sorted(p.name for p in result.glob("result_model_*")) == [f"result_model_{r}.{ext}" for r in range(5)]
    # every pose the predictor writes is matched by a produced output config.json declares (else the platform never returns it)
    declared = [o["path"] for o in json.loads((ROOT / "config.json").read_text())["finetune"]["predictor"]["producedOutputs"]]
    for pose in result.glob("result_model_*"):
        assert any(fnmatch.fnmatch(f"predictions/result/{pose.name}", pattern) for pattern in declared), pose.name
    assert (result / "affinity_result.json").is_file() and (result / "result.yaml").is_file()

    done = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run), "--objective", "train/loss_epoch:min",
         "--predictions", str(out), "--columns", "Binding Probability"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert "Binding Probability" in done.stdout and "FAIL  predictions" not in done.stdout


def test_a_missing_affinity_json_fails_the_prediction(run_dir, tmp_path, monkeypatch):
    run, _ = run_dir
    train.main()
    records = [json.loads(line) for line in (run / "checkpoints.jsonl").read_text().splitlines()]
    weights, _ = load_checker().chosen_checkpoint(records, ("train/loss_epoch", "min"), run)
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "predict-run"))

    def no_affinity(yaml_path, out_dir, checkpoint, *args):
        pred = out_dir / "boltz_results_result" / "predictions" / "result"
        pred.mkdir(parents=True)
        (pred / "result_model_0.pdb").write_text("ATOM\n")

    monkeypatch.setattr(predictor, "run_boltz_predict", no_affinity)
    model = predictor.BoltzAffinityPredictor()
    model.load(weights)
    with pytest.raises(RuntimeError, match="affinity_result.json"):
        model.predict({"sequence": UBIQUITIN, "ligands": "CCO"})


def test_the_vendored_trainer_differs_from_upstream_by_one_call_before_the_trainer_is_built():
    source = (ROOT / "vendor" / "trainv2.py").read_text()
    ast.parse(source)
    patch = 'callbacks = callbacks + build_callbacks(module="pytorch_lightning")'
    assert source.count(patch) == 1 and source.count("from tm_hooks import build_callbacks") == 1
    assert source.index(patch) < source.index("loggers = []") < source.index("pl.Trainer(")
    assert "callbacks=callbacks," in source[source.index("pl.Trainer("):]
