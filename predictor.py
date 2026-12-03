"""Predictor for models trained by this tool: Boltz-2 protein-ligand affinity with a finetuned affinity head.

Port of the built-in boltz-affinity-inference (tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8:
run_scripts/run_boltz_affinity.py `inference()`, :186-229; get_inputs.py `boltz_affinity_inference`, :41659-41717;
process_outputs.py `process_boltz_affinity_inference`, :27885-27896). One complex per call: `boltz predict` runs the
structure pass with the baked boltz2_conf.ckpt and the affinity pass with the finetuned checkpoint from the model.

Outputs (as the built-in job wrote them):
  predictions.csv                           one row: the affinity columns of the built-in metrics.csv
  predictions/result/*                      poses (result_model_<rank>.pdb), confidence_*.json, plddt/pae/pde .npz,
                                            affinity_result.json, result.yaml (declared in config.json producedOutputs)

The affinity is NOT deterministic: neither the built-in wrapper nor `boltz predict` seeds anything, and this port does
not either (two identical calls give different poses and affinities).

Models trained by this tool only; Boltz-2's own pretrained affinity head stays on the built-in `boltz` tool.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import tamarind as tm

from boltz_affinity_prep import TamarindInputError, build_inference_yaml
from platform_io import as_path_list, input_value, inputs_json

BOLTZ_CACHE = Path(os.environ.get("BOLTZ_CACHE", "/opt/boltz-cache"))
CHECKPOINT_FILE = "boltz2_aff.ckpt"

# `boltz predict --output_format` choices (click.Choice in upstream main.py) and the extension of the pose files each one writes.
OUTPUT_FORMATS = {"pdb": "pdb", "mmcif": "cif"}

PRED_COLUMN = "affinity_pred_value (log10(IC50))"
PROB_COLUMN = "Binding Probability"
KCAL_COLUMN = "pIC50 Binding Affinity (kcal/mol)"


def run_boltz_predict(yaml_path: Path, out_dir: Path, checkpoint: Path, num_samples: int, output_type: str,
                      num_recycles: str | None) -> None:
    """`boltz predict result.yaml --affinity_checkpoint <finetuned>`, exactly the built-in command."""
    cmd = [
        "boltz", "predict", str(yaml_path),
        "--out_dir", str(out_dir),
        "--affinity_checkpoint", str(checkpoint),
        "--diffusion_samples", str(num_samples),
        "--output_format", output_type,
        "--cache", str(BOLTZ_CACHE),
        "--write_full_pae", "--write_full_pde",
    ]
    if num_recycles:
        cmd += ["--recycling_steps", str(num_recycles)]
    print(f"[boltz-affinity] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


def collect_outputs(results_root: Path, yaml_path: Path, destination: Path) -> None:
    """Move the affinity + structure outputs flat into `destination` (out/predictions/result in the built-in job)."""
    preds = list(results_root.glob("boltz_results_*/predictions/*"))
    if not preds:
        raise RuntimeError(f"No predictions produced under {results_root}.")
    destination.mkdir(parents=True, exist_ok=True)
    for pred_dir in preds:
        for f in pred_dir.iterdir():
            if f.is_file():
                shutil.move(str(f), str(destination / f.name))
    shutil.copy(yaml_path, destination / "result.yaml")


def check_output_type(value) -> str:
    """`outputType` (not a form field, as in the built-in tool, but honoured when supplied): pdb or mmcif, the formats boltz writes
    and config.json declares as poses. Anything else would otherwise reach `boltz predict` as a bad CLI choice after the YAML work."""
    text = str(value).strip()
    if text not in OUTPUT_FORMATS:
        raise TamarindInputError(f"outputType must be one of {', '.join(OUTPUT_FORMATS)} (got {text!r}).")
    return text


def affinity_row(affinity: dict) -> dict:
    """The built-in metrics.csv row (process_outputs.py:27885-27894)."""
    pred = affinity.get("affinity_pred_value")
    row = {PRED_COLUMN: pred, PROB_COLUMN: affinity.get("affinity_probability_binary")}
    if pred is not None:
        row[KCAL_COLUMN] = -1 * (6 - pred) * 1.364
    return row


class BoltzAffinityPredictor:
    def load(self, artifact_dir) -> None:
        """artifact_dir is the ONE registered directory: boltz2_aff.ckpt (a full Lightning checkpoint) and
        tamarind_sidecar.json. The base structure model and the CCD library are baked in the image."""
        directory = Path(artifact_dir)
        self.checkpoint = directory / CHECKPOINT_FILE
        if not self.checkpoint.is_file():
            found = sorted(directory.glob("*.ckpt"))
            if len(found) != 1:
                raise FileNotFoundError(f"{directory} holds no {CHECKPOINT_FILE} (found {[p.name for p in found]})")
            self.checkpoint = found[0]
        self.sidecar = {}
        sidecar = directory / "tamarind_sidecar.json"
        if sidecar.is_file():
            self.sidecar = json.loads(sidecar.read_text())

    def predict(self, inputs):
        inputs = {**inputs_json(), **(inputs or {})}
        settings = {
            "sequence": input_value("sequence", inputs, ""),
            "ligands": input_value("ligands", inputs, ""),
            "ligandType": input_value("ligandType", inputs, ""),
            "binderChain": input_value("binderChain", inputs, ""),
        }
        if isinstance(settings["ligandType"], str) and settings["ligandType"].lower().startswith("auto"):
            settings["ligandType"] = ""
        a3m_paths = as_path_list(input_value("a3mFiles", inputs))
        num_samples = int(float(input_value("numSamples", inputs, 5)))
        output_type = check_output_type(input_value("outputType", inputs, "pdb"))
        num_recycles = input_value("numRecycles", inputs)

        work = Path(os.environ.get("BOLTZ_WORK_DIR") or tempfile.mkdtemp(prefix="boltz-affinity-predict-"))
        work.mkdir(parents=True, exist_ok=True)
        yaml_path = work / "result.yaml"
        build_inference_yaml(settings, a3m_paths, yaml_path, work)

        out_dir = work / "boltz_aff_out"
        run_boltz_predict(yaml_path, out_dir, self.checkpoint, num_samples, output_type, num_recycles)

        destination = tm.run_dir() / "predictions" / "result"
        collect_outputs(out_dir, yaml_path, destination)
        affinity_file = destination / "affinity_result.json"
        if not affinity_file.is_file():
            # The built-in job fails the same way: affinity_result.json IS the deliverable.
            raise RuntimeError("No affinity_result.json produced; the affinity prediction failed. See the log above.")
        affinity = json.loads(affinity_file.read_text())
        print(f"[boltz-affinity-inference] outputs in {destination}", file=sys.stderr, flush=True)
        return [affinity_row(affinity)]


__all__ = ["BoltzAffinityPredictor", "TamarindInputError"]
