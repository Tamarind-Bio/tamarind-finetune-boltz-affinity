"""Boltz-2 affinity-head finetuning, reporting through tm_track.

Port of the built-in boltz-affinity-finetune (tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8:
run_scripts/run_boltz_affinity.py `finetune()`, :104-183, and get_inputs.py `boltz_affinity_finetune`, :41521-41657).
Same four steps over the same upstream trainer (molecularinformatics/Boltz2_affinity @ bc06a0bf, MIT):

  1. `boltz predict --write_embeddings` over one YAML per table row
  2. scripts/process/data_collector.py
  3. a paths config for Hydra (written to a writable copy of the upstream config directory)
  4. vendor/trainv2.py (upstream scripts/train/trainv2.py plus ONE patch: it appends tm_hooks.build_callbacks())

This repo has no @tm decorators on purpose: the predictor hands structure files back, which can only be declared in a
hand-written `finetune` block in config.json (see README, "Why no decorators"). `python train.py` therefore switches
itself on TAMARIND_MODE=predict, as @tm.training_run would.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import tamarind as tm

import tm_track
from boltz_affinity_prep import TamarindInputError, prepare_training_set
from platform_io import as_path_list, input_value, single_path

ROOT = Path(__file__).resolve().parent

UPSTREAM = Path(os.environ.get("BOLTZ_UPSTREAM", "/opt/boltz-affinity"))
BOLTZ_CACHE = Path(os.environ.get("BOLTZ_CACHE", "/opt/boltz-cache"))
TRAINV2 = ROOT / "vendor" / "trainv2.py"

# The hyperparameters, as declared in config.json (finetune.hyperparameters). tests/test_config.py keeps them equal.
DEFAULTS = {"epochs": 10, "samplesPerEpoch": 500, "learningRate": 1e-4}
MINIMUMS = {"epochs": 1, "samplesPerEpoch": 1, "learningRate": 0.0}
# config_aff/config.yaml `trainer.accumulate_grad_batches`: one optimizer step per 16 batches (batch size 1).
ACCUMULATE_GRAD_BATCHES = 16
SIDECAR_BASE_MODEL = "boltz2"


# ------------------------------------------------------------------------------------------------ settings

def read_hyperparameters() -> dict:
    """The run's hyperparameters, typed: the platform's file first, then an environment variable of the same name,
    then the default. (Without @tm decorators tm.hyperparameters() has no declared defaults to fall back on.)"""
    loaded = {}
    try:
        loaded = tm.hyperparameters() or {}
    except Exception as exc:  # noqa: BLE001
        print(f"[boltz-affinity] could not read the hyperparameter file: {exc}", file=sys.stderr)
    values = {}
    for name, default in DEFAULTS.items():
        raw = loaded.get(name)
        if raw in (None, "", "None"):
            raw = os.environ.get(name)
        if raw in (None, "", "None"):
            raw = default
        number = float(raw)
        if not math.isfinite(number) or number < MINIMUMS[name]:
            raise ValueError(f"{name} must be at least {MINIMUMS[name]}, got {raw!r}")
        values[name] = float(number) if isinstance(default, float) else int(number)
    return values


# ------------------------------------------------------------------------------------------------ the pipeline

def stream(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> None:
    """Run a subprocess, streaming combined stdout/stderr to the console (the job log)."""
    print(f"[boltz-affinity] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd, cwd=str(cwd) if cwd else None, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


def report_msa_matches(yaml_paths) -> None:
    """Print which protein chains got a precomputed MSA vs single-sequence (read back off the YAMLs)."""
    import yaml

    n_msa = n_single = 0
    for yp in sorted(yaml_paths):
        try:
            d = yaml.safe_load(Path(yp).read_text()) or {}
        except Exception:  # noqa: BLE001, S112
            continue
        for s in d.get("sequences", []):
            prot = s.get("protein")
            if not prot:
                continue
            seq = str(prot.get("sequence", ""))
            tag = f"{seq[:10]}...{seq[-6:]} ({len(seq)}aa)" if len(seq) > 16 else seq
            msa = prot.get("msa", "empty")
            if msa and msa != "empty":
                n_msa += 1
                print(f"[boltz-affinity] MSA  {Path(yp).name}: protein {tag} -> {os.path.basename(str(msa))}", flush=True)
            else:
                n_single += 1
                print(f"[boltz-affinity] MSA  {Path(yp).name}: protein {tag} -> single-sequence (no a3m matched)", flush=True)
    print(f"[boltz-affinity] MSA summary: {n_msa} chain(s) with precomputed MSA, {n_single} single-sequence", flush=True)


def embed_complexes(yaml_dir: Path, embed_dir: Path) -> None:
    """Step 1: full Boltz-2 inference + embedding dump over all complexes. MSAs come from the uploaded a3m files
    (injected into the YAMLs); no --use_msa_server."""
    embed_dir.mkdir(parents=True, exist_ok=True)
    stream([
        "boltz", "predict", str(yaml_dir),
        "--out_dir", str(embed_dir),
        "--model", "boltz2",
        "--write_embeddings",
        "--devices", "1",
        "--recycling_steps", "5",
        "--sampling_steps", "200",
        "--diffusion_samples", "5",
        "--cache", str(BOLTZ_CACHE),
    ])


def collect_embeddings(yaml_dir: Path, embed_dir: Path) -> None:
    """Step 2: consolidate embeddings + structures + msa + mols + yamls into embed_dir/consolidated."""
    stream([sys.executable, str(UPSTREAM / "scripts/process/data_collector.py"), str(embed_dir), str(yaml_dir)])


def write_paths_config(work: Path, embed_dir: Path, train_out: Path, samples_per_epoch: int) -> Path:
    """Step 3: the Hydra paths group. The built-in tool wrote paths/local.yaml into the upstream checkout; here the
    config directory is copied to a writable place first (the image's /opt is not assumed writable)."""
    config_dir = work / "config_aff"
    shutil.rmtree(config_dir, ignore_errors=True)
    shutil.copytree(UPSTREAM / "scripts/train/config_aff", config_dir)
    train_out.mkdir(parents=True, exist_ok=True)
    local_yaml = config_dir / "paths" / "local.yaml"
    local_yaml.write_text(
        f"pretrained: {BOLTZ_CACHE / 'boltz2_aff.ckpt'}\n"
        f"base_dir: {embed_dir}\n"
        f"mol_dir: {BOLTZ_CACHE / 'mols'}\n"
        f"output_dir: {train_out}\n"
        f"split_file: null\n"
        f"samples_per_epoch: {samples_per_epoch}\n"
    )
    print(f"[boltz-affinity-finetune] wrote {local_yaml}", flush=True)
    return config_dir / "config.yaml"


def train_heads(config_yaml: Path, hp: dict, sidecar: dict) -> None:
    """Step 4: train the affinity heads only (trunk/diffusion/confidence frozen) through vendor/trainv2.py."""
    total_steps = hp["epochs"] * math.ceil(hp["samplesPerEpoch"] / ACCUMULATE_GRAD_BATCHES)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT), env.get("PYTHONPATH", "")) if p)
    env["WANDB_MODE"] = "disabled"
    env["BOLTZ_TM_SIDECAR"] = json.dumps(sidecar)
    env["BOLTZ_TM_TOTAL_STEPS"] = str(total_steps)
    stream([
        sys.executable, str(TRAINV2), str(config_yaml),
        "wandb=null",
        # Upstream's affinity head only pads the precomputed pair embedding when the cropper shrank the complex, so a
        # padded batch of an uncropped complex (protein under ~200 residues) dies on a 512-vs-N tensor mismatch.
        # Batch size is 1, so train unpadded, as upstream's own validation pass does.
        "data.pad_to_max_tokens=false",
        "data.pad_to_max_atoms=false",
        f"trainer.max_epochs={hp['epochs']}",
        f"data.samples_per_epoch={hp['samplesPerEpoch']}",
        f"model.training_args.max_lr={hp['learningRate']}",
        # Differs from the built-in tool: upstream's ModelCheckpoint(save_top_k=-1) keeps ~2 GB per epoch and only the
        # last one was shipped. The platform registers exactly one directory (the best tm.checkpoint), written by
        # tm_hooks, so upstream's own checkpointing is switched off.
        "disable_checkpoint=true",
    ], cwd=UPSTREAM, env=env)


def recorded_checkpoints() -> list[dict]:
    path = tm.run_dir() / "checkpoints.jsonl"
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return []
    return [json.loads(line) for line in lines if line.strip()]


# ------------------------------------------------------------------------------------------------ entry points

def main() -> None:
    hp = read_hyperparameters()
    work = Path(os.environ.get("BOLTZ_WORK_DIR") or Path(tempfile.gettempdir()) / "boltz-affinity-work")
    work.mkdir(parents=True, exist_ok=True)
    table = single_path(input_value("trainingDataFile"), "trainingDataFile", TamarindInputError)
    # Not named a3mFiles: the platform reserves that name on every custom tool for its own MSA staging, which needs a
    # `sequence` setting a training job does not have (staging 2026-12-03: the orchestrator exits before /shared/env).
    a3m = as_path_list(input_value("trainingMsaFiles"))

    yaml_dir = work / "training_data"
    n_complexes, rows = prepare_training_set(table, a3m, yaml_dir, work / "training_msas")
    # No held-out data exists in this tool (the built-in writes split_file: null): only the training rows are recorded.
    tm_track.log_dataset_safe(rows, "train", name="training table", key=["protein", "ligand", "affinity"])
    print(f"[boltz-affinity-finetune] {n_complexes} training complexes "
          f"(epochs={hp['epochs']}, samples_per_epoch={hp['samplesPerEpoch']}, lr={hp['learningRate']})", flush=True)
    report_msa_matches(list(yaml_dir.glob("*.yaml")))

    embed_dir = work / "inference_embeddings"
    embed_complexes(yaml_dir, embed_dir)
    collect_embeddings(yaml_dir, embed_dir)
    config_yaml = write_paths_config(work, embed_dir, work / "train_out", hp["samplesPerEpoch"])

    sidecar = {
        "baseModel": SIDECAR_BASE_MODEL,
        "checkpoint": "boltz2_aff.ckpt",
        "hyperparameters": hp,
        "numComplexes": n_complexes,
        "upstream": "molecularinformatics/Boltz2_affinity@bc06a0bf2446b6d6ec2953bcb1606a363a31d41d",
    }
    tm.base_model(SIDECAR_BASE_MODEL)  # the pretrained weights the heads start from (boltz2_aff.ckpt), as in the sidecar
    train_heads(config_yaml, hp, sidecar)

    if not recorded_checkpoints():
        raise RuntimeError("Training finished without recording a checkpoint; there is no model to register.")
    print("[boltz-affinity-finetune] done", flush=True)


if __name__ == "__main__":
    if tm.is_predicting():
        # What @tm.training_run does in prediction mode: serve the predictor class named by TAMARIND_PREDICTOR.
        from tamarind.finetune import predict as _predict

        _predict.run_from_environment()
    else:
        main()
