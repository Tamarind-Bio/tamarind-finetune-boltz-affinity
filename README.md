# Boltz-2 Affinity Finetuning

Finetune the Boltz-2 affinity head on your own protein-ligand table on Tamarind, watch the training loss live, compare
runs in Experiments, and predict affinity (and the complex structure) with the finetuned head. Open source; fork it to
change the training. It is a port of Tamarind's built-in Boltz-2 Protein-Ligand Affinity Finetuning and Boltz-2 Affinity
Inference tools, with the reporting the built-in trainer lacks.

## What it trains

The affinity heads of Boltz-2 (trunk, diffusion and confidence modules frozen), with the upstream
[Boltz2_affinity](https://github.com/molecularinformatics/Boltz2_affinity) trainer. Four steps, as in the built-in tool:
`boltz predict --write_embeddings` over one YAML per table row, `data_collector.py`, a Hydra paths config, then
`trainv2.py`.

Inputs:

* **Training Data** (`trainingDataFile`, `.csv` or `.xlsx`, required): one row per protein-ligand complex.
  Columns (case and spaces ignored): `protein` (one chain, standard amino acids; `:`-joined multi-chain cells are
  refused), `ligand` (a SMILES string or a CCD code), `affinity` (measured **log10(IC50 in uM)**, between -8 and 8;
  values outside are refused because a raw nM or M IC50 trains a silently miscalibrated head). Optional `ligand_type`
  (`smiles` or `ccd`) is authoritative over the SMILES-versus-CCD guess; set it for codes such as `CO`, `NA`, `NO` that are
  also valid SMILES. Rows with a blank protein, ligand or affinity are skipped. The protein, ligand and ligand_type columns
  are read as text, so a numeric-looking CCD code such as `001` keeps its leading zeros (the affinity column is read as
  numbers). Example:

  ```
  protein,ligand,affinity,ligand_type
  MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG,CC(=O)Nc1ccc(O)cc1,0.4,smiles
  ```
* **Precomputed MSAs** (`trainingMsaFiles`, `.a3m`, optional, several allowed): one per unique protein. Each is joined to the
  rows by its first (query) sequence, so file names and order do not matter. A protein with no matching a3m trains
  single-sequence (`msa: empty`) with a warning in the log. There is no MSA server.
  The training input is not called `a3mFiles` on purpose: the platform reserves that name on every custom tool for its own MSA
  staging, which needs a `sequence` setting that a training job does not have (the job would never start). The served
  predictor keeps `a3mFiles`, as it takes a `sequence`.

## Settings

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `epochs` | int, min 1 | 10 | Training epochs over the affinity heads |
| `samplesPerEpoch` | int, min 1 | 500 | Samples drawn per epoch. An "epoch" is this many random draws from the table, not a pass over it |
| `learningRate` | float, min 0 | 1e-4 | Max learning rate of the affinity-head optimizer (`model.training_args.max_lr`) |

Names, defaults and bounds are those of the built-in form. Fixed as upstream: batch size 1, `accumulate_grad_batches: 16`,
bf16-mixed, gradient clip 10, `random_seed: 43`. The run is stopped at 24 h (`timeoutHours`); like the built-in form
there is no upper bound on epochs, and the time per epoch has not been measured on a customer-sized table, so size
`epochs` and `samplesPerEpoch` for 24 h.

## What it reports

* **Live** (`metrics.jsonl`, one point per optimizer step): every `train/*` value the Boltz LightningModule logs
  (`train/loss`, `train/affinity_loss_model1`, `train/affinity_loss_model2`, `train/model1/affinity_{absolute,pairwise,
  binary,total}_loss` and the `model2` twins, `train/grad_norm`, `train/param_norm`, ...) and `train/lr`; at the end of
  every epoch `train/loss_epoch` (the mean of the epoch's `train/loss`) and `epoch`.
* **Objective: `train/loss_epoch`, lower is better. This tool has no held-out validation: ranked on the training signal.**
  The built-in tool writes `split_file: null`, so upstream trains on every record and never computes
  `val/affinity_pearson`; this tool does not invent a split. Runs of this tool therefore cannot be compared on held-out
  data, and a lower training loss is not evidence of a better affinity predictor.
* **Checkpoints**: at the end of every epoch whose `train/loss_epoch` beats the best so far, one checkpoint directory
  holding the complete artifact (below). The platform registers the best one as the model.
* **Datasets**: the kept table rows as the `train` set (`tm.log_dataset`). No validation or test set is recorded.
* **Final**: `final/train/loss_epoch` and `final/best_step`, also logged at the best checkpoint's step.

Artifact (one directory): `boltz2_aff.ckpt` (a full Lightning checkpoint, the format the built-in tool shipped as
`last.ckpt`; 4.25 GB measured on staging, 4,247,798,151 bytes) and `tamarind_sidecar.json` (base model, hyperparameters, row count, upstream commit).

## Serving the model

`predictor.py:BoltzAffinityPredictor`, same image. One complex per call, as the built-in inference tool:

| Input | Type | Meaning |
|---|---|---|
| `sequence` | sequence, required | Target protein; `:` between chains for a multimer |
| `ligands` | text, required | SMILES (or CCD codes), several ligands separated by `:` |
| `ligandType` | dropdown | `Auto-detect` (default), `SMILES`, `CCD` |
| `a3mFiles` | a3m files | One MSA per protein chain, matched by query sequence; otherwise single-sequence |
| `binderChain` | text | Defaults to the first ligand's chain |

Outputs: `predictions.csv` with one row, the columns of the built-in `metrics.csv`: `affinity_pred_value (log10(IC50))`,
`Binding Probability`, `pIC50 Binding Affinity (kcal/mol)` (= -(6 - pred) x 1.364); and, under `predictions/result/`, the
five Boltz poses `result_model_<rank>.pdb`, `confidence_result_model_<rank>.json`, the `plddt_`/`pae_`/`pde_` `.npz`
files, `affinity_result.json` and `result.yaml`, declared in `config.json` as `producedOutputs`.

**The affinity is not deterministic**: neither the built-in tool nor `boltz predict` seeds anything, and this port
does not either; two identical calls give different poses and different affinities.

`outputType` (not a form field, as in the built-in tool; honoured when supplied) is `pdb` (default) or `mmcif`; poses of either
format are declared in `config.json` and returned (`result_model_<rank>.pdb` or `.cif`); any other value is refused.

**The molecular-weight correction is off, as in the built-in tool.** Training uses the pinned configuration's
`affinity_mw_correction: true`, but `boltz predict` only turns it on with `--affinity_mw_correction` (default false, and the CLI value
overrides the one saved in the checkpoint). The built-in wrapper does not pass the flag, and neither does this predictor, so served
`affinity_pred_value`s skip the ligand-molecular-weight calibration the head was trained with. Not changed here because it changes
what every prediction returns.

Models trained by this tool only. The pretrained Boltz-2 affinity head stays on the built-in `boltz` tool.

## Differences from the built-in Tamarind tool

Only changes the platform forces or that tracking needs:

* **Memory 48Gi**: the built-in tool runs on 40Gi, which custom tools cannot declare. Run time is capped at 24 h
  (the built-in tool has no limit). Scratch disk is set to the 50 GiB maximum.
* **Upstream checkpointing is switched off** (`disable_checkpoint=true`). The built-in tool kept a ~2 GB Lightning
  checkpoint per epoch (`save_top_k: -1`) and shipped the last one. The platform registers exactly one directory, the best
  `tm.checkpoint`, which `tm_hooks.py` writes (a full `trainer.save_checkpoint`, loadable by `boltz predict
  --affinity_checkpoint`); the SDK keeps at most the best, the previous and the new one on disk (three 4.25 GB checkpoints fit the 50 GiB disk). Because there is no
  held-out data, "best" is the epoch with the lowest mean training loss, which is not necessarily the last epoch the
  built-in tool ships.
* **Reporting**: `vendor/trainv2.py` is upstream's file with one inserted call (`tm_hooks.build_callbacks`) before the
  Trainer is built. The built-in tool ran with `loggers=[]` and persisted nothing.
* The upstream config directory is copied to a scratch directory before `paths/local.yaml` is written, so nothing is
  written under `/opt`. Weights live in `/opt/boltz-cache` instead of `/root/.boltz`.
* The predictor does not carry the built-in API-only raw-YAML input (`inputFormat: yaml`); it takes the form fields.
  `numSamples` (default 5), `outputType` (default `pdb`) and `numRecycles` are read when supplied, as in the built-in
  runner, but are not form fields there either.

## Why no `@tm` decorators

The predictor returns structure files, and the SDK's `@tm.predictor` can only declare a CSV. Files are declared by hand
in `config.json` (`finetune.predictor.producedOutputs`). The build derives a `finetune` block from decorators when it finds
them and **refuses the build when a hand-written block differs from it**
(`custom_tool_finetune_compile.reconcile`, `FinetuneBlockStale`), so a repo with file outputs carries the whole block in
`config.json` and no decorators. `train.py` does what `@tm.training_run` would: in prediction mode
(`TAMARIND_MODE=predict`) it runs the predictor. `tests/test_config.py` keeps `config.json` and the code consistent.

## Upstream and licences

* Code: [molecularinformatics/Boltz2_affinity](https://github.com/molecularinformatics/Boltz2_affinity) @
  `bc06a0bf2446b6d6ec2953bcb1606a363a31d41d`, **MIT** (cloned in the image; `vendor/trainv2.py` is a copy of its
  `scripts/train/trainv2.py` plus the one patch; `boltz_affinity_prep.py` is vendored from Tamarind's `tamarind-utils`).
* Weights: [boltz-community/boltz-2](https://huggingface.co/boltz-community/boltz-2) at revision
  `6fdef46d763fee7fbb83ca5501ccceff43b85607` (`boltz2_conf.ckpt`, `boltz2_aff.ckpt`, `mols.tar`), MIT (Hugging Face
  licence tag), sha256-checked at build.

## Develop locally (CPU, no Docker)

```bash
uv run --python 3.12 --with pytest --with pandas --with openpyxl --with rdkit \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz \
  pytest tests -q
```

Add `--with torch --with pytorch-lightning==2.5.0` to also run `tests/test_smoke.py`: the real `train.py` and predictor
on a tiny fixture, with the GPU-only parts stubbed (the test's docstring lists exactly what), followed by

```bash
python dev/check_conformance.py <run dir> --objective train/loss_epoch:min \
  --require-file tamarind_sidecar.json --require-file boltz2_aff.ckpt
```

`tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
