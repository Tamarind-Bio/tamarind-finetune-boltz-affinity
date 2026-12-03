"""The tm_track callbacks the vendored trainv2.py appends to its Lightning Trainer.

Two callbacks, one shared step axis:

* tm_track.lightning_callback: every logged `train/*` value the Boltz LightningModule puts in
  trainer.callback_metrics (`train/loss`, `train/affinity_loss_model1`, `train/model1/affinity_pairwise_loss`,
  `train/grad_norm`, ...) plus `lr` as `train/lr`, one point per optimizer step. It also handles `val/*` and the
  checkpoint-on-improvement for validation runs; this tool has no validation set (the built-in tool writes
  `split_file: null`), so that half never fires.
* EpochLossCheckpoint (below): the built-in tool has no held-out data, so the objective is the mean training loss
  of an epoch, `train/loss_epoch` (lower is better). At the end of every epoch it logs that mean and, when it beats
  the best so far, records a checkpoint whose directory holds the COMPLETE loadable artifact: a full Lightning
  checkpoint (`boltz2_aff.ckpt`, the format the built-in tool shipped as last.ckpt, loadable by
  `boltz predict --affinity_checkpoint`) plus tamarind_sidecar.json.

Configuration reaches the trainv2.py subprocess through two environment variables set by train.py:
BOLTZ_TM_SIDECAR (JSON written into the artifact for the predictor) and BOLTZ_TM_TOTAL_STEPS (expected number of
optimizer steps, used to decimate the per-step series under the UI's 20,000-point cap).
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any

import tm_track

OBJECTIVE = ("train/loss_epoch", "min")
CHECKPOINT_FILE = "boltz2_aff.ckpt"
ENV_SIDECAR = "BOLTZ_TM_SIDECAR"
ENV_TOTAL_STEPS = "BOLTZ_TM_TOTAL_STEPS"


def sidecar_payload() -> dict[str, Any]:
    raw = os.environ.get(ENV_SIDECAR, "")
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def save_artifact(trainer: Any, pl_module: Any, path: Path) -> None:
    """Write the complete artifact into `path`: the full Lightning checkpoint, as the built-in tool's last.ckpt."""
    trainer.save_checkpoint(str(Path(path) / CHECKPOINT_FILE))


class OncePerOptimizerStep:
    """A Stride that logs a given optimizer step once.

    With accumulate_grad_batches=16 sixteen consecutive batches share one trainer.global_step, and the
    lightning_callback logs on every batch end; without this the same step would be written up to 16 times."""

    def __init__(self, total_steps: int | None = None, max_points: int = 2000) -> None:
        self._stride = tm_track.Stride(total_steps, max_points)
        self._last: int | None = None

    def __call__(self, step: int) -> bool:
        if step == self._last:
            return False
        self._last = step
        return self._stride(step)


def make_epoch_checkpoint(module: str, best: tm_track.Best, clock: tm_track.StepClock, sidecar: dict[str, Any]):
    pl = importlib.import_module(module)

    class EpochLossCheckpoint(pl.Callback):
        def __init__(self) -> None:
            super().__init__()
            self._losses: list[float] = []

        def on_train_epoch_start(self, trainer, pl_module):
            self._losses = []

        def on_train_batch_end(self, trainer, pl_module, *args, **kwargs):
            value = tm_track.numeric({"loss": trainer.callback_metrics.get("train/loss")}).get("loss")
            if value is not None:
                self._losses.append(value)

        def on_train_epoch_end(self, trainer, pl_module):
            if not self._losses:
                return
            mean = sum(self._losses) / len(self._losses)
            step = clock.step(int(trainer.global_step))
            metrics = {OBJECTIVE[0]: mean}
            tm_track.log({**metrics, "epoch": int(trainer.current_epoch) + 1}, step=step)
            if best.update(metrics, step):
                tm_track.save_checkpoint(
                    step, metrics, lambda path: save_artifact(trainer, pl_module, path), sidecar=sidecar
                )

        def on_train_end(self, trainer, pl_module):
            if best.value is not None:
                tm_track.log_final({OBJECTIVE[0]: best.value}, best_step=best.step)

    return EpochLossCheckpoint()


def build_callbacks(module: str = "pytorch_lightning") -> list[Any]:
    """The callbacks to append to the Trainer. `module` is the Lightning namespace the trainer uses."""
    total = os.environ.get(ENV_TOTAL_STEPS, "")
    total_steps = int(total) if total.isdigit() else None
    clock = tm_track.StepClock()
    best = tm_track.Best(*OBJECTIVE)
    sidecar = sidecar_payload()
    tracker = tm_track.lightning_callback(
        module=module,
        objective=OBJECTIVE,
        save_fn=save_artifact,
        sidecar=sidecar,
        metric_map={"lr": "train/lr"},
        stride=OncePerOptimizerStep(total_steps),
        clock=clock,
    )
    return [tracker, make_epoch_checkpoint(module, best, clock, sidecar)]
