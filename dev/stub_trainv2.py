"""CPU stand-in for vendor/trainv2.py, used ONLY by the smoke test (tests/test_smoke.py).

It takes the same arguments (a config path, then Hydra overrides) and builds the same callbacks through the same call
the vendored trainv2.py makes (tm_hooks.build_callbacks), but trains a tiny LightningModule on random tensors instead of
the Boltz-2 model, because the real trainer needs a GPU, the 2 GB Boltz-2 checkpoints and the embeddings step.
What it imitates from the Boltz module: `self.log("train/loss", loss)` on every batch, a `train/...` component loss,
`lr`, batch size 1 and accumulate_grad_batches=16 (so 16 batches share one global_step).
"""

import sys

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset

from tm_hooks import build_callbacks


class Samples(Dataset):
    def __init__(self, n):
        self.x = torch.randn(n, 4)
        self.y = self.x.sum(1, keepdim=True)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class Tiny(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Linear(4, 1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = torch.nn.functional.mse_loss(self.net(x), y)
        self.log("train/affinity_loss_model1", loss.detach())
        self.log("train/loss", loss)
        self.log("lr", self.trainer.optimizers[0].param_groups[0]["lr"])
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.05)


def overrides(args):
    return dict(a.split("=", 1) for a in args if "=" in a)


if __name__ == "__main__":
    opts = overrides(sys.argv[2:])
    epochs = int(opts["trainer.max_epochs"])
    samples = int(opts["data.samples_per_epoch"])
    assert opts.get("disable_checkpoint") == "true"
    trainer = pl.Trainer(
        accelerator="cpu", devices=1, max_epochs=epochs, accumulate_grad_batches=16, logger=False,
        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
        callbacks=build_callbacks(module="pytorch_lightning"), log_every_n_steps=1,
    )
    trainer.fit(Tiny(), DataLoader(Samples(samples), batch_size=None))
