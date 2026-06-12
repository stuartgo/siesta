"""
Fully-supervised transformer baseline for the sleep-event localization task.
================================================================================
This is a sanity-check / lower-bound baseline for the JEPA pipeline: instead of
SSL pretraining + frozen linear probe, it trains a single transformer encoder
*end-to-end* directly on the supervised objective.

It deliberately reuses the same building blocks (PositionalEncoding,
TimeSeriesEncoder), the same patching, the same per-patch classification head,
and the *exact same* loss + ``hour_loss`` metric as ``LinearProbe`` so the
numbers are directly comparable to the probe runs.

Input  x : (N, T, C)      — T samples at ``sample_rate`` Hz, C channels
Target y : (N, n_targets) — event time(s) in hours, in [0, 24); -1 = missing
The recording is unfolded into overlapping patches; each patch gets a logit and
the model is trained as a *single-event localizer*: softmax over patches +
cross-entropy against a Gaussian-smoothed target centered on the true event
patch. Decode with ``logits.argmax(dim=1)``.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch import Tensor
from torch.utils.data import DataLoader
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

# Reuse the exact same primitives as the JEPA model so the supervised baseline
# is an apples-to-apples comparison with the frozen linear probe.
from SleepJEPA import PositionalEncoding, TimeSeriesEncoder


class SupervisedTransformer(pl.LightningModule):
    """A transformer encoder trained end-to-end on the supervised bin task.

    Mirrors ``LinearProbe`` exactly except the encoder is trainable (no frozen
    JEPA backbone, no EMA target, no SSL step).

    Parameters
    ----------
    in_channels   : C — input channels of the time-series.
    target_index  : which column of y to predict (matches LinearProbe). Defaults
                    to 0 (the click time used as the supervised target in main).
    d_model .. patch_len : transformer / patching hyperparameters; defaults match
                    the JEPA encoder configured in ``main.py``.
    label_sigma_min : width (std, in minutes) of the Gaussian-smoothed target —
                    encodes the acceptable localization tolerance.
    sample_rate   : input sampling rate in Hz.
    start_hour    : clock hour at which every recording starts (sample 0).
    lr, weight_decay : AdamW settings for the whole network.
    """

    def __init__(
        self,
        in_channels: int,
        target_index: Optional[int] = 0,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_len: int = 1500,
        patch_len: int = 5,
        seq_len: int = 9000,
        label_sigma_min: float = 15.0,
        sample_rate: int = 10,
        start_hour: int = 15,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.patch_len = patch_len
        self.target_index = target_index
        self.seq_len=seq_len
        self.in_channels = in_channels
        # Per-patch conv feature extractor: (N*P, C, patch_len) -> (N*P, d_model).
        # A strided conv stack can pick up movement structure in the raw signal
        # that a single Linear(patch_len*C, d_model) cannot.
        self.input_proj = nn.Sequential(
            nn.Conv1d(in_channels, d_model // 2, kernel_size=9, stride=4, padding=4),
            nn.GroupNorm(4, d_model // 2),
            nn.GELU(),
            nn.Conv1d(d_model // 2, d_model, kernel_size=9, stride=4, padding=4),
            nn.GroupNorm(4, d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=9, stride=2, padding=4),
            nn.GroupNorm(4, d_model),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        self.d_model = d_model
        # The trainable transformer encoder (returns per-patch embeddings).
        self.encoder = TimeSeriesEncoder(
            in_channels=in_channels,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len,
            patch_len=patch_len,
        )

        # One logit per patch; trained with softmax over patches (single event).
        self.head = nn.Linear(d_model, 1)

    # ------------------------------------------------------------------
    def _select_target(self, y: Tensor) -> Tensor:
        if self.target_index is not None:
            return y[:, self.target_index].unsqueeze(-1)   # (N, 1)
        return y                                            # (N, n_targets)

    def forward(self, x):
        return self.head(self.embed(x)).squeeze(-1)           # (N, n_patches)

    def embed(self, x):
        N, T, _ = x.shape
        x = x.unfold(1, self.patch_len, self.patch_len // 2)  # (N, n_patches, C, patch_len)
        n_patches = x.shape[1]
        x = x.flatten(0, 1)                                   # (N*n_patches, C, patch_len)
        x = self.input_proj(x).squeeze(-1)                    # (N*n_patches, d_model)
        x = x.view(N, n_patches, self.d_model)
        x = self.pos_enc(x)
        return self.encoder(x)                                # (N, n_patches, d_model)

    def _soft_targets(self, hours: Tensor) -> tuple[Tensor, Tensor]:
        """Gaussian-smoothed single-event targets over patch positions.

        hours : (N, 1) event time in hours-of-day. Returns
        target_soft : (N, n_patches) — normalized Gaussian centered on the
                      patch whose center is closest to the event;
        event_sample : (N,) event position within the recording, in samples.
        """
        hp = self.hparams
        event_sample = ((hours - hp.start_hour) % 24) * 3600 * hp.sample_rate  # (N, 1)
        step = self.patch_len // 2
        n_patches = (self.seq_len - self.patch_len) // step + 1
        # Continuous patch-index of the event (patch i is centered at
        # i*step + patch_len/2).
        event_pos = ((event_sample - self.patch_len / 2) / step).clamp(0, n_patches - 1)
        positions = torch.arange(n_patches, device=hours.device).unsqueeze(0)  # (1, n_patches)
        sigma = hp.label_sigma_min * 60 * hp.sample_rate / step                # minutes -> patch units
        target_soft = torch.softmax(
            -((positions - event_pos) ** 2) / (2 * sigma**2), dim=1
        )
        return target_soft, event_sample.squeeze(-1)

    def prediction_w_labels(self, batch):
        """Per-patch event probabilities and soft targets, both (N, n_patches).

        Decode a point prediction with ``probs.argmax(dim=1)`` (patch index).
        """
        x, y = batch
        hours = self._select_target(y).float()
        _, event_sample = self._soft_targets(hours)
        probs = self(x).softmax(dim=1)
        return probs, event_sample

    def _shared_step(self, batch, stage: str):
        x, y = batch
        hours = self._select_target(y).float()                # (N, 1)
        valid = (hours >= 0).squeeze(-1)                      # -1 = missing label
        if valid.sum() == 0:
            return None
        x, hours = x[valid], hours[valid]

        target_soft, event_sample = self._soft_targets(hours)
        logits = self(x)                                      # (N, n_patches)
        # Exactly one event per recording: softmax over patches + CE against
        # the Gaussian-smoothed target (no pos_weight needed).
        loss = F.cross_entropy(logits, target_soft)

        # Localization error of the argmax decode, in minutes.
        step = self.patch_len // 2
        pred_sample = logits.argmax(dim=1) * step + self.patch_len / 2
        loc_err_min = (pred_sample - event_sample).abs() / (60 * self.hparams.sample_rate)

        self.log(f"{stage}/loss", loss, on_step=(stage == "train"),
                 on_epoch=True, prog_bar=True, sync_dist=True)
        self.log(f"{stage}/loc_err_min", loc_err_min.mean(), on_step=(stage == "train"),
                 on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._shared_step(batch, "test")

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )


# ---------------------------------------------------------------------------
# Training function — same Lightning setup as train_jepa in main.py
# ---------------------------------------------------------------------------

def train_supervised(
    model: SupervisedTransformer,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    *,
    max_epochs: int = 100,
    checkpoint_dir: str = "supervised_checkpoints",
    wandb_project: str = "jepa-sleepop",
    wandb_run_name: Optional[str] = "supervised-baseline",
    accelerator: str = "auto",
    devices: int | str = "auto",
    precision: str = "16-mixed",
    gradient_clip_val: float = 1.0,
    log_every_n_steps: int = 10,
    filename: str = "best_model",
    **trainer_kwargs,
) -> pl.Trainer:
    """Train the supervised transformer with the same trainer config as JEPA."""

    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename=filename,
        monitor="val/loss",
        mode="min",
        save_top_k=1,
        verbose=True,
    )
    wandb_logger = WandbLogger(
        project=wandb_project,
        name=wandb_run_name,
        log_model=False,
    )
    early_stopping_callback = pl.callbacks.EarlyStopping(
        monitor="val/loss",
        patience=10,
        mode="min",
        verbose=True,
    )
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator=accelerator,
        devices=devices,
        precision=precision,
        gradient_clip_val=gradient_clip_val,
        log_every_n_steps=log_every_n_steps,
        callbacks=[checkpoint_callback, early_stopping_callback],
        logger=wandb_logger,
        **trainer_kwargs,
    )
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    return trainer


if __name__ == "__main__":
    import wandb

    from preprocessing import preprocess_data
    for resample_freq in [0.1,1,None]:
        print("Training supervised transformer baseline...")
        # resample_freq=1
        loaders = preprocess_data(skip_wrong_labels=True, resample_freq=resample_freq)  # returns FoldDataLoaders with train/val/test splits
        print("Data loaded. Starting training...")
        for i in range(len(loaders)):
            train_dl, val_dl, test_dl = loaders.get_fold(i)
            torch.manual_seed(0)
            print("loader loaded")
            example = next(iter(train_dl))
            X, y = example
            C = X.shape[-1]
            T = X.shape[1]
            if resample_freq is not None:
                freq=resample_freq
            else:
                freq=10
            model = SupervisedTransformer(
                in_channels=C,
                target_index=1,
                d_model=64,
                nhead=2,
                num_layers=2,
                dim_feedforward=256,
                dropout=0.1,
                max_len=3000,
                seq_len=T,
                patch_len=int(5*60*freq),  # 5-minute patches
                label_sigma_min=15.0,
                sample_rate=freq,
                start_hour=15,
                lr=1e-4,
                weight_decay=1e-4,
            )

            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"\nTrainable parameters : {total_params:,}")

            trainer = train_supervised(
                model,
                train_dl,
                val_loader=val_dl,
                max_epochs=100,
                checkpoint_dir=f"supervised_checkpoints/fold_{i}",
                wandb_project="jepa-sleepop2",
                wandb_run_name=f"supervised-baseline-fold-{i}-resample-{resample_freq}",
                accelerator="gpu",
                devices=3,
                precision="16-mixed",
                filename=f"best_model_resample_{resample_freq}",
            )

            # Optionally evaluate the best checkpoint on the test split.
            if test_dl is not None:
                trainer.test(model, dataloaders=test_dl)

            # Close this fold's run; otherwise the next WandbLogger attaches to
            # the still-active wandb.run and all folds end up in a single run.
            wandb.finish()
