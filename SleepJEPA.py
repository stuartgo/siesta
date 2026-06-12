"""
Joint Embedding Predictive Architecture (JEPA) for Time-Series Data
====================================================================
Architecture:
  - Context Encoder  : Transformer encoder (full-size)
  - Target Encoder   : Exponential Moving Average (EMA) copy of context encoder
  - Predictor        : Smaller transformer encoder, conditioned on extra data

Input shape : (N, T, C)  — batch, time-steps, channels
"""

from __future__ import annotations

import copy
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from torch import Tensor, diff
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Positional Encoding
# ---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequences of shape (N, T, d_model)."""

    def __init__(self, d_model: int, max_len: int = 10000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)                  # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10_000.0) / d_model)
        )                                                               # (d_model/2,)

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)                                  # (max_len, d_model)

    def forward(self, x: Tensor) -> Tensor:
        """x : (N, T, d_model)"""
        x = x + self.pe[:x.size(1)].unsqueeze(0)   # (1, T, d_model) broadcasts over N
        return self.dropout(x)


# ---------------------------------------------------------------------------
# Patch embedding  (overlapping patches + conv feature extractor)
# ---------------------------------------------------------------------------

class PatchEmbedding(nn.Module):
    """Overlapping patching + per-patch conv feature extractor.

    Unfolds (N, T, C) into patches of length ``patch_len`` with 50 % overlap
    (stride = ``patch_len // 2``) and maps each patch to a ``d_model`` vector
    with a strided conv stack. Identical to the patching + ``input_proj`` of
    ``SupervisedTransformer`` in ``basic_model.py``, so JEPA-probe and
    supervised runs share the exact same patch grid and feature extractor.
    """

    def __init__(self, in_channels: int, d_model: int, patch_len: int):
        super().__init__()
        self.patch_len = patch_len
        self.step = patch_len // 2
        # (N*P, C, patch_len) -> (N*P, d_model). A strided conv stack can pick
        # up movement structure in the raw signal that a single
        # Linear(patch_len*C, d_model) cannot.
        self.proj = nn.Sequential(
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

    def forward(self, x: Tensor) -> Tensor:
        """x : (N, T, C) -> (N, n_patches, d_model)"""
        N = x.shape[0]
        x = x.unfold(1, self.patch_len, self.step)   # (N, P, C, patch_len)
        n_patches = x.shape[1]
        x = x.flatten(0, 1)                          # (N*P, C, patch_len)
        x = self.proj(x).squeeze(-1)                 # (N*P, d_model)
        return x.view(N, n_patches, -1)


# ---------------------------------------------------------------------------
# Context / Target Encoder  (full-size transformer)
# ---------------------------------------------------------------------------

class TimeSeriesEncoder(nn.Module):
    """
    Splits (N, T, C) into non-overlapping patches of length ``patch_len`` along
    time, projects each patch → (N, T//patch_len, d_model), applies positional
    encoding, runs a stack of TransformerEncoder layers, and mean-pools to
    (N, d_model).

    Patching cuts the attention sequence length by ``patch_len``×, so the
    O(T²) self-attention cost drops by ``patch_len``².
    """

    def __init__(
        self,
        in_channels: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        max_len: int = 5_000,
        patch_len: int = 1,
    ):
        super().__init__()
        self.patch_len = patch_len
        # Each patch concatenates patch_len timesteps' channels before projection.
        # self.input_proj = nn.Linear(in_channels * patch_len, d_model)
        # pos_enc operates on the patched (shorter) sequence.
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,          # expects (N, T, d_model)
            norm_first=True,           # pre-norm for training stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, src_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        """
        Args:
            x                    : (N, T, C)
            src_key_padding_mask : (N, T) bool mask — True means *ignore*

        Returns:
            embedding : (N, d_model)
        """
        N, T, C = x.shape
        # p = self.patch_len
        # if p > 1:
        #     T_keep = (T // p) * p
        #     x = x[:, :T_keep]                           # drop remainder timesteps
        #     x = x.reshape(N, T_keep // p, C * p)        # (N, T//p, C*p)
        #     if src_key_padding_mask is not None:
        #         # A patch is ignored only if all its timesteps were masked.
        #         m = src_key_padding_mask[:, :T_keep].reshape(N, T_keep // p, p)
        #         src_key_padding_mask = m.all(dim=-1)    # (N, T//p)

        # x = self.pos_enc(x)
        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)
        x = self.norm(x)
        # Mean pool over time (ignoring masked positions if provided)
        # if src_key_padding_mask is not None:
        #     mask = (~src_key_padding_mask).float().unsqueeze(-1)  # (N, T, 1)
        #     x = (x * mask).sum(1) / mask.sum(1).clamp(min=1)
        # else:
        #     x = x.mean(1)                               # (N, d_model)
        return x


# ---------------------------------------------------------------------------
# Predictor  (smaller transformer, conditional)
# ---------------------------------------------------------------------------

class ConditionalPredictor(nn.Module):
    """
    Predicts the *target* embedding from:
      1. context_emb  : (N, d_encoder)  — output of the context encoder
      2. cond_data    : (N, T_cond, C_cond)  — raw conditioning time-series

    Internal architecture
    ---------------------
    * Project context_emb → a single "seed" token  (N, 1, d_pred)
    * Project cond_data   → (N, T_cond, d_pred) via a small linear + pos-enc
    * Concatenate → (N, 1 + T_cond, d_pred)
    * Run through a *smaller* TransformerEncoder
    * Extract the seed token's output as the predicted embedding
    * Project to d_encoder (to match target encoder output dimension)
    """

    def __init__(
        self,
        d_encoder: int,
        d_pred: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        max_len: int = 5_000,
    ):
        super().__init__()

        # Project context embedding → seed token
        self.seed_proj = nn.Linear(d_encoder, d_pred)

        # Project conditioning data → pred space
        # self.cond_proj = nn.Linear(cond_channels, d_pred)
        self.pos_enc = PositionalEncoding(d_pred, max_len=max_len, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_pred,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        # self.norm = nn.LayerNorm(d_pred)
        self.mask_token = nn.Parameter(torch.randn(d_pred))  # learned mask token for missing cond data
        # Project predictor output → target encoder dimension
        self.out_proj = nn.Linear(d_pred, d_encoder)

    def forward(
        self,
        context_emb: Tensor,
        mask: Tensor,
    ) -> Tensor:
        """
        Args:
            context_emb : (N, d_encoder)
            cond_data   : (N, T_cond, C_cond)
            cond_mask   : (N, T_cond) bool — True = ignore

        Returns:
            predicted_emb : (N, d_encoder)
        """
        N = context_emb.size(0)
        T=mask.size(1)
        # print(mask.shape,context_emb.shape)
        # raise
        seed = self.seed_proj(context_emb).float()
        embedding_prediction=self.mask_token.repeat(N, T, 1)  # (N, T_cond, d_pred)
        # print(seed.shape,embedding_prediction.shape,mask.shape,embedding_prediction[~mask].shape)
        # embedding_prediction[~(mask.unsqueeze(-1).expand(-1, -1, seed.size(-1)))] = seed
        embedding_prediction=embedding_prediction.masked_scatter(~mask.unsqueeze(-1), seed)
        # print(embedding_prediction.shape)
        embedding_prediction = self.pos_enc(embedding_prediction)
        out = self.transformer(embedding_prediction)
        # out = self.norm(out)

        # seed_out = out[:, 0]                                # (N, d_pred) — seed token
        return self.out_proj(out)                      # (N, d_encoder)


# ---------------------------------------------------------------------------
# EMA helper
# ---------------------------------------------------------------------------

class EMAUpdater:
    """Maintains an EMA copy of a source model's parameters."""

    def __init__(self, target: nn.Module, source: nn.Module, decay: float = 0.996):
        self.target = target
        self.source = source
        self.decay = decay

    @torch.no_grad()
    def update(self):
        for t_param, s_param in zip(
            self.target.parameters(), self.source.parameters()
        ):
            t_param.data.mul_(self.decay).add_(s_param.data, alpha=1.0 - self.decay)


# ---------------------------------------------------------------------------
# JEPA Lightning Module
# ---------------------------------------------------------------------------

class JEPAModel(pl.LightningModule):
    """
    Joint Embedding Predictive Architecture for time-series.

    Parameters
    ----------
    in_channels       : C — input channels for the main time-series
    cond_channels     : C_cond — channels of the conditioning signal fed to predictor
    d_model           : embedding dimension of the (full) encoder
    encoder_nhead     : attention heads for the encoder
    encoder_layers    : transformer layers for the encoder
    encoder_ff_dim    : feed-forward dim for the encoder
    pred_d_model      : embedding dimension inside the predictor (< d_model recommended)
    pred_nhead        : attention heads for the predictor
    pred_layers       : transformer layers for the predictor
    pred_ff_dim       : feed-forward dim for the predictor
    ema_decay         : EMA decay for the target encoder
    lr                : learning rate
    weight_decay      : AdamW weight decay
    dropout           : dropout rate used throughout
    mask_ratio        : fraction of patches masked for the *context* branch
    patch_len         : timesteps per (overlapping) patch; patches are unfolded
                        with stride patch_len // 2 and embedded by a conv stack
                        (same grid + feature extractor as the supervised
                        baseline in ``basic_model.py``)
    """

    def __init__(
        self,
        in_channels: int,
        d_model: int = 256,
        encoder_nhead: int = 8,
        encoder_layers: int = 6,
        encoder_ff_dim: int = 1024,
        pred_d_model: int = 128,
        pred_nhead: int = 4,
        pred_layers: int = 3,
        pred_ff_dim: int = 512,
        ema_decay: float = 0.996,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        dropout: float = 0.1,
        mask_ratio: float = 0.25,
        max_len: int = 5_000,
        patch_len: int = 1,
    ):
        super().__init__()
        self.save_hyperparameters()

        # ---- Context encoder (trained by gradient) ----
        self.context_encoder = TimeSeriesEncoder(
            in_channels=in_channels,
            d_model=d_model,
            nhead=encoder_nhead,
            num_layers=encoder_layers,
            dim_feedforward=encoder_ff_dim,
            dropout=dropout,
            max_len=max_len,
            patch_len=patch_len,
        )
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        # ---- Target encoder (EMA, no gradient) ----
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.ema = EMAUpdater(self.target_encoder, self.context_encoder, decay=ema_decay)

        # ---- Predictor (smaller, conditional) ----
        self.predictor = ConditionalPredictor(
            d_encoder=d_model,
            d_pred=pred_d_model,
            nhead=pred_nhead,
            num_layers=pred_layers,
            dim_feedforward=pred_ff_dim,
            dropout=dropout,
            max_len=max_len,
        )
        self.patch_len = patch_len
        self.patch_embed = PatchEmbedding(in_channels, d_model, patch_len)
    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _random_mask(self, N: int, T: int, ratio: float, device) -> Tensor:
        """Returns a (N, T) bool mask — True = mask out (ignore)."""
        num_masked = max(1, int(T * ratio))
        noise = torch.rand(N, T, device=device)
        ids_shuffle = torch.argsort(noise, dim=1)
        mask = torch.zeros(N, T, dtype=torch.bool, device=device)
        mask.scatter_(1, ids_shuffle[:, :num_masked], True)
        return mask

    @staticmethod
    def _padding_mask(x: Tensor) -> Tensor:
        """(N, T, C) → (N, T) bool; True where the timestep is zero-padding."""
        return (x == 0).all(dim=-1)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    # def forward(
    #     self,
    #     x: Tensor,
    #     cond_data: Tensor,
    #     context_mask: Optional[Tensor] = None,
    #     cond_mask: Optional[Tensor] = None,
    # ) -> Tensor:
    #     """
    #     Args:
    #         x            : (N, T, C)      main time-series
    #         cond_data    : (N, T_c, C_c)  conditioning signal for the predictor
    #         context_mask : (N, T) bool    mask for the context encoder
    #         cond_mask    : (N, T_c) bool  mask for the conditioning data

    #     Returns:
    #         predicted_emb : (N, d_model)
    #     """
    #     context_emb = self.context_encoder(x, src_key_padding_mask=context_mask)
    #     predicted_emb = self.predictor(context_emb, cond_data, cond_mask=cond_mask)
    #     return predicted_emb

    # ------------------------------------------------------------------
    # Shared step
    # ------------------------------------------------------------------

    def _shared_step(self, batch, stage: str):
        """
        Expected batch format: (x, cond_data) or (x, cond_data, cond_mask).
          x         : (N, T, C)
          cond_data : (N, T_c, C_c)
          cond_mask : (N, T_c) bool  [optional]
        """
        x,y=batch

        N = x.shape[0]
        # Overlapping patches + conv features (same grid as basic_model), then
        # positional encoding. Note: 50% patch overlap means neighbouring
        # patches share half their raw signal, so masked-patch prediction can
        # partially rely on that leakage.
        x_patched=self.patch_embed(x)                  # (N, n_patches, d_model)
        n_patches=x_patched.shape[1]
        random_mask=self._random_mask(N, n_patches, self.hparams.mask_ratio, x.device)
        x_patched=self.pos_enc(x_patched)
        x_visible=x_patched[~random_mask].reshape(N, -1, self.hparams.d_model)
        # print(x_patched.shape,x_visible.shape,random_mask.shape)
        context_emb = self.context_encoder(x_visible)

        # print(random_mask.shape,x.shape,context_emb.shape)
        predicted_emb = self.predictor(context_emb, random_mask)
        # print(random_mask.shape,x.shape,context_emb.shape,predicted_emb.shape)
        # raise
        # Target branch → target embedding (no gradient)
        with torch.no_grad():
            target_emb = self.target_encoder(x_patched)

        loss = F.mse_loss(predicted_emb[random_mask], target_emb[random_mask])

        self.log(f"{stage}/loss", loss, on_step=(stage == "train"),
                 on_epoch=True, prog_bar=True, sync_dist=True)
        # raise
        return loss

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    # def on_after_backward(self):
    #     """Update EMA target encoder after each gradient step."""
    #     self.ema.update()
    def on_train_batch_end(self, outputs, batch, batch_idx):
        """Update EMA target encoder after optimizer step."""
        self.ema.update()

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._shared_step(batch, "test")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            # Train patch embed + context encoder + predictor; target is
            # EMA-updated. (patch_embed was previously missing here, so the
            # old Linear input_proj never trained.)
            list(self.patch_embed.parameters())
            + list(self.context_encoder.parameters())
            + list(self.predictor.parameters()),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.trainer.max_epochs if self.trainer else 100
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    # ------------------------------------------------------------------
    # Representation extraction (for downstream tasks)
    # ------------------------------------------------------------------

    def mask_event(
        self,
        x: Tensor,
        y: Tensor,
        sample_rate: int = 10,
        start_hour: int = 15,
    ) -> Tensor:
        """Masks only the patches that contain the click event.

        Args:
            x : (N, T, C) raw recordings (only used for shape/device).
            y : (N,) or (N, n_events) event time(s) in hours-of-day, same
                layout as the probe targets (sample 0 = ``start_hour``).

        Returns a (N, n_patches) bool mask — True = mask out. With 50%
        patch overlap each event lies in exactly two patches, so every row
        masks 2 patches per event (clamped at the recording edges, where the
        second patch is the nearest neighbour instead) and the visible-patch
        reshape in the caller stays rectangular. Rows with missing labels
        (-1) should be filtered out by the caller beforehand.
        """
        N, T, _ = x.shape
        step = self.patch_len // 2
        n_patches = (T - self.patch_len) // step + 1

        hours = y.float()
        if hours.dim() == 1:
            hours = hours.unsqueeze(-1)                            # (N, n_events)
        # Same hours -> sample conversion as LinearProbe._soft_targets.
        event_sample = ((hours - start_hour) % 24) * 3600 * sample_rate

        # Patch i covers samples [i*step, i*step + patch_len); the last patch
        # containing sample s is floor(s / step), and with 50% overlap the
        # preceding patch contains it too.
        last = (event_sample // step).long().clamp(1, n_patches - 1)
        idx = torch.cat([last - 1, last], dim=1)                   # (N, 2*n_events)

        mask = torch.zeros(N, n_patches, dtype=torch.bool, device=x.device)
        mask.scatter_(1, idx, True)
        return mask


    def embed(self, x: Tensor) -> Tensor:
        """Backbone forward used by downstream probes.

        Patch-embeds the full (unmasked) recording and runs the target encoder,
        returning per-patch embeddings (N, n_patches, d_model). Gradient flow
        is controlled by the caller: ``LinearProbe`` wraps this in
        ``torch.no_grad()`` unless it is fine-tuning. No EMA update happens
        here (EMA only runs in JEPA pretraining's ``on_train_batch_end``).
        """
        x_patched = self.patch_embed(x)      # (N, n_patches, d_model)
        x_patched = self.pos_enc(x_patched)
        return self.target_encoder(x_patched)
    
    
    def embed_mask_event(self, batch):
        """
        Expected batch format: (x, cond_data) or (x, cond_data, cond_mask).
          x         : (N, T, C)
          cond_data : (N, T_c, C_c)
          cond_mask : (N, T_c) bool  [optional]
        """
        x,y=batch

        N = x.shape[0]
        # Overlapping patches + conv features (same grid as basic_model), then
        # positional encoding. Note: 50% patch overlap means neighbouring
        # patches share half their raw signal, so masked-patch prediction can
        # partially rely on that leakage.
        x_patched=self.patch_embed(x)                  # (N, n_patches, d_model)
        n_patches=x_patched.shape[1]
        mask=self.mask_event(x, y)
        x_patched=self.pos_enc(x_patched)
        x_visible=x_patched[~mask].reshape(N, -1, self.hparams.d_model)
        # print(x_patched.shape,x_visible.shape,random_mask.shape)
        context_emb = self.context_encoder(x_visible)

        # print(mask.shape,x.shape,context_emb.shape)
        predicted_emb = self.predictor(context_emb, mask)
  
        return predicted_emb


# ---------------------------------------------------------------------------
# Downstream probe (event localization, same objective as basic_model)
# ---------------------------------------------------------------------------

# Target layout (matches basic_model / build_xy):
#   y : (N, n_targets) — event time(s) in hours-of-day, in [0, 24); -1 = missing.


class LinearProbe(pl.LightningModule):
    """
    Event-localization probe on a pretrained JEPAModel.

    Optimizes the *exact same* objective as ``SupervisedTransformer`` in
    ``basic_model.py``: one logit per patch from a linear head, softmax over
    patches + cross-entropy against a Gaussian-smoothed target centered on the
    true event patch, and the same ``loc_err_min`` metric — so probe and
    supervised runs are directly comparable. Decode with
    ``logits.argmax(dim=1)``.

    By default the pretrained backbone is **frozen** (linear probing); set
    ``finetune=True`` to also train the backbone (patch embedding + target
    encoder) at ``backbone_lr``.

    Parameters
    ----------
    jepa            : a (pretrained) JEPAModel.
    target_index    : which column of y to predict (event time in hours).
    seq_len         : recording length in samples (must match the loaders).
    label_sigma_min : width (std, in minutes) of the Gaussian-smoothed target.
    sample_rate     : input sampling rate in Hz.
    start_hour      : clock hour at which every recording starts (sample 0).
    lr              : learning rate for the probe head.
    weight_decay    : AdamW weight decay.
    finetune        : if True, unfreeze the backbone used by ``embed``.
    backbone_lr     : learning rate for the backbone when ``finetune=True``.
    """

    def __init__(
        self,
        jepa: "JEPAModel",
        target_index: Optional[int] = 0,
        seq_len: int = 9000,
        label_sigma_min: float = 15.0,
        sample_rate: int = 10,
        start_hour: int = 15,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        finetune: bool = False,
        backbone_lr: float = 1e-5,
        mask_event=False,
    ):
        super().__init__()
        # jepa is a module, not a hyperparameter — don't pickle it into hparams.
        self.save_hyperparameters(ignore=["jepa"])
        self.mask_event=mask_event
        self.jepa = jepa
        self.target_index = target_index
        self.seq_len = seq_len
        self.patch_len = jepa.hparams.patch_len

        # Freeze everything, then (for fine-tuning) re-enable only the modules
        # that ``embed`` actually uses — context encoder and predictor stay
        # frozen either way, so DDP never sees unused trainable params.
        for p in self.jepa.parameters():
            p.requires_grad_(False)
        if finetune:
            for p in self._backbone_parameters():
                p.requires_grad_(True)
        else:
            self.jepa.eval()

        # One logit per patch; trained with softmax over patches (single event).
        self.head = nn.Linear(jepa.hparams.d_model, 1)

    def _backbone_parameters(self):
        """Parameters of the modules used by ``JEPAModel.embed``."""
        return list(self.jepa.patch_embed.parameters()) + list(
            self.jepa.target_encoder.parameters()
        )

    def train(self, mode: bool = True):
        """Keep a frozen backbone in eval mode even when Lightning calls
        ``.train()`` at the start of fit (disables backbone dropout)."""
        super().train(mode)
        if not self.hparams.finetune:
            self.jepa.eval()
        return self

    def _select_target(self, y: Tensor) -> Tensor:
        if self.target_index is not None:
            return y[:, self.target_index].unsqueeze(-1)   # (N, 1)
        return y                                            # (N, n_targets)

    def forward(self, x: Tensor) -> Tensor:
        if self.hparams.finetune:
            emb = self.jepa.embed(x)                       # (N, n_patches, d_model)
        else:
            with torch.no_grad():
                emb = self.jepa.embed(x)
        return self.head(emb).squeeze(-1)                  # (N, n_patches)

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

    # def prediction_w_labels(self, batch):
    #     """Per-patch event probabilities and soft targets, both (N, n_patches).

    #     Decode a point prediction with ``probs.argmax(dim=1)`` (patch index).
    #     """
    #     x, y = batch
    #     hours = self._select_target(y).float()
    #     _, event_sample = self._soft_targets(hours)
    #     probs = self(x).softmax(dim=1)
    #     return probs, event_sample

    def _shared_step(self, batch, stage: str):
        x, y = batch
        hours = self._select_target(y).float()                # (N, 1)
        valid = (hours >= 0).squeeze(-1)                      # -1 = missing label
        if valid.sum() == 0:
            return None
        x, hours = x[valid], hours[valid]

        target_soft, event_sample = self._soft_targets(hours)
        if self.mask_event:
            emb = self.jepa.embed_mask_event(batch)
            logits= self.head(emb).squeeze(-1)
        else:
            logits = self(x)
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
        param_groups = [
            {"params": self.head.parameters(), "lr": self.hparams.lr},
        ]
        if self.hparams.finetune:
            param_groups.append(
                {"params": self._backbone_parameters(), "lr": self.hparams.backbone_lr}
            )
        return torch.optim.AdamW(param_groups, weight_decay=self.hparams.weight_decay)


