from preprocessing import preprocess_data
from SleepJEPA import JEPAModel, LinearProbe
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from typing import Optional
import torch
import wandb
from pathlib import Path
# ---------------------------------------------------------------------------
# Training function
# ---------------------------------------------------------------------------

def train_jepa(
    model: JEPAModel,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    *,
    max_epochs: int = 100,
    checkpoint_dir: str = "checkpoints",
    wandb_project: str = "jepa-sleepopt",
    wandb_run_name: Optional[str] = None,
    accelerator: str = "auto",
    devices: int | str = "auto",
    precision: str = "16-mixed",
    gradient_clip_val: float = 1.0,
    log_every_n_steps: int = 10,
    **trainer_kwargs,
) -> pl.Trainer:
    """
    Train a JEPAModel using PyTorch Lightning.

    Parameters
    ----------
    model            : instantiated JEPAModel
    train_loader     : DataLoader for training set
    val_loader       : DataLoader for validation set (optional)
    max_epochs       : total training epochs
    checkpoint_dir   : directory to save .ckpt files
    wandb_project    : Weights & Biases project name
    wandb_run_name   : optional W&B run name
    accelerator      : 'auto', 'gpu', 'cpu', etc.
    devices          : number of devices or 'auto'
    precision        : training precision ('16-mixed', '32', 'bf16-mixed', ...)
    gradient_clip_val: gradient clipping value
    log_every_n_steps: how often to log metrics
    **trainer_kwargs : forwarded to pl.Trainer

    Returns
    -------
    trainer : the fitted pl.Trainer instance
    """

    # ---- Checkpoint callback ----
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="jepa-pretrain",
        monitor="val/loss",
        mode="min",
        save_top_k=1,
        # save_last=True,
        verbose=True,
    )

    # ---- Weights & Biases logger ----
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
    # ---- Trainer ----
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


# ---------------------------------------------------------------------------
# Downstream linear probing
# ---------------------------------------------------------------------------

def train_probe(
    jepa: Optional[JEPAModel] = None,
    train_loader: DataLoader = None,
    val_loader: Optional[DataLoader] = None,
    test_loader: Optional[DataLoader] = None,
    *,
    ckpt_path: Optional[str] = None,   # if set, load the frozen JEPA from here
    target_index: Optional[int] = 0,   # column of y holding the event time (hours)
    max_epochs: int = 50,
    lr: float = 1e-3,
    accelerator: str = "auto",
    devices: int | str = 1,
    precision: str = "16-mixed",
    seq_len: int = 9000,
    label_sigma_min: float = 15.0,
    sample_rate: int = 10,
    start_hour: int = 15,
    finetune: bool = False,
    backbone_lr: float = 1e-5,
    checkpoint_dir: str = "./probe_checkpoints",
    wandb_run_name,
    mask_event,
    **trainer_kwargs,
):
    """Train the event-localization probe on a pretrained JEPAModel.

    The backbone is frozen unless ``finetune=True``. Provide either an
    in-memory ``jepa`` model or a ``ckpt_path`` to load the best pretrained
    weights from disk (the latter takes precedence).

    Returns
    -------
    (probe, trainer, test_metrics)
    """
    if ckpt_path:
        print(f"Loading JEPA backbone from checkpoint: {ckpt_path}")
        jepa = JEPAModel.load_from_checkpoint(ckpt_path)
    if jepa is None:
        raise ValueError("train_probe requires either `jepa` or `ckpt_path`.")

    probe = LinearProbe(
        jepa,
        target_index=target_index,
        seq_len=seq_len,
        label_sigma_min=label_sigma_min,
        sample_rate=sample_rate,
        start_hour=start_hour,
        lr=lr,
        finetune=finetune,
        backbone_lr=backbone_lr,
        mask_event=mask_event
    )

    early_stopping = pl.callbacks.EarlyStopping(
        monitor="val/loss", patience=10, mode="min", verbose=True,
    )
    logger=WandbLogger(
        project="jepa-sleepop",
        name=wandb_run_name,
        log_model=False,
    )
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="jepa-probe",
        monitor="val/loss",
        mode="min",
        save_top_k=1,
        # save_last=True,
        verbose=True,
    )

    # NOTE: linear probing should run single-device. The frozen backbone gets
    # no gradients, which trips DDP's reducer (it expects every wrapped module
    # to produce grads) -> keep devices=1 to avoid that hang.
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator=accelerator,
        devices=devices,
        precision=precision,
        logger=logger,
        callbacks=[early_stopping, checkpoint_callback] if val_loader is not None else [],
        strategy='ddp_find_unused_parameters_true',
        **trainer_kwargs,
    )
    trainer.fit(probe, train_dataloaders=train_loader, val_dataloaders=val_loader)

    test_metrics = None
    if test_loader is not None:
        test_metrics = trainer.test(probe, dataloaders=test_loader)

    return probe, trainer, test_metrics


if __name__ == "__main__":
    print("Hello, SleepJEPA!")
    finetuning=True
    loaders = preprocess_data(skip_wrong_labels=finetuning)  
    for i in range(2):#range(2,len(loaders)):
        train_dl, val_dl, test_dl = loaders.get_fold(i)
        torch.manual_seed(0)
        example = next(iter(train_dl))
        X, y = example
        C = X.shape[-1]
        T = X.shape[1]

        # Encoder hyperparameters mirror the supervised baseline in
        # basic_model.py (d_model=64, 4 layers, 5-minute patches) so the
        # JEPA-probe and supervised runs are directly comparable.
        model = JEPAModel(
            in_channels=C,
            d_model=64,
            encoder_nhead=2,
            encoder_layers=2,
            encoder_ff_dim=256,
            pred_d_model=16,
            pred_nhead=1,
            pred_layers=1,
            pred_ff_dim=128,
            ema_decay=0.996,
            lr=1e-4,
            mask_ratio=0.75,
            max_len=3000,
            patch_len=5*60*10,
        )

        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\nTrainable parameters : {total_params:,}")

        # ---- SSL pretraining (per-fold checkpoint dir so the "best ckpt"
        # search below cannot pick up a checkpoint from another fold) ----
        if not finetuning:
            jepa_ckpt_dir = f"checkpoints/fold_{i}"
            trainer = train_jepa(
                model,
                train_dl,
                val_loader=val_dl,
                max_epochs=100,
                checkpoint_dir=jepa_ckpt_dir,
                wandb_project="jepa-sleepop",
                wandb_run_name=f"jepa-fold{i}",
                accelerator="gpu",
                devices=3,
                precision="16-mixed",
            )

        # ---- Downstream: load the BEST pretrained JEPA, train the probe ----
        # ckpts = list(Path(jepa_ckpt_dir).rglob("*.ckpt"))
        # if not ckpts:
        #     raise FileNotFoundError(f"No .ckpt files found under {jepa_ckpt_dir}/")
        # best_ckpt = str(min(ckpts, key=lambda p: float(p.stem.split("loss=")[1])))
        if finetuning:
            best_ckpt = f"checkpoints/fold_{i}/jepa-pretrain.ckpt"
            print(f"Best pretrained checkpoint: {best_ckpt}")

            probe, probe_trainer, test_metrics = train_probe(
                train_loader=train_dl,
                val_loader=val_dl,
                test_loader=test_dl,
                ckpt_path=best_ckpt,       # load best weights from disk
                target_index=1,            # click time, same as basic_model's main
                max_epochs=150,
                lr=1e-3,
                accelerator="gpu",
                devices=3,                 # frozen backbone + DDP don't mix, see train_probe
                precision="16-mixed",
                seq_len=T,
                label_sigma_min=15.0,
                sample_rate=10,
                start_hour=15,
                finetune=False,            # set True to also fine-tune the backbone
                mask_event=False,
                checkpoint_dir=f"probe_checkpoints/probing/fold_{i}",
                wandb_run_name=f"jepa-probe-fold{i}",
            )
            print("Probe test metrics:", test_metrics)

        wandb.finish()
