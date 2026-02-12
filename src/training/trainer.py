"""Training loop for SSCP-Mobile with optional KD, Mixup, and augmentations."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from tqdm import tqdm

from ..data.transforms import (
    MelSpectrogramTransform, TimeRolling, SpecAugment, FreqMixStyle, mixup_data,
)
from .losses import KDLoss, MixupKDLoss
from .scheduler import cosine_warmup_scheduler
from .metrics import compute_metrics, format_metrics
from ..utils.checkpoint import save_checkpoint


class Trainer:
    """Vanilla PyTorch training loop for SSCP-Mobile."""

    def __init__(self, model, train_loader, val_loader, cfg, device, resume_checkpoint=None):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.device = device

        # Transforms
        self.mel_transform = MelSpectrogramTransform(cfg).to(device)
        self.time_rolling = TimeRolling(
            prob=cfg.augmentations.time_rolling.prob
        ) if cfg.augmentations.time_rolling.enabled else None

        self.spec_augment = SpecAugment(
            time_mask_max=cfg.augmentations.spec_augment.time_mask_max,
            time_masks=cfg.augmentations.spec_augment.time_masks,
            freq_mask_max=cfg.augmentations.spec_augment.freq_mask_max,
            freq_masks=cfg.augmentations.spec_augment.freq_masks,
        ).to(device) if cfg.augmentations.spec_augment.enabled else None

        self.freq_mixstyle = FreqMixStyle(
            alpha=cfg.augmentations.freq_mixstyle.alpha,
            prob=cfg.augmentations.freq_mixstyle.prob,
        ).to(device) if cfg.augmentations.freq_mixstyle.enabled else None

        self.use_mixup = cfg.augmentations.mixup.enabled
        self.mixup_alpha = cfg.augmentations.mixup.alpha
        self.mixup_prob = cfg.augmentations.mixup.prob

        # Losses
        self.kd_enabled = cfg.kd.enabled
        self.criterion = KDLoss(
            alpha=cfg.kd.alpha if cfg.kd.enabled else 1.0,
            temperature=cfg.kd.temperature if cfg.kd.enabled else 1.0,
            label_smoothing=cfg.training.label_smoothing,
            num_classes=cfg.model.num_classes,
        )
        self.mixup_criterion = MixupKDLoss(
            alpha=cfg.kd.alpha if cfg.kd.enabled else 1.0,
            temperature=cfg.kd.temperature if cfg.kd.enabled else 1.0,
            label_smoothing=cfg.training.label_smoothing,
            num_classes=cfg.model.num_classes,
        )

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.training.lr,
            weight_decay=cfg.training.weight_decay,
        )

        # Scheduler
        self.scheduler = cosine_warmup_scheduler(
            self.optimizer,
            warmup_epochs=cfg.scheduler.warmup_epochs,
            total_epochs=cfg.training.epochs,
            min_lr_ratio=cfg.scheduler.min_lr / cfg.training.lr,
        )

        # Resume from checkpoint if provided
        self.start_epoch = 0
        self.best_acc = 0.0

        if resume_checkpoint:
            self.optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
            self.scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
            self.start_epoch = resume_checkpoint["epoch"] + 1  # Continue from next epoch
            self.best_acc = resume_checkpoint["best_acc"]
            print(f"Resumed from epoch {self.start_epoch}, best_acc={self.best_acc:.4f}")

        # Logging
        exp_dir = Path(cfg.logging.log_dir) / cfg.logging.experiment_name
        exp_dir.mkdir(parents=True, exist_ok=True)
        self.exp_dir = exp_dir
        self.writer = SummaryWriter(exp_dir / "tb") if cfg.logging.tensorboard else None

    def train(self):
        """Run full training loop."""
        for epoch in range(self.start_epoch, self.cfg.training.epochs):
            train_loss = self._train_epoch(epoch)
            val_metrics = self._validate(epoch)

            self.scheduler.step()

            lr = self.optimizer.param_groups[0]["lr"]
            macro_acc = val_metrics["macro_acc"]

            print(f"Epoch {epoch+1}/{self.cfg.training.epochs} | "
                  f"train_loss={train_loss:.4f} | "
                  f"val_macro_acc={macro_acc:.4f} | "
                  f"lr={lr:.6f}")

            if self.writer:
                self.writer.add_scalar("train/loss", train_loss, epoch)
                self.writer.add_scalar("val/macro_acc", macro_acc, epoch)
                self.writer.add_scalar("val/overall_acc", val_metrics["overall_acc"], epoch)
                self.writer.add_scalar("train/lr", lr, epoch)

            # Save best
            if macro_acc > self.best_acc:
                self.best_acc = macro_acc
                save_checkpoint(
                    str(self.exp_dir / "best.pt"),
                    self.model, self.optimizer, self.scheduler,
                    epoch=epoch, best_acc=self.best_acc,
                )
                print(f"  -> New best: {self.best_acc:.4f}")

            # Periodic save
            if (epoch + 1) % self.cfg.logging.save_every_n_epochs == 0:
                save_checkpoint(
                    str(self.exp_dir / f"epoch_{epoch+1}.pt"),
                    self.model, self.optimizer, self.scheduler,
                    epoch=epoch, best_acc=self.best_acc,
                )

        # Save final
        save_checkpoint(
            str(self.exp_dir / "last.pt"),
            self.model, self.optimizer, self.scheduler,
            epoch=self.cfg.training.epochs - 1, best_acc=self.best_acc,
        )

        if self.writer:
            self.writer.close()

        print(f"\nTraining complete. Best macro accuracy: {self.best_acc:.4f}")
        return self.best_acc

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        if self.spec_augment:
            self.spec_augment.train()
        if self.freq_mixstyle:
            self.freq_mixstyle.train()

        total_loss = 0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Train {epoch+1}", leave=False)
        for batch in pbar:
            waveform = batch["waveform"].to(self.device)
            labels = batch["label"].to(self.device)
            teacher_logits = batch.get("teacher_logits")
            if teacher_logits is not None:
                teacher_logits = teacher_logits.to(self.device)

            # Time rolling (on waveform)
            if self.time_rolling:
                self.time_rolling.train()
                waveform = self.time_rolling(waveform)

            # Compute mel spectrogram
            specs = []
            for w in waveform:
                specs.append(self.mel_transform(w))
            x = torch.stack(specs, dim=0)  # (B, 1, F, T)

            # Freq-MixStyle
            if self.freq_mixstyle:
                x = self.freq_mixstyle(x)

            # SpecAugment
            if self.spec_augment:
                x = self.spec_augment(x)

            # Mixup
            if self.use_mixup and torch.rand(1).item() < self.mixup_prob:
                x, y_a, y_b, lam, tl_mixed = mixup_data(
                    x, labels, self.mixup_alpha,
                    teacher_logits if self.kd_enabled else None,
                )
                logits = self.model(x)
                loss = self.mixup_criterion(
                    logits, y_a, y_b, lam,
                    tl_mixed if self.kd_enabled else None,
                )
            else:
                logits = self.model(x)
                loss = self.criterion(
                    logits, labels,
                    teacher_logits if self.kd_enabled else None,
                )

            self.optimizer.zero_grad()
            loss.backward()
            if self.cfg.training.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.training.grad_clip)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{total_loss/num_batches:.4f}")

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def _validate(self, epoch: int) -> dict:
        self.model.eval()
        if self.spec_augment:
            self.spec_augment.eval()
        if self.freq_mixstyle:
            self.freq_mixstyle.eval()

        all_preds = []
        all_labels = []
        all_devices = []

        for batch in tqdm(self.val_loader, desc=f"Val {epoch+1}", leave=False):
            waveform = batch["waveform"].to(self.device)
            labels = batch["label"]
            device_ids = batch["device_id"]

            # Compute mel
            specs = []
            for w in waveform:
                specs.append(self.mel_transform(w))
            x = torch.stack(specs, dim=0)

            logits = self.model(x)
            preds = logits.argmax(dim=-1).cpu().tolist()

            all_preds.extend(preds)
            all_labels.extend(labels.tolist() if torch.is_tensor(labels) else labels)
            all_devices.extend(device_ids.tolist() if torch.is_tensor(device_ids) else device_ids)

        metrics = compute_metrics(all_preds, all_labels, all_devices)

        if (epoch + 1) % 10 == 0:
            print(f"\n{format_metrics(metrics)}")

        return metrics
