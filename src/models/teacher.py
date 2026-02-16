"""PaSST teacher model wrapper for knowledge distillation."""

import torch
import torch.nn as nn
from pathlib import Path


class PaSSTTeacher(nn.Module):
    """Wrapper around PaSST for fine-tuning on DCASE ASC and generating soft labels.

    Uses hear21passt to load a pretrained PaSST model (AudioSet, 527 classes),
    then replaces the head with a 10-class classifier for ASC.
    """

    def __init__(self, num_classes: int = 5, freeze_backbone: bool = True):
        super().__init__()
        try:
            from hear21passt.base import get_basic_model
        except ImportError:
            raise ImportError(
                "hear21passt is required for the teacher model. "
                "Install with: pip install hear21passt"
            )

        self.passt = get_basic_model(mode="logits")

        # get_basic_model returns PasstBasicWrapper; inner model is at .net
        inner = self.passt.net if hasattr(self.passt, "net") else self.passt

        # Replace the classification head
        # PaSST head can be Sequential(LayerNorm, Linear) or plain Linear
        if hasattr(inner, "head"):
            head = inner.head
            if isinstance(head, nn.Sequential):
                linear = [m for m in head if isinstance(m, nn.Linear)][-1]
                in_features = linear.in_features
                inner.head = nn.Sequential(
                    nn.LayerNorm(in_features),
                    nn.Linear(in_features, num_classes),
                )
            else:
                in_features = head.in_features
                inner.head = nn.Linear(in_features, num_classes)

            if hasattr(inner, "head_dist"):
                inner.head_dist = nn.Linear(in_features, num_classes)
        else:
            raise AttributeError("Cannot find PaSST classification head")

        if freeze_backbone:
            self._freeze_backbone()

    def _freeze_backbone(self):
        """Freeze all layers except the classification head."""
        inner = self.passt.net if hasattr(self.passt, "net") else self.passt
        for name, param in inner.named_parameters():
            if "head" not in name:
                param.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int = 2):
        """Unfreeze the last n transformer blocks for fine-tuning."""
        inner = self.passt.net if hasattr(self.passt, "net") else self.passt
        # Unfreeze head
        for name, param in inner.named_parameters():
            if "head" in name:
                param.requires_grad = True

        # Unfreeze last n blocks
        blocks = [m for m in inner.modules()
                  if m.__class__.__name__ == "Block"]
        for block in blocks[-n:]:
            for param in block.parameters():
                param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (B, 1, T) or (B, T) audio waveform at 32kHz

        Returns:
            (B, num_classes) logits
        """
        # PaSST expects (B, T) waveform
        if x.dim() == 3:
            x = x.squeeze(1)

        logits = self.passt(x)

        # PaSST may return tuple (logits, dist_logits), take first
        if isinstance(logits, tuple):
            logits = logits[0]

        return logits


def fine_tune_teacher(teacher, train_loader, cfg, device):
    """Fine-tune PaSST teacher on ASC data.

    Args:
        teacher: PaSSTTeacher model.
        train_loader: DataLoader yielding dicts with 'waveform' and 'label'.
        cfg: Config object.
        device: torch device.

    Returns:
        Fine-tuned teacher model.
    """
    from tqdm import tqdm
    import math

    teacher = teacher.to(device)
    teacher.train()

    # Build parameter groups with differential learning rates
    inner = teacher.passt.net if hasattr(teacher.passt, "net") else teacher.passt
    head_params = []
    backbone_params = []
    for name, param in inner.named_parameters():
        if not param.requires_grad:
            continue
        if "head" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    base_lr = cfg.teacher.finetune_lr  # 1e-5
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": base_lr})
    # Head gets 100x higher LR since it's randomly initialized
    head_lr = base_lr * 100  # 1e-3
    param_groups.append({"params": head_params, "lr": head_lr})

    print(f"Teacher LR: backbone={base_lr}, head={head_lr}")
    print(f"Trainable params: backbone={len(backbone_params)}, head={len(head_params)}")

    optimizer = torch.optim.AdamW(param_groups)
    criterion = nn.CrossEntropyLoss()

    # Cosine annealing scheduler
    num_epochs = cfg.teacher.finetune_epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-6
    )

    accum_steps = cfg.teacher.grad_accumulation_steps

    for epoch in range(num_epochs):
        total_loss = 0
        correct = 0
        total = 0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Teacher epoch {epoch+1}/{num_epochs}")
        for step, batch in enumerate(pbar):
            waveform = batch["waveform"].to(device)
            labels = torch.tensor(batch["label"], device=device) if isinstance(batch["label"], list) else batch["label"].to(device)

            logits = teacher(waveform)
            loss = criterion(logits, labels) / accum_steps
            loss.backward()

            if (step + 1) % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for g in param_groups for p in g["params"]], 1.0
                )
                optimizer.step()
                optimizer.zero_grad()

            total_loss += loss.item() * accum_steps
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            pbar.set_postfix(loss=f"{total_loss/(step+1):.4f}", acc=f"{correct/total:.4f}")

        # Handle remaining gradients
        if (step + 1) % accum_steps != 0:
            optimizer.step()
            optimizer.zero_grad()

        scheduler.step()

        epoch_acc = correct / total
        print(f"Teacher epoch {epoch+1}: loss={total_loss/len(train_loader):.4f}, "
              f"acc={epoch_acc:.4f}, lr_head={scheduler.get_last_lr()[-1]:.2e}")

    return teacher


@torch.no_grad()
def generate_logits(teacher, dataloader, device) -> dict:
    """Generate teacher logits for all samples in the dataloader.

    Args:
        teacher: Fine-tuned PaSSTTeacher.
        dataloader: DataLoader yielding dicts with 'waveform' and 'filename'.
        device: torch device.

    Returns:
        Dict mapping filename -> logits tensor (on CPU).
    """
    from tqdm import tqdm

    teacher.eval()
    teacher = teacher.to(device)
    logits_dict = {}

    for batch in tqdm(dataloader, desc="Generating teacher logits"):
        waveform = batch["waveform"].to(device)
        filenames = batch["filename"]

        logits = teacher(waveform)

        for fn, lg in zip(filenames, logits.cpu()):
            logits_dict[fn] = lg

    return logits_dict
