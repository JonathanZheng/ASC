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

        # Replace the classification head
        # PaSST output head is typically the last linear layer
        if hasattr(self.passt, "head"):
            in_features = self.passt.head.in_features
            self.passt.head = nn.Linear(in_features, num_classes)
        elif hasattr(self.passt, "head_dist"):
            # Some PaSST variants have head_dist
            in_features = self.passt.head_dist.in_features
            self.passt.head = nn.Linear(in_features, num_classes)
            self.passt.head_dist = nn.Linear(in_features, num_classes)
        else:
            raise AttributeError("Cannot find PaSST classification head")

        if freeze_backbone:
            self._freeze_backbone()

    def _freeze_backbone(self):
        """Freeze all layers except the classification head."""
        for name, param in self.passt.named_parameters():
            if "head" not in name:
                param.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int = 2):
        """Unfreeze the last n transformer blocks for fine-tuning."""
        # Unfreeze head
        for name, param in self.passt.named_parameters():
            if "head" in name:
                param.requires_grad = True

        # Unfreeze last n blocks
        blocks = [m for m in self.passt.modules()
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

    teacher = teacher.to(device)
    teacher.train()

    # Only optimize unfrozen parameters
    params = [p for p in teacher.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.teacher.finetune_lr)
    criterion = nn.CrossEntropyLoss()

    accum_steps = cfg.teacher.grad_accumulation_steps

    for epoch in range(cfg.teacher.finetune_epochs):
        total_loss = 0
        correct = 0
        total = 0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Teacher epoch {epoch+1}/{cfg.teacher.finetune_epochs}")
        for step, batch in enumerate(pbar):
            waveform = batch["waveform"].to(device)
            labels = torch.tensor(batch["label"], device=device) if isinstance(batch["label"], list) else batch["label"].to(device)

            logits = teacher(waveform)
            loss = criterion(logits, labels) / accum_steps
            loss.backward()

            if (step + 1) % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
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

        print(f"Teacher epoch {epoch+1}: loss={total_loss/len(train_loader):.4f}, "
              f"acc={correct/total:.4f}")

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
