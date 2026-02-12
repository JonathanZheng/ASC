"""Loss functions: Cross-Entropy + Knowledge Distillation (KL divergence)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class KDLoss(nn.Module):
    """Combined Cross-Entropy + Knowledge Distillation loss.

    L = alpha * CE(student, hard_labels) + (1-alpha) * T^2 * KL(student_soft, teacher_soft)

    When teacher logits are not available, falls back to pure CE.
    """

    def __init__(self, alpha: float = 0.1, temperature: float = 3.0,
                 label_smoothing: float = 0.1, num_classes: int = 5):
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.num_classes = num_classes

    def forward(self, student_logits: torch.Tensor, labels: torch.Tensor,
                teacher_logits: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            student_logits: (B, C) raw logits from student
            labels: (B,) hard labels
            teacher_logits: (B, C) raw logits from teacher, or None

        Returns:
            Scalar loss
        """
        ce_loss = self.ce(student_logits, labels)

        if teacher_logits is None:
            return ce_loss

        T = self.temperature
        student_soft = F.log_softmax(student_logits / T, dim=-1)
        teacher_soft = F.softmax(teacher_logits / T, dim=-1)

        kd_loss = F.kl_div(student_soft, teacher_soft, reduction="batchmean") * (T * T)

        loss = self.alpha * ce_loss + (1 - self.alpha) * kd_loss
        return loss


class MixupKDLoss(nn.Module):
    """KD loss adapted for Mixup: interpolates CE targets, uses mixed teacher logits."""

    def __init__(self, alpha: float = 0.1, temperature: float = 3.0,
                 label_smoothing: float = 0.1, num_classes: int = 5):
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.num_classes = num_classes

    def forward(self, student_logits: torch.Tensor,
                y_a: torch.Tensor, y_b: torch.Tensor, lam: float,
                teacher_logits: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            student_logits: (B, C) raw logits
            y_a, y_b: (B,) hard labels from mixup pair
            lam: Mixup lambda
            teacher_logits: (B, C) mixed teacher logits, or None
        """
        ce_loss = lam * self.ce(student_logits, y_a) + (1 - lam) * self.ce(student_logits, y_b)

        if teacher_logits is None:
            return ce_loss

        T = self.temperature
        student_soft = F.log_softmax(student_logits / T, dim=-1)
        teacher_soft = F.softmax(teacher_logits / T, dim=-1)

        kd_loss = F.kl_div(student_soft, teacher_soft, reduction="batchmean") * (T * T)

        loss = self.alpha * ce_loss + (1 - self.alpha) * kd_loss
        return loss
