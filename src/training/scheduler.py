"""Learning rate schedulers: cosine annealing with linear warmup."""

import math
from torch.optim.lr_scheduler import LambdaLR


def cosine_warmup_scheduler(optimizer, warmup_epochs: int, total_epochs: int,
                            min_lr_ratio: float = 1e-3):
    """Cosine annealing with linear warmup.

    Args:
        optimizer: Torch optimizer.
        warmup_epochs: Number of warmup epochs.
        total_epochs: Total training epochs.
        min_lr_ratio: Minimum LR as fraction of initial LR.

    Returns:
        LambdaLR scheduler (step per epoch).
    """
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return min_lr_ratio + 0.5 * (1 - min_lr_ratio) * (1 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)
