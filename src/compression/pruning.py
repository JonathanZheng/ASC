"""Global magnitude pruning for model compression."""

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune


def count_nonzero_params(model: nn.Module) -> int:
    """Count non-zero parameters in the model."""
    total = 0
    for param in model.parameters():
        total += param.data.nonzero().size(0)
    return total


def count_total_params(model: nn.Module) -> int:
    """Count total parameters in the model."""
    return sum(p.numel() for p in model.parameters())


def global_magnitude_prune(model: nn.Module, target_nonzero: int) -> nn.Module:
    """Apply global unstructured magnitude pruning.

    Prunes the smallest-magnitude weights across all Conv2d and Linear layers
    to achieve the target number of non-zero parameters.

    Args:
        model: The model to prune.
        target_nonzero: Maximum number of non-zero parameters.

    Returns:
        Pruned model.
    """
    total = count_total_params(model)
    if total <= target_nonzero:
        print(f"Model has {total} params, already under target {target_nonzero}. No pruning needed.")
        return model

    # Compute pruning ratio
    amount = 1.0 - (target_nonzero / total)
    print(f"Pruning {amount*100:.1f}% of parameters ({total} -> {target_nonzero} target)")

    # Collect layers to prune
    parameters_to_prune = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            parameters_to_prune.append((module, "weight"))

    # Apply global pruning
    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=amount,
    )

    actual_nonzero = count_nonzero_params(model)
    print(f"After pruning: {actual_nonzero} non-zero params")

    return model


def remove_pruning_reparametrization(model: nn.Module) -> nn.Module:
    """Make pruning permanent by removing the reparametrization.

    Call this after fine-tuning the pruned model to bake in the masks.
    """
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            try:
                prune.remove(module, "weight")
            except ValueError:
                pass  # Not pruned
    return model
