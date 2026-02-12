"""Post-Training Quantization (PTQ) to INT8 and optional QAT."""

import torch
import torch.nn as nn
import torch.quantization as quant
from torch.utils.data import DataLoader


def apply_ptq(model: nn.Module, calibration_loader: DataLoader,
              mel_transform, device: torch.device) -> nn.Module:
    """Apply post-training static quantization.

    Args:
        model: Float model.
        calibration_loader: DataLoader for calibration (subset of training data).
        mel_transform: MelSpectrogramTransform for preprocessing.
        device: Device for mel computation (calibration runs on CPU).

    Returns:
        Quantized INT8 model (on CPU).
    """
    model = model.cpu().eval()

    # Fuse common patterns for better quantization
    # Note: SSCPMobile uses Sequential blocks, so we fuse manually where possible
    model.qconfig = quant.get_default_qconfig("x86")
    model_prepared = quant.prepare(model)

    # Calibration
    print("Running PTQ calibration...")
    with torch.no_grad():
        for i, batch in enumerate(calibration_loader):
            waveform = batch["waveform"].to(device)
            specs = []
            for w in waveform:
                specs.append(mel_transform(w))
            x = torch.stack(specs, dim=0).cpu()
            model_prepared(x)
            if i >= 50:  # 50 batches is typically sufficient
                break

    model_quantized = quant.convert(model_prepared)
    print("PTQ complete.")
    return model_quantized


def prepare_qat(model: nn.Module) -> nn.Module:
    """Prepare model for Quantization-Aware Training.

    Args:
        model: Float model.

    Returns:
        Model with fake quantization nodes inserted.
    """
    model.train()
    model.qconfig = quant.get_default_qat_qconfig("x86")
    model_prepared = quant.prepare_qat(model)
    return model_prepared


def convert_qat(model: nn.Module) -> nn.Module:
    """Convert QAT model to quantized model.

    Call this after QAT fine-tuning is complete.
    """
    model.eval()
    model_quantized = quant.convert(model)
    return model_quantized
