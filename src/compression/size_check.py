"""Model size and MACs verification for DCASE 2024 constraints."""

import torch
import torch.nn as nn


def count_nonzero_params(model: nn.Module) -> int:
    """Count non-zero parameters."""
    total = 0
    for param in model.parameters():
        total += (param.data != 0).sum().item()
    return total


def estimate_size_kb(model: nn.Module, bits: int = 8) -> float:
    """Estimate model size in KB assuming given bit-width for non-zero params.

    DCASE rule: size = non_zero_params * (bits/8) bytes.
    """
    nz = count_nonzero_params(model)
    size_bytes = nz * (bits / 8)
    return size_bytes / 1024


def count_macs(model: nn.Module, input_shape: tuple = (1, 1, 128, 63)) -> float:
    """Count MACs using thop.

    Args:
        model: The model to profile.
        input_shape: Input tensor shape (B, C, F, T).

    Returns:
        MACs count.
    """
    try:
        from thop import profile
    except ImportError:
        print("thop not installed. Install with: pip install thop")
        return -1

    device = next(model.parameters()).device
    x = torch.randn(*input_shape).to(device)
    model.eval()
    macs, params = profile(model, inputs=(x,), verbose=False)

    # Clean up float64 buffers that thop registers (breaks MPS which doesn't support float64)
    for m in model.modules():
        for attr in ("total_ops", "total_params"):
            if hasattr(m, attr):
                delattr(m, attr)

    return macs


def verify_constraints(model: nn.Module, max_size_kb: float = 128.0,
                       max_macs: float = 30e6,
                       input_shape: tuple = (1, 1, 128, 63)) -> dict:
    """Verify model meets DCASE 2024 constraints.

    Returns dict with measurements and pass/fail status.
    """
    total_params = sum(p.numel() for p in model.parameters())
    nonzero_params = count_nonzero_params(model)
    size_kb = estimate_size_kb(model, bits=8)
    macs = count_macs(model, input_shape)

    result = {
        "total_params": total_params,
        "nonzero_params": nonzero_params,
        "size_kb_int8": size_kb,
        "size_ok": size_kb <= max_size_kb,
        "macs": macs,
        "macs_ok": macs <= max_macs if macs >= 0 else None,
    }

    print(f"Total params:    {total_params:,}")
    print(f"Non-zero params: {nonzero_params:,}")
    print(f"Size (INT8):     {size_kb:.1f} KB {'PASS' if result['size_ok'] else 'FAIL'} (limit: {max_size_kb} KB)")
    if macs >= 0:
        print(f"MACs:            {macs/1e6:.2f}M {'PASS' if result['macs_ok'] else 'FAIL'} (limit: {max_macs/1e6:.0f}M)")

    return result
