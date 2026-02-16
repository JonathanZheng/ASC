"""Main training entry point for SSCP-Mobile ASC.

Usage:
    python train.py
    python train.py --config configs/default.yaml
    python train.py --config configs/default.yaml training.lr=0.0005 kd.enabled=true
"""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.utils.config import load_config
from src.utils.device import get_device
from src.data.dataset import DCASE24Dataset
from src.models.sscp_mobile import build_sscp_mobile
from src.compression.size_check import verify_constraints
from src.training.trainer import Trainer

import warnings
  
def collate_fn(batch):
    """Custom collate for DCASE24Dataset items."""
    result = {}
    for key in batch[0]:
        if key == "waveform":
            result[key] = torch.stack([b[key] for b in batch])
        elif key in ("label", "device_id"):
            result[key] = torch.tensor([b[key] for b in batch])
        elif key == "filename":
            result[key] = [b[key] for b in batch]
        elif key == "teacher_logits":
            result[key] = torch.stack([b[key] for b in batch])
        else:
            result[key] = [b[key] for b in batch]
    return result


def parse_overrides(args: list) -> dict:
    """Parse 'key=value' CLI overrides into a dict."""
    overrides = {}
    for arg in args:
        if "=" in arg:
            key, val = arg.split("=", 1)
            # Try to parse as number or bool
            if val.lower() == "true":
                val = True
            elif val.lower() == "false":
                val = False
            else:
                try:
                    val = int(val)
                except ValueError:
                    try:
                        val = float(val)
                    except ValueError:
                        pass
            overrides[key] = val
    return overrides


def main():
    warnings.filterwarnings("ignore", category=UserWarning, module="torch.functional")
    parser = argparse.ArgumentParser(description="Train SSCP-Mobile for ASC")
    parser.add_argument("--config", default="configs/default.yaml", help="Config file path")
    parser.add_argument("--resume", default=None, help="Resume from checkpoint path")
    args, extra = parser.parse_known_args()

    overrides = parse_overrides(extra)
    cfg = load_config(args.config, overrides)
    device = get_device()
    print(f"Device: {device}")
    print(f"Split: {cfg.data.split}")
    print(f"KD enabled: {cfg.kd.enabled}")

    # Load teacher logits if KD is enabled
    teacher_logits = None
    if cfg.kd.enabled:
        logits_path = Path(cfg.kd.teacher_logits_path)
        if logits_path.exists():
            teacher_logits = torch.load(str(logits_path), map_location="cpu", weights_only=False)
            print(f"Loaded {len(teacher_logits)} teacher logits from {logits_path}")
        else:
            print(f"WARNING: KD enabled but teacher logits not found at {logits_path}")
            print("Run scripts/generate_teacher_logits.py first, or disable KD.")
            sys.exit(1)

    split_dir = Path(cfg.data.split_dir)

    # Use full training set if split="100", otherwise use specified sub-split
    if cfg.data.split == "100":
        train_csv = split_dir / "train.csv"
    else:
        train_csv = split_dir / f"split{cfg.data.split}.csv"

    val_csv = split_dir / "val.csv"

    if not train_csv.exists():
        print(f"Train split not found: {train_csv}")
        print("Run scripts/generate_splits.py first.")
        sys.exit(1)

    if not val_csv.exists():
        print(f"Validation split not found: {val_csv}")
        print("Run scripts/generate_splits.py first.")
        sys.exit(1)

    train_dataset = DCASE24Dataset(
        csv_path=str(train_csv),
        dataset_dir=cfg.data.dataset_dir,
        teacher_logits=teacher_logits,
    )
    val_dataset = DCASE24Dataset(
        csv_path=str(val_csv),
        dataset_dir=cfg.data.dataset_dir,
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples:   {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory and device.type != "mps",
        collate_fn=collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory and device.type != "mps",
        collate_fn=collate_fn,
    )

    # Build model
    model = build_sscp_mobile(cfg)
    print(f"\nModel: {cfg.model.name}")
    constraints = verify_constraints(model)
    print()

    # Resume from checkpoint
    resume_ckpt = None
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt["model_state_dict"])
        print(f"Loading checkpoint from epoch {resume_ckpt['epoch']}")

    # Train (pass checkpoint to Trainer)
    trainer = Trainer(model, train_loader, val_loader, cfg, device, resume_checkpoint=resume_ckpt)
    best_acc = trainer.train()

    print(f"\nFinal best macro accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
