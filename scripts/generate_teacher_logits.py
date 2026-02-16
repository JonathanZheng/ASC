"""Generate soft labels from a fine-tuned PaSST teacher for knowledge distillation.

Usage:
    python scripts/generate_teacher_logits.py --config configs/default.yaml
    python scripts/generate_teacher_logits.py --config configs/default.yaml --teacher_ckpt path/to/teacher.pt
"""

import sys
import os
import argparse

# Set MPS fallback for PaSST ops not supported on MPS
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
from torch.utils.data import DataLoader
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import load_config
from src.utils.device import get_device
from src.data.dataset import DCASE24Dataset
from src.models.teacher import PaSSTTeacher, fine_tune_teacher, generate_logits


def collate_fn(batch):
    """Custom collate for variable-length items."""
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--teacher_ckpt", default=None,
                        help="Path to fine-tuned teacher checkpoint. If None, fine-tunes from scratch.")
    parser.add_argument("--unfreeze_blocks", type=int, default=0,
                        help="Unfreeze last N transformer blocks for fine-tuning (phase 2). "
                             "Requires --teacher_ckpt to resume from phase 1.")
    parser.add_argument("--output", default=None,
                        help="Output path for logits. Defaults to config kd.teacher_logits_path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    print(f"Using device: {device}")

    # If PaSST has issues on MPS, fall back to CPU
    teacher_device = device
    if device.type == "mps":
        try:
            teacher = PaSSTTeacher(num_classes=cfg.model.num_classes, freeze_backbone=True)
            test_input = torch.randn(1, 1, 32000).to(device)
            teacher.to(device)
            teacher(test_input)
        except Exception as e:
            print(f"PaSST on MPS failed ({e}), falling back to CPU for teacher")
            teacher_device = torch.device("cpu")

    # Load dataset
    if cfg.data.split == "100":
        split_csv = Path(cfg.data.split_dir) / "train.csv"
    else:
        split_csv = Path(cfg.data.split_dir) / f"split{cfg.data.split}.csv"
    dataset = DCASE24Dataset(
        csv_path=str(split_csv),
        dataset_dir=cfg.data.dataset_dir,
    )

    loader = DataLoader(
        dataset,
        batch_size=cfg.teacher.finetune_batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        collate_fn=collate_fn,
        pin_memory=False,
    )

    # Load or fine-tune teacher
    teacher = PaSSTTeacher(num_classes=cfg.model.num_classes, freeze_backbone=cfg.teacher.freeze_layers)

    if args.teacher_ckpt and Path(args.teacher_ckpt).exists():
        print(f"Loading fine-tuned teacher from {args.teacher_ckpt}")
        ckpt = torch.load(args.teacher_ckpt, map_location=teacher_device, weights_only=False)
        teacher.load_state_dict(ckpt["model_state_dict"])

        # Phase 2: unfreeze last N blocks and continue fine-tuning
        if args.unfreeze_blocks > 0:
            print(f"Unfreezing last {args.unfreeze_blocks} transformer blocks...")
            teacher.unfreeze_last_n_blocks(args.unfreeze_blocks)
            train_loader = DataLoader(
                dataset,
                batch_size=cfg.teacher.finetune_batch_size,
                shuffle=True,
                num_workers=cfg.data.num_workers,
                collate_fn=collate_fn,
                pin_memory=False,
            )
            teacher = fine_tune_teacher(teacher, train_loader, cfg, teacher_device)

            teacher_save_path = Path(cfg.logging.log_dir) / "teacher_finetuned_phase2.pt"
            teacher_save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state_dict": teacher.state_dict()}, str(teacher_save_path))
            print(f"Saved phase-2 teacher to {teacher_save_path}")
    else:
        print("Fine-tuning teacher from scratch...")
        train_loader = DataLoader(
            dataset,
            batch_size=cfg.teacher.finetune_batch_size,
            shuffle=True,
            num_workers=cfg.data.num_workers,
            collate_fn=collate_fn,
            pin_memory=False,
        )
        teacher = fine_tune_teacher(teacher, train_loader, cfg, teacher_device)

        # Save fine-tuned teacher
        teacher_save_path = Path(cfg.logging.log_dir) / "teacher_finetuned.pt"
        teacher_save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": teacher.state_dict()}, str(teacher_save_path))
        print(f"Saved fine-tuned teacher to {teacher_save_path}")

    # Generate logits
    logits_dict = generate_logits(teacher, loader, teacher_device)

    # Save
    output_path = args.output or cfg.kd.teacher_logits_path
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(logits_dict, output_path)
    print(f"Saved {len(logits_dict)} teacher logits to {output_path}")


if __name__ == "__main__":
    main()
