"""Evaluate a trained SSCP-Mobile checkpoint on the test set.

Usage:
    python evaluate.py --checkpoint experiments/default/best.pt
    python evaluate.py --checkpoint experiments/default/best.pt --config configs/default.yaml
    python evaluate.py --checkpoint experiments/default/best.pt --submission output.csv
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.config import load_config
from src.utils.device import get_device
from src.utils.checkpoint import load_checkpoint
from src.data.dataset import DCASE24Dataset, CLASSES
from src.data.transforms import MelSpectrogramTransform
from src.models.sscp_mobile import build_sscp_mobile
from src.training.metrics import compute_metrics, format_metrics
from src.compression.size_check import verify_constraints


def collate_fn(batch):
    result = {}
    for key in batch[0]:
        if key == "waveform":
            result[key] = torch.stack([b[key] for b in batch])
        elif key in ("label", "device_id"):
            result[key] = torch.tensor([b[key] for b in batch])
        elif key == "filename":
            result[key] = [b[key] for b in batch]
        else:
            result[key] = [b[key] for b in batch]
    return result


@torch.no_grad()
def evaluate(model, dataloader, mel_transform, device, has_labels=True):
    """Run evaluation and return metrics + predictions."""
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []
    all_devices = []
    all_filenames = []

    for batch in tqdm(dataloader, desc="Evaluating"):
        waveform = batch["waveform"].to(device)
        filenames = batch["filename"]
        device_ids = batch["device_id"]

        # Compute mel
        specs = []
        for w in waveform:
            specs.append(mel_transform(w))
        x = torch.stack(specs, dim=0)

        logits = model(x)
        probs = F.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1).cpu().tolist()

        all_preds.extend(preds)
        all_probs.extend(probs.cpu().tolist())
        all_filenames.extend(filenames)
        all_devices.extend(device_ids.tolist() if torch.is_tensor(device_ids) else device_ids)

        if has_labels:
            labels = batch["label"]
            all_labels.extend(labels.tolist() if torch.is_tensor(labels) else labels)

    result = {
        "preds": all_preds,
        "probs": all_probs,
        "filenames": all_filenames,
        "devices": all_devices,
    }

    if has_labels:
        metrics = compute_metrics(all_preds, all_labels, all_devices)
        result["metrics"] = metrics

    return result


def write_submission_csv(result: dict, output_path: str):
    """Write DCASE submission CSV (tab-separated)."""
    with open(output_path, "w") as f:
        # Header
        header = "filename\tscene_label\t" + "\t".join(CLASSES)
        f.write(header + "\n")

        for fn, pred, probs in zip(result["filenames"], result["preds"], result["probs"]):
            scene = CLASSES[pred]
            prob_str = "\t".join(f"{p:.6f}" for p in probs)
            f.write(f"{fn}\t{scene}\t{prob_str}\n")

    print(f"Submission CSV written to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate SSCP-Mobile checkpoint")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint")
    parser.add_argument("--config", default="configs/default.yaml", help="Config file")
    parser.add_argument("--submission", default=None, help="Output submission CSV path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    print(f"Device: {device}")

    # Build model and load checkpoint
    model = build_sscp_mobile(cfg)
    ckpt = load_checkpoint(args.checkpoint, model, device=str(device))
    model = model.to(device)
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}, "
          f"best_acc={ckpt.get('best_acc', '?')}")

    # Verify constraints
    verify_constraints(model)

    # Mel transform
    mel_transform = MelSpectrogramTransform(cfg).to(device)

    # Load test dataset
    test_csv = Path(cfg.data.split_dir) / "test.csv"
    has_labels = True

    if not test_csv.exists():
        print(f"Test CSV not found: {test_csv}")
        sys.exit(1)

    test_dataset = DCASE24Dataset(
        csv_path=str(test_csv),
        dataset_dir=cfg.data.dataset_dir,
    )
    # Check if we have labels
    if test_dataset.labels is None:
        has_labels = False

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        collate_fn=collate_fn,
    )

    print(f"Test samples: {len(test_dataset)}")

    # Evaluate
    result = evaluate(model, test_loader, mel_transform, device, has_labels=has_labels)

    if has_labels:
        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)
        print(format_metrics(result["metrics"]))

    # Write submission CSV
    if args.submission:
        write_submission_csv(result, args.submission)


if __name__ == "__main__":
    main()
