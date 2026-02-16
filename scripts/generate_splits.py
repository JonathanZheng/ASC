"""Generate stratified train/val/test split CSVs from audio files on disk.

Scans the dataset directory for audio files belonging to the 5 target classes,
then creates stratified sub-splits (5%, 10%, 25%) balanced by class and device.

Dataset structure expected:
  data/<class>/audio/<class>-<city>-...-<device>.wav

Output (tab-separated CSVs in data/splits/):
  train.csv    - all training files (70% of total)
  val.csv      - validation files (15% of total)
  test.csv     - held-out test files (15% of total)
  split5.csv   - 5% stratified subset of train
  split10.csv  - 10% stratified subset of train
  split25.csv  - 25% stratified subset of train
"""

import argparse
from pathlib import Path
from collections import defaultdict

import pandas as pd
from sklearn.model_selection import train_test_split

# Must match src/data/dataset.py
TARGET_CLASSES = ["airport", "metro_station", "park", "shopping_mall", "street_traffic"]


def discover_files(data_dir: Path) -> pd.DataFrame:
    """Scan class directories for audio files.

    Returns DataFrame with columns: filename, scene_label, device
    where filename is relative path like 'airport/audio/airport-barcelona-0-0-0-a.wav'
    """
    rows = []
    for cls in TARGET_CLASSES:
        audio_dir = data_dir / cls / "audio"
        if not audio_dir.exists():
            print(f"  Warning: {audio_dir} not found, skipping")
            continue

        wav_files = sorted(audio_dir.glob("*.wav"))
        print(f"  {cls}: {len(wav_files)} files")

        for f in wav_files:
            # Device is last segment before .wav: e.g. "airport-barcelona-0-0-0-a" -> "a"
            device = f.stem.split("-")[-1]
            rel_path = f"{cls}/audio/{f.name}"
            rows.append({"filename": rel_path, "scene_label": cls, "device": device})

    return pd.DataFrame(rows)


def stratified_subsplit(df: pd.DataFrame, fraction: float, seed: int = 42) -> pd.DataFrame:
    """Take a stratified subset balanced by class x device."""
    # Create stratification key from class + device
    strat_key = df["scene_label"] + "_" + df["device"]

    # Some class-device combos may have very few samples; use at least 1
    n_target = max(1, int(len(df) * fraction))

    _, subset = train_test_split(
        df,
        test_size=fraction,
        stratify=strat_key,
        random_state=seed,
    )
    return subset


def main():
    parser = argparse.ArgumentParser(description="Generate stratified split CSVs")
    parser.add_argument("--data-dir", default="data",
                        help="Root data directory containing class subdirectories")
    parser.add_argument("--output-dir", default="data/splits",
                        help="Output directory for split CSVs")
    parser.add_argument("--train-ratio", type=float, default=0.7,
                        help="Fraction of data for training set (default: 0.7)")
    parser.add_argument("--val-ratio", type=float, default=0.15,
                        help="Fraction of data for validation set (default: 0.15)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Discovering audio files...")
    df = discover_files(data_dir)
    print(f"\nTotal files found: {len(df)}")

    if len(df) == 0:
        print("No audio files found. Check your data directory.")
        return

    # Print class distribution
    print("\nClass distribution:")
    for cls in TARGET_CLASSES:
        n = len(df[df["scene_label"] == cls])
        print(f"  {cls}: {n}")

    # Three-way split: train/val/test, stratified by class x device
    strat_key = df["scene_label"] + "_" + df["device"]

    # First split: train vs (val + test)
    temp_size = args.val_ratio + (1.0 - args.train_ratio - args.val_ratio)
    train_df, temp_df = train_test_split(
        df, test_size=temp_size, stratify=strat_key, random_state=args.seed
    )

    # Second split: val vs test (split temp 50/50 to get equal val and test sizes)
    temp_strat = temp_df["scene_label"] + "_" + temp_df["device"]
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_strat, random_state=args.seed
    )

    print(f"\nTrain: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # Save all three splits (only filename + scene_label columns, tab-separated)
    cols = ["filename", "scene_label"]

    train_df[cols].to_csv(output_dir / "train.csv", sep="\t", index=False)
    val_df[cols].to_csv(output_dir / "val.csv", sep="\t", index=False)
    test_df[cols].to_csv(output_dir / "test.csv", sep="\t", index=False)
    print(f"  Saved: train.csv ({len(train_df)} files)")
    print(f"  Saved: val.csv ({len(val_df)} files)")
    print(f"  Saved: test.csv ({len(test_df)} files)")

    # Generate sub-splits from training set
    for pct in [5, 10, 25]:
        fraction = pct / 100.0
        subset = stratified_subsplit(train_df, fraction, seed=args.seed)
        out_path = output_dir / f"split{pct}.csv"
        subset[cols].to_csv(out_path, sep="\t", index=False)
        print(f"  Saved: split{pct}.csv ({len(subset)} files)")

    print("\nDone!")


if __name__ == "__main__":
    main()
