#!/usr/bin/env bash
# Extract only the 5 target classes from user-downloaded TAU dataset zip files.
#
# The user downloads zip files manually from Zenodo (record 6337421).
# This script extracts only audio for the 5 target classes:
#   airport, metro_station, park, shopping_mall, street_traffic
#
# Usage:
#   ./extract_dataset.sh                          # Look for zips in data/
#   ./extract_dataset.sh --zip-dir ~/Downloads     # Zips are in ~/Downloads
#   ./extract_dataset.sh --cleanup                 # Delete zips after extraction

set -euo pipefail

# --- Defaults ---
ZIP_DIR="data"
DATASET_DIR="data/TAU-urban-acoustic-scenes-2022-mobile-development"
CLEANUP=false

# --- Parse args ---
while [[ $# -gt 0 ]]; do
    case "$1" in
        --zip-dir)  ZIP_DIR="$2"; shift 2 ;;
        --out-dir)  DATASET_DIR="$2"; shift 2 ;;
        --cleanup)  CLEANUP=true; shift ;;
        -h|--help)
            echo "Usage: $0 [--zip-dir DIR] [--out-dir DIR] [--cleanup]"
            echo "  --zip-dir DIR   Directory containing downloaded zip files (default: data)"
            echo "  --out-dir DIR   Output directory for extracted audio (default: data/TAU-...)"
            echo "  --cleanup       Delete zip files after successful extraction"
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Target class prefixes for selective extraction
TARGET_PATTERNS=(
    "audio/airport-*"
    "audio/metro_station-*"
    "audio/park-*"
    "audio/shopping_mall-*"
    "audio/street_traffic-*"
)

# Find all dataset zip files
ZIP_PREFIX="TAU-urban-acoustic-scenes-2022-mobile-development"
META_ZIP=$(find "$ZIP_DIR" -maxdepth 1 -name "${ZIP_PREFIX}.meta.zip" 2>/dev/null || true)
AUDIO_ZIPS=$(find "$ZIP_DIR" -maxdepth 1 -name "${ZIP_PREFIX}.audio.*.zip" | sort || true)

if [ -z "$AUDIO_ZIPS" ] && [ -z "$META_ZIP" ]; then
    echo "No TAU dataset zip files found in: $ZIP_DIR"
    echo ""
    echo "Download zip files from: https://zenodo.org/records/6337421"
    echo "Then run this script again."
    exit 1
fi

NUM_AUDIO=$(echo "$AUDIO_ZIPS" | grep -c '.' || echo 0)
echo "=== TAU Urban Acoustic Scenes 2022 Mobile ==="
echo "  Zip directory:  $ZIP_DIR"
echo "  Output:         $DATASET_DIR"
echo "  Audio zips:     $NUM_AUDIO/16"
echo "  Target classes: airport, metro_station, park, shopping_mall, street_traffic"
echo ""

mkdir -p "$DATASET_DIR"

# Extract metadata if present
if [ -n "$META_ZIP" ]; then
    echo "  Extracting metadata: $(basename "$META_ZIP")"
    unzip -o -q "$META_ZIP" -d "$(dirname "$DATASET_DIR")"
fi

# Extract only target classes from each audio zip
for zip in $AUDIO_ZIPS; do
    echo "  Extracting target classes from: $(basename "$zip")"
    unzip -o -q "$zip" "${TARGET_PATTERNS[@]}" -d "$(dirname "$DATASET_DIR")" 2>/dev/null || true
done

# Count extracted files
if [ -d "$DATASET_DIR/audio" ]; then
    EXTRACTED=$(find "$DATASET_DIR/audio" -name "*.wav" | wc -l | tr -d ' ')
else
    EXTRACTED=0
fi

echo ""
echo "Done! Extracted $EXTRACTED audio files for 5 target classes."

if $CLEANUP; then
    echo ""
    echo "Cleaning up zip files..."
    [ -n "$META_ZIP" ] && rm -f "$META_ZIP" && echo "  Deleted: $(basename "$META_ZIP")"
    for zip in $AUDIO_ZIPS; do
        rm -f "$zip"
        echo "  Deleted: $(basename "$zip")"
    done
fi

echo ""
echo "Next steps:"
echo "  python3 scripts/generate_splits.py"
