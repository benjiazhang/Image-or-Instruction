#!/bin/bash

set -e

echo "===================================="
echo "       MedSAM Checkpoint Download"
echo "===================================="

# Create checkpoint directory
mkdir -p checkpoints/medsam

FILE="checkpoints/medsam/medsam_vit_b.pth"
URL="https://zenodo.org/records/10689643/files/medsam_vit_b.pth"

# Skip if already downloaded and verified
if [ -f "$FILE" ]; then
    echo "Checkpoint already exists. Checking checksum..."
else
    echo "Downloading official MedSAM ViT-B weights..."
    curl -L --fail --retry 3 -o "$FILE" "$URL"
fi

# Verify checkpoint
EXPECTED="3bb6db55bd0c9ca30b61248bca72f8d6"
ACTUAL=$(md5 -q "$FILE")

if [ "$ACTUAL" = "$EXPECTED" ]; then
    echo ""
    echo "SUCCESS: Checkpoint downloaded and verified!"
    echo "Location: $FILE"
    ls -lh "$FILE"
else
    echo ""
    echo "ERROR: Checksum mismatch!"
    echo "Expected: $EXPECTED"
    echo "Actual:   $ACTUAL"
    echo "Please delete the file and retry."
    exit 1
fi

echo ""
echo "MedSAM setup download completed."
