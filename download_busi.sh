#!/bin/bash
set -e

mkdir -p data/BUSI

URL="https://zenodo.org/records/21128640/files/BUSI.zip?download=1"
ZIP="data/BUSI.zip"

echo "Downloading BUSI dataset..."
curl -L --fail --retry 3 "$URL" -o "$ZIP"

echo "Extracting BUSI..."
unzip -o "$ZIP" -d data/BUSI

echo "Download and extraction complete."
echo "Files extracted under data/BUSI/"
du -sh data/BUSI
