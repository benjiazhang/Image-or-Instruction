#!/usr/bin/env bash
# Upload the code snapshot and the BUSI data the manifests point to into the bucket.
# Rerun after changing code or regenerating prompts; only changed files are copied.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$ROOT_DIR"

# Code: everything except local environments, data, results, weights and git internals.
"${GC[@]}" storage rsync . "$GCP_BUCKET/code" --recursive --delete-unmatched-destination-objects \
  --exclude '^(\.venv[^/]*|\.git|results|checkpoints|weights|third_party|outputs|gcp/config\.env)(/.*)?$|^data/(?!.*\.py$).*|.*(__pycache__|\.pytest_cache)/.*|.*\.DS_Store$'

# Data: the raw images and the standardized masks referenced by data/manifests/*.csv.
for sub in data/raw data/processed data/manifests; do
  [[ -d "$sub" ]] && "${GC[@]}" storage rsync "$sub" "$GCP_BUCKET/$sub" --recursive --exclude '\.DS_Store$'
done
echo "Pushed code and data to $GCP_BUCKET"
