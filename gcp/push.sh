#!/usr/bin/env bash
# Upload the code snapshot and the BUSI data the manifests point to into the bucket.
# Rerun after changing code or regenerating prompts; only changed files are copied.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$ROOT_DIR"

# Code: everything except local environments, data, results, weights and git internals.
"${GC[@]}" storage rsync . "$GCP_BUCKET/code" --recursive --delete-unmatched-destination-objects \
  --exclude '(^|/)(\.venv[^/]*|\.git|results|checkpoints|weights|third_party|outputs)(/|$)' \
  --exclude '^gcp/config\.env$' \
  --exclude '^data/(raw|processed|manifests)/' \
  --exclude '(^|/)(__pycache__|\.pytest_cache)(/|$)|\.DS_Store$'

# Data: BUSI's manifest points to reconstructed images plus standardized masks.
# `data/raw` is not present in this checkout and is not used by this experiment.
for sub in data/BUSI-reconstructed/images data/processed data/manifests; do
  [[ -d "$sub" ]] && "${GC[@]}" storage rsync "$sub" "$GCP_BUCKET/$sub" --recursive --exclude '\.DS_Store$'
done
echo "Pushed code and data to $GCP_BUCKET"
