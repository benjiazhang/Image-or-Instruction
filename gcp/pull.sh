#!/usr/bin/env bash
# Copy text-suite results (predictions, masks, metadata) from the bucket to this Mac.
#   bash gcp/pull.sh          # results/busi_text and results/busi_text_box
#   bash gcp/pull.sh smoke    # results/smoke/busi_text and results/smoke/busi_text_box
# busi_text_box holds Medical SAM3's box + text (joint) results; it exists only after a Medical SAM3 run.
# Also pulls straight from running VMs first, so partial progress is included.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
base=$([[ "${1:-}" == "smoke" ]] && echo results/smoke || echo results)

for sub in "$base/busi_text" "$base/busi_text_box"; do
  for vm in "$VM_L4" "$VM_A100"; do
    status=$("${GCZ[@]}" instances describe "$vm" --zone "$GCP_ZONE" --format 'value(status)' 2>/dev/null || true)
    [[ "$status" == RUNNING ]] && ssh_vm "$vm" \
      "[ -d ~/project/$sub ] && gcloud storage rsync ~/project/$sub $GCP_BUCKET/$sub --recursive --quiet || true"
  done
  "${GC[@]}" storage ls "$GCP_BUCKET/$sub" >/dev/null 2>&1 || continue
  mkdir -p "$ROOT_DIR/$sub"
  "${GC[@]}" storage rsync "$GCP_BUCKET/$sub" "$ROOT_DIR/$sub" --recursive
  echo "Pulled to $sub"
done
