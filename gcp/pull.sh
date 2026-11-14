#!/usr/bin/env bash
# Copy text-suite results (predictions, masks, metadata) from the bucket to this Mac.
#   bash gcp/pull.sh          # results/busi_text
#   bash gcp/pull.sh smoke    # results/smoke/busi_text
# Also pulls straight from running VMs first, so partial progress is included.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
sub=$([[ "${1:-}" == "smoke" ]] && echo results/smoke/busi_text || echo results/busi_text)

for vm in "$VM_L4" "$VM_A100"; do
  status=$("${GCZ[@]}" instances describe "$vm" --zone "$GCP_ZONE" --format 'value(status)' 2>/dev/null || true)
  [[ "$status" == RUNNING ]] && ssh_vm "$vm" \
    "[ -d ~/project/$sub ] && gcloud storage rsync ~/project/$sub $GCP_BUCKET/$sub --recursive --quiet || true"
done
mkdir -p "$ROOT_DIR/$sub"
"${GC[@]}" storage rsync "$GCP_BUCKET/$sub" "$ROOT_DIR/$sub" --recursive
echo "Pulled to $sub"
