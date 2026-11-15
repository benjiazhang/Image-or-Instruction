#!/usr/bin/env bash
# Sync code + data onto a VM and build its model environments and weights (idempotent).
#   bash gcp/setup_vm.sh l4      # UniBiomed + Medical SAM3 + BiomedParse on the L4 VM
#   bash gcp/setup_vm.sh t4      # BiomedParse fallback on the T4 VM
#   bash gcp/setup_vm.sh a100    # MedPLIB on the A100 VM
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

class="${1:?usage: gcp/setup_vm.sh l4|t4|a100 [models]}"
vm=$(vm_for "$class")
case "$class" in
  l4) default_models=unibiomed,medsam3,biomedparse ;;
  t4) default_models=biomedparse ;;
  a100) default_models=medplib ;;
esac
models="${2:-$default_models}"

"${GCZ[@]}" instances start "$vm" --zone "$GCP_ZONE" >/dev/null 2>&1 || true
wait_for_ssh "$vm"
ssh_vm "$vm" "
  mkdir -p ~/project &&
  gcloud storage rsync $GCP_BUCKET/code ~/project --recursive &&
  for sub in data/BUSI-reconstructed/images data/processed data/manifests; do
    gcloud storage rsync $GCP_BUCKET/\$sub ~/project/\$sub --recursive; done &&
  set -o pipefail &&
  bash ~/project/gcp/vm/setup_envs.sh $models 2>&1 | tee ~/setup_envs.log
"
echo "Setup done. $vm is still RUNNING and billing. Start a run (it auto-stops after) or: bash gcp/stop.sh $class"
