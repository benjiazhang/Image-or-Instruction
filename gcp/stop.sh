#!/usr/bin/env bash
# Stop VMs so GPUs stop billing (disks still bill while stopped): bash gcp/stop.sh [l4|t4|a100]
# When the results are pulled and committed, delete the VMs to stop disk billing too:
#   gcloud compute instances delete ioi-l4 ioi-a100 --zone us-central1-a
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
for class in ${1:-l4 t4 a100}; do
  vm=$(vm_for "$class")
  "${GCZ[@]}" instances stop "$vm" --zone "$GCP_ZONE" 2>/dev/null && echo "stopped $vm" || echo "$vm not running"
done
