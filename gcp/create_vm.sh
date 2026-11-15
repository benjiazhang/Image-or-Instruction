#!/usr/bin/env bash
# Create (once) a GPU VM: bash gcp/create_vm.sh l4 | t4 | a100
# Also enables the Compute and Storage APIs and creates the bucket on first use.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

class="${1:?usage: gcp/create_vm.sh l4|t4|a100}"
case "$class" in
  l4)   vm="$VM_L4";   machine="$VM_L4_MACHINE";   disk="${VM_DISK_GB_L4:-${VM_DISK_GB:-150}}" ;;
  t4)   vm="$VM_T4";   machine="$VM_T4_MACHINE";   disk="${VM_DISK_GB_T4:-100}" ;;
  a100) vm="$VM_A100"; machine="$VM_A100_MACHINE"; disk="${VM_DISK_GB_A100:-${VM_DISK_GB:-120}}" ;;
  *) echo "usage: gcp/create_vm.sh l4|t4|a100" >&2; exit 1 ;;
esac

"${GC[@]}" services enable compute.googleapis.com storage.googleapis.com
if ! "${GC[@]}" storage buckets describe "$GCP_BUCKET" >/dev/null 2>&1; then
  "${GC[@]}" storage buckets create "$GCP_BUCKET" --location "${GCP_ZONE%-*}" --uniform-bucket-level-access
fi

if "${GCZ[@]}" instances describe "$vm" --zone "$GCP_ZONE" >/dev/null 2>&1; then
  echo "$vm already exists. Start it with: gcloud compute instances start $vm --zone $GCP_ZONE"
  exit 0
fi

if ! "${GCZ[@]}" images describe-from-family "$VM_IMAGE_FAMILY" --project "$VM_IMAGE_PROJECT" >/dev/null 2>&1; then
  echo "Image family $VM_IMAGE_FAMILY not found. Current GPU families:" >&2
  "${GCZ[@]}" images list --project "$VM_IMAGE_PROJECT" --no-standard-images \
    --filter="family~common-cu" --format="value(family)" | sort -u >&2
  echo "Set VM_IMAGE_FAMILY in gcp/config.env to one of these." >&2
  exit 1
fi

spot=()
[[ "${VM_SPOT:-0}" == "1" ]] && spot=(--provisioning-model=SPOT --instance-termination-action=STOP)

accelerator=()
[[ "$class" == "t4" ]] && accelerator=(--accelerator type=nvidia-tesla-t4,count=1)

# g2 (L4) and a2 (A100) carry their GPUs. N1 needs an explicit T4 attachment.
"${GCZ[@]}" instances create "$vm" \
  --zone "$GCP_ZONE" --machine-type "$machine" \
  --image-project "$VM_IMAGE_PROJECT" --image-family "$VM_IMAGE_FAMILY" \
  --boot-disk-size "${disk}GB" --boot-disk-type pd-balanced \
  --maintenance-policy TERMINATE --scopes cloud-platform \
  --metadata install-nvidia-driver=True ${accelerator[@]+"${accelerator[@]}"} ${spot[@]+"${spot[@]}"}

echo
echo "Created $vm. It is RUNNING and billing now."
echo "Next: bash gcp/push.sh && bash gcp/setup_vm.sh $class   (then bash gcp/stop.sh $class if you pause)"
