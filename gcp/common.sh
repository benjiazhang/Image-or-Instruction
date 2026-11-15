# Sourced by gcp/*.sh. Loads gcp/config.env and maps a model to its VM.
set -euo pipefail

GCP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$GCP_DIR/.." && pwd)"
CONFIG="$GCP_DIR/config.env"
[[ -f "$CONFIG" ]] || { echo "Missing $CONFIG. Run: cp gcp/config.example.env gcp/config.env and edit it." >&2; exit 1; }
# shellcheck disable=SC1090
source "$CONFIG"
command -v gcloud >/dev/null || { echo "gcloud not found; see gcp/README.md (brew install --cask gcloud-cli)." >&2; exit 1; }

GC=(gcloud --project "$GCP_PROJECT")
GCZ=(gcloud --project "$GCP_PROJECT" compute --quiet)

# vm_for <model> -> VM name. BiomedParse may use the temporary T4 fallback.
vm_for() {
  case "$1" in
    medplib) echo "$VM_A100" ;;
    biomedparse) echo "${VM_BIOMEDPARSE:-$VM_L4}" ;;
    unibiomed|medsam3|medsam|l4) echo "$VM_L4" ;;
    t4) echo "$VM_T4" ;;
    a100) echo "$VM_A100" ;;
    *) echo "unknown model or VM class: $1" >&2; return 1 ;;
  esac
}

# ssh_vm <vm> <command...>: run a command on the VM in a login shell.
ssh_vm() {
  local vm="$1"; shift
  "${GCZ[@]}" ssh "$vm" --zone "$GCP_ZONE" --command "bash -lc $(printf '%q' "$*")"
}

# A stopped GPU VM can report RUNNING before its network and SSH service are ready.
# Wait quietly rather than failing setup/run on that short boot window.
wait_for_ssh() {  # wait_for_ssh <vm> [attempts]
  local vm="$1" attempts="${2:-24}" attempt
  printf 'Waiting for SSH on %s' "$vm"
  for ((attempt = 1; attempt <= attempts; attempt++)); do
    if ssh_vm "$vm" 'true' >/dev/null 2>&1; then
      printf '\n'
      return 0
    fi
    printf '.'
    sleep 10
  done
  printf '\nSSH was not ready after %s seconds. Check the VM network and retry.\n' "$((attempts * 10))" >&2
  return 1
}
