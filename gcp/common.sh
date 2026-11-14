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

# vm_for <model> -> VM name. MedPLIB needs the 40 GB A100; the rest fit on an L4.
vm_for() {
  case "$1" in
    medplib) echo "$VM_A100" ;;
    unibiomed|medsam3|medsam|biomedparse|l4) echo "$VM_L4" ;;
    a100) echo "$VM_A100" ;;
    *) echo "unknown model or VM class: $1" >&2; return 1 ;;
  esac
}

# ssh_vm <vm> <command...>: run a command on the VM in a login shell.
ssh_vm() {
  local vm="$1"; shift
  "${GCZ[@]}" ssh "$vm" --zone "$GCP_ZONE" --command "bash -lc $(printf '%q' "$*")"
}
