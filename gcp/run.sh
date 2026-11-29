#!/usr/bin/env bash
# Launch a model's BUSI text suite on its VM in the background, surviving SSH disconnects.
#   bash gcp/run.sh unibiomed 20      # smoke test (20 images)
#   bash gcp/run.sh unibiomed         # full run
#   bash gcp/run.sh medplib 20        # runs on the A100 VM
# Watch:   bash gcp/logs.sh unibiomed      Fetch:   bash gcp/pull.sh
# Results are copied to the bucket when the run ends (also after a crash). With AUTO_STOP=1
# (default) the VM then shuts itself down; the next run.sh starts it again.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

model="${1:?usage: gcp/run.sh unibiomed|medplib|medsam3 [limit]}"
limit="${2:-}"
vm=$(vm_for "$model")
sub=$([[ -n "$limit" ]] && echo results/smoke/busi_text || echo results/busi_text)
box_sub="${sub}_box"  # Medical SAM3 box + text (joint) results

bash "$GCP_DIR/push.sh" >/dev/null
"${GCZ[@]}" instances start "$vm" --zone "$GCP_ZONE" >/dev/null 2>&1 || true
wait_for_ssh "$vm"
ssh_vm "$vm" "
  gcloud storage rsync $GCP_BUCKET/code ~/project --recursive --quiet &&
  mkdir -p ~/logs ~/project/$sub ~/project/$box_sub &&
  gcloud storage rsync $GCP_BUCKET/$sub ~/project/$sub --recursive --quiet 2>/dev/null || true
  gcloud storage rsync $GCP_BUCKET/$box_sub ~/project/$box_sub --recursive --quiet 2>/dev/null || true
  cd ~/project && nohup bash -c '
    CONDITIONS=\"${CONDITIONS:-}\" ${JOINT_CONDITIONS+JOINT_CONDITIONS=\"$JOINT_CONDITIONS\"} bash scripts/run_text_suite_busi.sh $model $limit; status=\$?
    gcloud storage rsync ~/project/$sub $GCP_BUCKET/$sub --recursive --quiet
    [ -n \"\$(ls -A ~/project/$box_sub)\" ] && gcloud storage rsync ~/project/$box_sub $GCP_BUCKET/$box_sub --recursive --quiet
    echo \"exit status \$status\"
    if [[ \"${AUTO_STOP:-1}\" == 1 ]] && ! pgrep -f \"[r]un_inference.py\" >/dev/null; then
      echo \"AUTO_STOP: no other runs active, shutting the VM down\"; sudo shutdown -h now
    fi' > ~/logs/$model.log 2>&1 < /dev/null &
  echo started $model on $vm, log ~/logs/$model.log
"
