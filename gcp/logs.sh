#!/usr/bin/env bash
# Show the tail of a model's run log and GPU use:  bash gcp/logs.sh unibiomed [lines]
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
model="${1:?usage: gcp/logs.sh <model> [lines]}"
ssh_vm "$(vm_for "$model")" "tail -n ${2:-30} ~/logs/$model.log; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader"
