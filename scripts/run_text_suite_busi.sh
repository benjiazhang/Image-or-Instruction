#!/usr/bin/env bash
# BUSI shared text-prompt suite (Task 1, P2) for one model, inference only.
#
#   bash scripts/run_text_suite_busi.sh unibiomed 20     # 20-image smoke test -> results/smoke/busi_text
#   bash scripts/run_text_suite_busi.sh unibiomed        # all 763 images      -> results/busi_text
#   bash scripts/run_text_suite_busi.sh medsam3          # text -> results/busi_text, box + text -> results/busi_text_box
#   bash scripts/run_text_suite_busi.sh medplib
#   bash scripts/run_text_suite_busi.sh biomedparse 20 # GPU smoke test
#
# Conditions (prompts/busi_text_v2.jsonl, from prompts/make_text_prompts.py):
#   text, all models:     correct, para1, para2, wrong, open      (763 single-lesion/normal images; normal images = normal_target)
#   joint, Medical SAM3:  joint_box_correct, joint_box_decoy_01..04, joint_box_normal_01..04  (-> results/busi_text_box)
# Override with JOINT_CONDITIONS=... (empty to skip the box + text run).
# Override with CONDITIONS=... (e.g. CONDITIONS=box_correct,box_expanded_10 for SAM3 box mode).
#
# Paths default to the GCP VM layout from gcp/vm/setup_envs.sh; override with
# PYTHON, WEIGHTS, THIRD_PARTY. Resumable: completed prompt IDs are skipped.
set -euo pipefail

model="${1:?usage: run_text_suite_busi.sh unibiomed|medplib|medsam3|biomedparse [limit]}"
limit="${2:-}"
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON:-$HOME/envs/$model/bin/python}"
weights="${WEIGHTS:-$HOME/weights}"
third_party="${THIRD_PARTY:-$HOME/third_party}"
manifest="$root_dir/data/manifests/busi_single_lesion.csv"
prompts="$root_dir/prompts/busi_text_v2.jsonl"
if [[ -n "$limit" ]]; then result_root="$root_dir/results/smoke"; else result_root="$root_dir/results"; fi
result_dir="$result_root/busi_text"
box_result_dir="$result_root/busi_text_box"  # Medical SAM3 box + text (joint) rows
text_conditions="correct,para1,para2,wrong,open"
joint_conditions="joint_box_correct,joint_box_decoy,joint_box_normal"
export MPLCONFIGDIR="$result_dir/.matplotlib"

case "$model" in
  unibiomed)
    conditions="${CONDITIONS:-$text_conditions}"
    model_args=(--model-path "$weights/unibiomed") ;;
  medplib)
    conditions="${CONDITIONS:-$text_conditions}"
    model_args=(--repo-root "$third_party/medplib" --model-path "$weights/medplib"
                --vision-tower "$weights/clip-vit-large-patch14-336"
                --sam-med2d-ckpt "$weights/sam-med2d/sam-med2d_b.pth") ;;
  medsam3)
    conditions="${CONDITIONS:-$text_conditions}"
    joint="${JOINT_CONDITIONS-$joint_conditions}"
    model_args=(--repo-root "$third_party/Medical-SAM3" --checkpoint "$weights/medsam3/checkpoint_2D.pt") ;;
  biomedparse)
    # BiomedParse v1 is text-only: do not include box or joint rows.
    conditions="${CONDITIONS:-$text_conditions}"
    model_args=(--repo-root "$third_party/BiomedParse" --checkpoint "$weights/biomedparse/biomedparse_v1.pt") ;;
  *) echo "unknown text-panel model: $model" >&2; exit 1 ;;
esac

[[ -x "$python_bin" ]] || { echo "Missing $python_bin. Run gcp/setup_vm.sh (or set PYTHON)." >&2; exit 1; }

cd "$root_dir"
# The prompt file is committed; the single-lesion manifest lives under the git-ignored data/.
# Rebuild whichever is missing from the full BUSI manifest and the frozen box file, so joint
# boxes stay byte-identical to the MedSAM decoy/normal experiment. Deterministic: same output
# on every machine.
if [[ ! -f "$prompts" || ! -f "$manifest" ]]; then
  "$python_bin" prompts/make_text_prompts.py --manifest data/manifests/busi.csv \
    --box-prompts prompts/busi_decoy_v1.jsonl --exclude-multi-lesion \
    --out-manifest "$manifest" --out "$prompts"
fi

"$python_bin" eval/validate_experiment.py --manifest "$manifest" --prompts "$prompts" \
  --require-balanced-decoys --out "$result_dir/preflight.json" >/dev/null

"$python_bin" run_inference.py --model "$model" "${model_args[@]}" \
  --manifest "$manifest" --prompts "$prompts" --out "$result_dir" \
  --conditions "$conditions" ${limit:+--limit "$limit"}

if [[ -n "${joint:-}" ]]; then
  "$python_bin" run_inference.py --model "$model" "${model_args[@]}" \
    --manifest "$manifest" --prompts "$prompts" --out "$box_result_dir" \
    --conditions "$joint" ${limit:+--limit "$limit"}
  echo "$model box + text inference complete: $box_result_dir/$model"
fi

echo
echo "$model text suite inference complete: $result_dir/$model"
echo "Analyze locally with: bash scripts/analyze_text_suite_busi.sh${limit:+ smoke}"
