# Google Cloud GPU runs (text-prompt suite)

Two VMs, one per GPU class, sharing one Cloud Storage bucket for code, data and results:

| VM | Machine | GPU | Models |
|---|---|---|---|
| `ioi-l4` | `g2-standard-8` | 1× L4 24 GB | BiomedParse v1, UniBiomed, Medical SAM3 (also MedSAM) |
| `ioi-a100` | `a2-highgpu-1g` | 1× A100 40 GB | MedPLIB-7b-2e (~24 GB bf16 weights + activations) |

Each model has its own Python env on the VM (`~/envs/<model>`) with the same pins as
`modal_app.py`, because their torch/transformers versions conflict. Inference writes to
`results/busi_text/<model>/` on the VM. The results are copied to the bucket when a run ends, and `gcp/pull.sh`
brings them to the Mac for analysis.

## One-time setup (on your Mac)

```bash
brew install --cask gcloud-cli                     # already done on this Mac
gcloud auth login                                  # sign in as the account with credits
gcloud projects create image-or-instruction-<suffix> # or reuse an existing project
gcloud billing projects link <project-id> --billing-account <id>   # gcloud billing accounts list
cp gcp/config.example.env gcp/config.env           # then set GCP_PROJECT and GCP_BUCKET
```

**GPU quota.** New projects start with a GPU quota of 0. In the console, open
*IAM & Admin → Quotas*. Request `GPUS_ALL_REGIONS` = 1 (or 2 to run both VMs at once). Also request
`NVIDIA_L4_GPUS` and `NVIDIA_A100_GPUS` = 1 in `us-central1`. Approval is usually quick for
small requests on a billed account. Free-trial credits cannot be used for GPUs until the account is
upgraded to a paid billing account (the credits still apply after upgrading).

## Per VM

```bash
bash gcp/create_vm.sh l4          # creates bucket + VM (Deep Learning VM image, NVIDIA driver preinstalled)
bash gcp/push.sh                  # code + data/raw, data/processed, data/manifests -> bucket
bash gcp/setup_vm.sh l4 biomedparse # BiomedParse v1 env + weights (~25 min first time)

bash gcp/create_vm.sh a100
bash gcp/setup_vm.sh a100         # env + weights for medplib (~28 GB of weights)
```

## Running

Always start with a 20-image smoke test, then inspect the results before the full run:

```bash
bash gcp/run.sh unibiomed 20      # background job on ioi-l4; safe to close the terminal
bash gcp/logs.sh unibiomed        # tail log + GPU use
bash gcp/pull.sh smoke            # -> results/smoke/busi_text
bash scripts/analyze_text_suite_busi.sh smoke

# BiomedParse uses the same frozen text prompts, but no box/joint prompts.
bash gcp/run.sh biomedparse 20
bash gcp/logs.sh biomedparse
bash gcp/pull.sh smoke && bash scripts/analyze_text_suite_busi.sh smoke
```

Then the full runs (763 single-lesion images each; resumable, so rerun the same command after a preemption or crash):

```bash
bash gcp/run.sh unibiomed
bash gcp/run.sh biomedparse        # text suite only
bash gcp/run.sh medsam3           # text suite + joint box+text suite
bash gcp/run.sh medplib           # on ioi-a100
bash gcp/pull.sh && bash scripts/analyze_text_suite_busi.sh
```

UniBiomed and Medical SAM3 share the L4, so run them one after the other, not at the same time.

## Keeping costs down

Expected total for the whole BUSI text suite: about $45–55 on-demand, or about $25 with Spot VMs.

| Cost | Rate | What to do |
|---|---|---|
| A100 VM running | ~$3.70/h (~$89/day) | Never leave it idle |
| L4 VM running | ~$0.85/h (~$20/day) | Never leave it idle |
| Boot disks (150 + 120 GB) | ~$27/month, **even while stopped** | Delete the VMs when finished |
| Bucket | a few cents | Leave it |

- **Auto-stop.** With `AUTO_STOP=1` (the default), a VM shuts itself down when a run ends and no
  other run is active. The next `gcp/run.sh` starts it again. `create_vm.sh` and `setup_vm.sh` leave
  the VM running, so stop it yourself if you don't start a run right after.
- **Stop manually:** `bash gcp/stop.sh` (both VMs) or `bash gcp/stop.sh a100`.
- **Check nothing is running:** `gcloud compute instances list` (STATUS should be TERMINATED).
- **When the study is done** and results are pulled and committed, delete the VMs:
  `gcloud compute instances delete ioi-l4 ioi-a100 --zone us-central1-a`
- **Budget alert.** Billing → Budgets & alerts → a $100 budget with emails at 50/90/100%.
  It only emails; it does not stop spending.
- **Spot.** Set `VM_SPOT=1` before `create_vm.sh` for roughly a third of the price (needs the
  *Preemptible* GPU quotas). Runs are resumable, so a preemption only means rerunning `run.sh`.
