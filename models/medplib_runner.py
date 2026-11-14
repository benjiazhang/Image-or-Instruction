"""MedPLIB (LLaVA-style 7B MLLM with MoE + SAM-Med2D decoder), https://github.com/shawnhuang497/medplib

Follows model/eval/vqa_infer.py (validate_seg): the model is built the same way and each
sample goes through the repo's own LazySupervisedDataset + collator, so preprocessing
matches the published pixel-grounding evaluation. We call `evaluate(..., inference_demo=True)`
so that a reply without a <SEG> token returns no mask (an abstention) instead of a forced one.

Needs the cloned repo on sys.path: set MEDPLIB_ROOT or pass repo_root.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

from common.io import save_mask
from models.base import Prediction, Runner

ASSISTANT_COLON = 29901  # token id of ":" in "ASSISTANT:"; vqa_infer.py cuts the prompt here


class MedPLIBRunner(Runner):
    name = "medplib"
    native_template = "Please segment the {target} in this image."
    # Text-suite phrases such as "tumor in this breast ultrasound image" already locate the
    # target, so the shared-phrase wrapper omits the trailing "in this image".
    phrase_template = "Please segment the {target}."

    def __init__(self, model_path: str, vision_tower: str, sam_med2d_ckpt: str,
                 repo_root: str | None = None, mask_threshold: float = 0.1, **_):
        repo_root = repo_root or os.environ["MEDPLIB_ROOT"]
        sys.path.insert(0, repo_root)
        # The MoE layers are deepspeed's, which route tokens with all_to_all and need a process
        # group. vqa_infer.py gets one from the `deepspeed` launcher; start a one-process group.
        import deepspeed
        for k, v in {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1",
                     "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29500"}.items():
            os.environ.setdefault(k, v)
        deepspeed.init_distributed(dist_backend="nccl")
        import transformers
        from datasets import DataCollatorForSupervisedDataset, LazySupervisedDataset
        from model.eval.vqa_infer import cast_images_clip, parse_args
        from model.medplib import conversation as conversation_lib
        from model.MedPLIB import MedPLIBForCausalLM
        from utils.utils import IMAGE_TOKEN_INDEX, dict_to_cuda

        self._collate, self._cast, self._to_cuda = DataCollatorForSupervisedDataset, cast_images_clip, dict_to_cuda
        self._image_token = IMAGE_TOKEN_INDEX
        self.mask_threshold = mask_threshold  # vqa_infer.py thresholds sigmoid at 0.1
        self.tmp = Path(tempfile.mkdtemp(prefix="medplib_"))
        empty_json = self.tmp / "empty.json"
        empty_json.write_text("[]")

        # Same flags as the README's pixel-grounding eval command.
        args = parse_args([
            "--version", model_path, "--vision_tower", vision_tower,
            "--vision_pretrained", sam_med2d_ckpt, "--val_data_path", str(empty_json),
            "--image_folder", "/", "--answer_type", "open",
            "--eval_seg", "--moe_enable", "--region_fea_adapter", "--precision", "bf16",
        ])
        tok = transformers.AutoTokenizer.from_pretrained(
            args.version, model_max_length=args.model_max_length,
            padding_side="right", use_fast=False, legacy=True,
        )
        args.seg_token_idx = tok("<SEG>", add_special_tokens=False).input_ids[0]
        conversation_lib.default_conversation = conversation_lib.conv_templates["v1"]

        # The released config.json keeps the authors' local CLIP path in mm_vision_tower, which the
        # vision-tower builder reads before vision_tower; point it at our copy.
        config = MedPLIBForCausalLM.config_class.from_pretrained(args.version)
        config.mm_vision_tower = vision_tower
        model_args = vars(args)
        model_args["test_only"] = True
        model = MedPLIBForCausalLM.from_pretrained(
            args.version, config=config, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            ignore_mismatched_sizes=True, **model_args,
        )
        model.config.eos_token_id = tok.eos_token_id
        model.config.bos_token_id = tok.bos_token_id
        model.config.pad_token_id = tok.pad_token_id
        model.resize_token_embeddings(len(tok))
        model.to(dtype=torch.bfloat16, device=0)
        model.eval()

        data_args = types.SimpleNamespace(
            image_folder="/", image_aspect_ratio=args.image_aspect_ratio, is_multimodal=True,
            mm_use_im_start_end=args.use_mm_start_end, icl_mask_mode=args.icl_mask_mode,
            icl_mask_encoder=False, mask_encoder_token_count=args.mask_encoder_token_count,
            mm_token_compress=False, mm_compressed_token_count=args.mm_compressed_token_count,
            image_processor=model.get_model().get_vision_tower().image_processor,
        )
        self.dataset = LazySupervisedDataset(str(empty_json), tok, data_args, args.sam_img_size)
        self.model, self.tok = model, tok
        self._patch_seg_token_mask()

    def _patch_seg_token_mask(self) -> None:
        """Work around an off-by-one in MedPLIB's evaluate() (upstream commit 5ab54bc, 2026-07).

        evaluate() concatenates generate()'s hidden states, which cover every output token except
        the last one (that token is never fed back in), but builds the SEG mask from all
        output_ids, so the mask is one entry longer and indexing raises IndexError. The mask's
        last entry is always False (build_seg_token_mask marks position i when token i+1 is SEG),
        so dropping it reproduces LISA's original indexing exactly. Only evaluate() calls it
        with generated ids; training forward() is unaffected because inference never runs it.
        """
        original = self.model.build_seg_token_mask

        def trimmed(input_ids, *args, **kwargs):
            mask = original(input_ids, *args, **kwargs)
            assert not mask[:, -1].any(), "unexpected SEG mark on the last position"
            return mask[:, :-1]

        self.model.build_seg_token_mask = trimmed

    def set_image(self, image: np.ndarray, path: str) -> None:
        # The collator takes the output size from the answer's mask, so it gets a blank
        # placeholder mask of the image's size. Ground truth never reaches the model.
        self.path = path
        self.blank = self.tmp / f"blank_{image.shape[0]}x{image.shape[1]}.png"
        if not self.blank.exists():
            save_mask(np.zeros(image.shape[:2], dtype=bool), self.blank)

    @torch.inference_mode()
    def predict(self, prompt: dict) -> Prediction:
        text = self.instruction(prompt)
        self.dataset.list_data_dict = [{
            "id": prompt["prompt_id"], "image": self.path,
            "conversations": [
                {"from": "human", "value": "<image>\n" + text},
                {"from": "gpt", "value": f"<SEG><mask>{self.blank}</mask>"},
            ],
        }]
        batch = self._to_cuda(self._collate([self.dataset[0]], inference=True))
        batch["images"] = batch["images"].bfloat16()
        batch["images_clip"] = self._cast(batch["images_clip"], torch.bfloat16)
        cut = (batch["input_ids"] == ASSISTANT_COLON).nonzero(as_tuple=True)[1][-1] + 1
        output_ids, pred_masks = self.model.evaluate(
            batch["images_clip"], batch["images"], batch["input_ids"][:, :cut],
            batch["resize_list"], batch["label_list"], max_new_tokens=512, tokenizer=self.tok,
            attention_mask=batch["attention_mask"][:, :cut], inference_demo=True,
        )
        ids = output_ids[0][output_ids[0] != self._image_token]
        reply = self.tok.decode(ids, skip_special_tokens=False)
        reply = reply.split("ASSISTANT:")[-1].replace("</s>", "").strip()

        mask = None
        if len(pred_masks) > 0 and pred_masks[0].shape[0] > 0:
            probs = torch.sigmoid(pred_masks[0].float())
            mask = (probs > self.mask_threshold).any(dim=0).cpu().numpy()
            mask = mask if mask.any() else None
        return Prediction(mask=mask, text=reply, instruction=text)
