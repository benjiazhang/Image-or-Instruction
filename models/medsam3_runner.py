"""Medical SAM3 (SAM3 fully fine-tuned on medical data), https://github.com/AIM-Research-Lab/Medical-SAM3

Uses the repo's inference/sam3_inference.py wrapper (SAM3Model) with checkpoint_2D.pt, so
the weights load locally and facebook/sam3 access is not needed. SAM3 is a detector: for a
prompt it returns every candidate instance whose presence-weighted score passes
`confidence_threshold` (0.1), each with its own mask. `mask_selection` turns that list into one mask:
  top1   (default) the highest-scoring candidate only, as in the Medical SAM3 paper
         ("we select the highest-confidence mask generated from the text prompt", Sec. 4.2)
  union  every candidate above threshold merged; the rule used before 2026-11-13, kept so the
         earlier results (e.g. results/busi/medsam3) can be reproduced
No candidate above threshold -> abstention (empty mask), under either rule.

Joint prompts use SAM3's native concept + exemplar mode: `set_text_prompt` stores the
language features, and a following `add_geometric_prompt` keeps them (it only substitutes
the dummy text "visual" when no text was set), so one forward pass sees both the phrase
and the box. Note that a SAM3 box is a positive *exemplar* of the concept, not a SAM-style
"segment inside this box" prompt; the decoy analysis measures which one dominates.

Needs the cloned repo: set MEDSAM3_ROOT or pass repo_root.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

from models.base import Prediction, Runner, text_target

# SAM3 is prompted with short noun phrases rather than sentences.
NOUN_TEMPLATES = {"native": "{target}", "para1": "a {target}", "para2": "{target} region", "open": "abnormality"}


class MedSAM3Runner(Runner):
    name = "medsam3"
    legacy_mask_selection = "union"  # what run_metadata.json files written before this option mean
    supports_box = True
    supports_joint = True

    def __init__(self, checkpoint: str, repo_root: str | None = None,
                 confidence_threshold: float = 0.1, mask_selection: str = "top1", **_):
        if mask_selection not in ("top1", "union"):
            raise ValueError(f"mask_selection must be top1 or union, not {mask_selection!r}")
        self.mask_selection = mask_selection
        repo_root = Path(repo_root or os.environ["MEDSAM3_ROOT"])
        sys.path.insert(0, str(repo_root / "inference"))
        import sam3_inference
        from sam3_inference import SAM3Model

        # load_model() reads SAM3_ROOT/assets/... but the module never defines it (repo bug as of b610242).
        sam3_inference.SAM3_ROOT = repo_root
        self.sam = SAM3Model(confidence_threshold=confidence_threshold, checkpoint_path=checkpoint)
        self.sam.load_model()

    def instruction(self, prompt: dict) -> str:
        if prompt.get("phrase") is not None:  # shared text-suite phrase, used verbatim
            return prompt["phrase"]
        return NOUN_TEMPLATES[prompt["template"]].format(target=text_target(prompt))

    def set_image(self, image: np.ndarray, path: str) -> None:
        self.shape = image.shape[:2]
        self.state = self.sam.encode_image(image)

    @torch.inference_mode()
    def predict(self, prompt: dict) -> Prediction:
        proc = self.sam.processor
        proc.reset_all_prompts(self.state)
        text = None if prompt["kind"] == "box" else self.instruction(prompt)
        if text is not None:
            state = proc.set_text_prompt(state=self.state, prompt=text)
        if prompt["kind"] in ("box", "joint"):
            x0, y0, x1, y1 = prompt["box"]
            h, w = self.shape
            # Normalised cx, cy, w, h, as in SAM3Model.predict_box.
            box = [(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h]
            state = proc.add_geometric_prompt(state=self.state, box=box, label=True)

        masks, scores = state["masks"], state["scores"]
        if masks is None or len(masks) == 0:
            return Prediction(mask=None, score=0.0, instruction=text)
        masks = masks.squeeze(1)  # (N, H, W), one per candidate above threshold
        if self.mask_selection == "top1":
            mask = masks[int(scores.argmax())]
        else:
            mask = masks.any(dim=0)
        mask = mask.cpu().numpy()
        return Prediction(mask=mask if mask.any() else None, score=float(scores.max()), instruction=text)
