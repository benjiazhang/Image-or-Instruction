"""Medical SAM3 (SAM3 fully fine-tuned on medical data), https://github.com/AIM-Research-Lab/Medical-SAM3

Uses the repo's inference/sam3_inference.py wrapper (SAM3Model) with checkpoint_2D.pt, so
the weights load locally and facebook/sam3 access is not needed. SAM3 returns every
instance whose presence-weighted score passes `confidence_threshold`; we keep the union of
those masks and the top score. No instance above threshold -> abstention.

Needs the cloned repo: set MEDSAM3_ROOT or pass repo_root.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

from models.base import Prediction, Runner

# SAM3 is prompted with short noun phrases rather than sentences.
NOUN_TEMPLATES = {"native": "{target}", "para1": "a {target}", "para2": "{target} region", "open": "abnormality"}


class MedSAM3Runner(Runner):
    name = "medsam3"
    supports_box = True

    def __init__(self, checkpoint: str, repo_root: str | None = None,
                 confidence_threshold: float = 0.1, **_):
        repo_root = Path(repo_root or os.environ["MEDSAM3_ROOT"])
        sys.path.insert(0, str(repo_root / "inference"))
        import sam3_inference
        from sam3_inference import SAM3Model

        # load_model() reads SAM3_ROOT/assets/... but the module never defines it (repo bug as of b610242).
        sam3_inference.SAM3_ROOT = repo_root
        self.sam = SAM3Model(confidence_threshold=confidence_threshold, checkpoint_path=checkpoint)
        self.sam.load_model()

    def instruction(self, prompt: dict) -> str:
        return NOUN_TEMPLATES[prompt["template"]].format(target=prompt["target"])

    def set_image(self, image: np.ndarray, path: str) -> None:
        self.shape = image.shape[:2]
        self.state = self.sam.encode_image(image)

    @torch.inference_mode()
    def predict(self, prompt: dict) -> Prediction:
        proc = self.sam.processor
        proc.reset_all_prompts(self.state)
        if prompt["kind"] == "box":
            text = None
            x0, y0, x1, y1 = prompt["box"]
            h, w = self.shape
            # Normalised cx, cy, w, h, as in SAM3Model.predict_box.
            box = [(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h]
            state = proc.add_geometric_prompt(state=self.state, box=box, label=True)
        else:
            text = self.instruction(prompt)
            state = proc.set_text_prompt(state=self.state, prompt=text)

        masks, scores = state["masks"], state["scores"]
        if masks is None or len(masks) == 0:
            return Prediction(mask=None, score=0.0, instruction=text)
        mask = masks.squeeze(1).any(dim=0).cpu().numpy()
        return Prediction(mask=mask if mask.any() else None, score=float(scores.max()), instruction=text)
