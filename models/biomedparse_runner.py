"""BiomedParse v1 text-prompted 2D segmentation runner.

This runner targets the official repository's ``inference`` branch, which is the
2D implementation compatible with ``biomedparse_v1.pt``. Do not point it at the
current v2 branch/checkpoint: that is a different, volume-oriented architecture.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models.base import Prediction, Runner


PROMPT_TEMPLATES = {
    "native": "{target}",
    "para1": "the {target} in this image",
    "para2": "{target} region",
    "open": "abnormality",
}


class BiomedParseRunner(Runner):
    name = "biomedparse"

    def __init__(self, checkpoint: str, repo_root: str | None = None, threshold: float = 0.5, **_):
        if not torch.cuda.is_available():
            raise RuntimeError("BiomedParse v1 inference requires a CUDA GPU")
        root = Path(repo_root or os.environ["BIOMEDPARSE_ROOT"]).resolve()
        if not (root / "configs" / "biomedparse_inference.yaml").is_file():
            raise FileNotFoundError(f"not a BiomedParse v1 inference checkout: {root}")
        # The official inference module reads inference_utils/target_dist.json
        # relative to its repository root at import time.
        old_cwd = Path.cwd()
        try:
            os.chdir(root)
            sys.path.insert(0, str(root))
            from inference_utils.inference import interactive_infer_image
            from modeling import build_model
            from modeling.BaseModel import BaseModel
            from utilities.arguments import load_opt_from_config_files
            from utilities.constants import BIOMED_CLASSES
            from utilities.distributed import init_distributed

            options = init_distributed(load_opt_from_config_files([str(root / "configs" / "biomedparse_inference.yaml")]))
            self.model = BaseModel(options, build_model(options)).from_pretrained(checkpoint).eval().cuda()
        finally:
            os.chdir(old_cwd)
        with torch.inference_mode():
            self.model.model.sem_seg_head.predictor.lang_encoder.get_text_embeddings(
                BIOMED_CLASSES + ["background"], is_eval=True
            )
        self.repo_root = root
        self.infer = interactive_infer_image
        self.threshold = threshold

    def instruction(self, prompt: dict) -> str:
        if prompt.get("phrase") is not None:  # shared text-suite phrase (make_text_prompts.py)
            return prompt["phrase"]
        return PROMPT_TEMPLATES[prompt["template"]].format(target=prompt["target"])

    def set_image(self, image: np.ndarray, path: str) -> None:
        self.image = Image.fromarray(image, mode="RGB")
        self.shape = image.shape[:2]

    @torch.inference_mode()
    def predict(self, prompt: dict) -> Prediction:
        if prompt["kind"] != "text":
            raise ValueError("BiomedParse v1 supports text prompts only")
        instruction = self.instruction(prompt)
        old_cwd = Path.cwd()
        try:
            os.chdir(self.repo_root)
            probability, predicted_labels = self.infer(self.model, self.image, [instruction])
        finally:
            os.chdir(old_cwd)
        probability = np.asarray(probability).squeeze()
        if probability.ndim != 2:
            raise ValueError(f"unexpected BiomedParse mask shape: {probability.shape}")
        # The official helper resizes its input to 1024 px before decoding. Bring its
        # probability map back to the original manifest image dimensions so every
        # runner satisfies the shared output contract.
        if probability.shape != self.shape:
            probability = F.interpolate(
                torch.from_numpy(probability).float()[None, None], size=self.shape,
                mode="bilinear", align_corners=False,
            ).squeeze().numpy()
        mask = probability > self.threshold
        return Prediction(
            mask=mask if mask.any() else None,
            text=", ".join(predicted_labels),
            score=float(probability.max()),
            instruction=instruction,
        )
