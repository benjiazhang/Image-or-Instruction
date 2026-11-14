"""UniBiomed (InternVL2.5 + SAM2), https://github.com/Luffy03/UniBiomed

Follows demo/demo_seg2D.py: the HF checkpoint ships its own modeling code
(trust_remote_code), and `predict_forward` returns the generated text plus one mask per
[SEG] token. No [SEG] token -> empty mask list, which we record as an abstention.
"""

from __future__ import annotations

import re

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

from models.base import Prediction, Runner

# Phrasings taken from the repo's demos (demo_seg2D.py and demo_disease.py).
NATIVE_SEG = "<image>Please segment {target}."
NATIVE_OPEN = ("<image>Can we observe any signs of abnormality? "
               "Please respond with interleaved segmentation masks for the corresponding parts.")


class UniBiomedRunner(Runner):
    name = "unibiomed"
    native_template = NATIVE_SEG
    phrase_template = NATIVE_SEG

    def __init__(self, model_path: str = "Luffy503/UniBiomed", **_):
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype="auto", device_map="auto", trust_remote_code=True
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    def instruction(self, prompt: dict) -> str:
        if prompt["template"] == "open":
            return NATIVE_OPEN
        text = super().instruction(prompt)
        return text if text.startswith("<image>") else "<image>" + text

    def set_image(self, image: np.ndarray, path: str) -> None:
        self.pil = Image.fromarray(image)

    @torch.inference_mode()
    def predict(self, prompt: dict) -> Prediction:
        text = self.instruction(prompt)
        out = self.model.predict_forward(image=self.pil, text=text, tokenizer=self.tokenizer)
        masks = out["prediction_masks"]  # list over [SEG] tokens of (n_frames, H, W) bool arrays
        mask = None
        if len(masks) > 0:
            mask = np.zeros(masks[0].shape[-2:], dtype=bool)
            for m in masks:
                mask |= np.asarray(m)[0].astype(bool)
            mask = mask if mask.any() else None
        reply = re.sub(r"<\|.*?\|>|</s>", "", out["prediction"]).strip()
        return Prediction(mask=mask, text=reply, instruction=text)
