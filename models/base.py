"""Common interface for all model runners.

Each runner lives in its own conda env, so this module imports nothing heavy.
A runner turns (image, prompt record) into a Prediction:
    mask      HxW bool at the original image size, or None when the model returns no mask
    text      the model's generated text (LLM-based models), else None
    score     the model's own confidence (e.g. SAM3 presence-weighted score), else None
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Paraphrased and open instructions shared by the LLM-based models. "native" phrasing is
# model-specific and defined in each runner, matching the phrasing used in its training data.
SHARED_TEMPLATES = {
    "para1": "Can you identify and outline the {target} in this image?",
    "para2": "Where is the {target}? Please output its segmentation mask.",
    "open": "Are there any signs of abnormality in this image? Please segment the abnormal region if there is one.",
}


def text_target(prompt: dict) -> str | None:
    """The exact target phrase of a text or joint prompt.

    Versioned text-suite files (prompts/make_text_prompts.py) store the phrase every
    text model receives, e.g. para1 = "tumor in this breast ultrasound image", so all
    models in the text panel get identical wording. Older prompt files have only
    ``target`` and leave the paraphrase to each runner's templates.
    """
    return prompt.get("phrase") or prompt.get("target")


@dataclass
class Prediction:
    mask: np.ndarray | None
    text: str | None = None
    score: float | None = None
    instruction: str | None = None


class Runner:
    name: str = "base"
    supports_box: bool = False
    supports_text: bool = True
    supports_joint: bool = False  # box + text in one forward pass (Medical SAM3)
    native_template: str = "Please segment the {target} in this image."
    # Sentence wrapped around a fixed target phrase; the phrase itself carries the paraphrase.
    phrase_template: str | None = None

    def instruction(self, prompt: dict) -> str:
        if prompt.get("phrase") is not None:
            return (self.phrase_template or self.native_template).format(target=prompt["phrase"])
        template = self.native_template if prompt["template"] == "native" else SHARED_TEMPLATES[prompt["template"]]
        return template.format(target=prompt["target"])

    def set_image(self, image: np.ndarray, path: str) -> None:
        """Called once per image before its prompts; runners may cache an image embedding."""
        self.image = image

    def supports_prompt(self, prompt: dict) -> bool:
        """Whether this runner can meaningfully answer a generated prompt."""
        return ((prompt["kind"] == "text" and self.supports_text) or
                (prompt["kind"] == "box" and self.supports_box) or
                (prompt["kind"] == "joint" and self.supports_joint))

    def predict(self, prompt: dict) -> Prediction:
        raise NotImplementedError


class ThresholdRunner(Runner):
    """CPU stand-in used by tests: segments bright pixels and ignores the instruction entirely,
    i.e. a perfectly image-driven model. Lets the pipeline run end to end without a GPU."""

    name = "dummy"
    supports_box = True
    supports_joint = True

    def predict(self, prompt: dict) -> Prediction:
        gray = self.image.mean(axis=2)
        mask = gray > 200
        return Prediction(mask=mask if mask.any() else None, text="dummy", score=float(mask.mean()),
                          instruction=self.instruction(prompt) if prompt["kind"] != "box" else None)


class RubberStampRunner(Runner):
    """CPU stand-in used by tests: a perfectly instruction-driven model. Fills any box it is
    given and returns a central disk for any text prompt, whatever the image shows."""

    name = "stamp"
    supports_box = True
    supports_joint = True

    def predict(self, prompt: dict) -> Prediction:
        h, w = self.image.shape[:2]
        mask = np.zeros((h, w), dtype=bool)
        if prompt["kind"] in ("box", "joint"):
            x0, y0, x1, y1 = prompt["box"]
            mask[y0:y1, x0:x1] = True
        else:
            yy, xx = np.ogrid[:h, :w]
            mask = (yy - h / 2) ** 2 + (xx - w / 2) ** 2 < (min(h, w) / 6) ** 2
        return Prediction(mask=mask, text="Sure, it is [SEG].", score=1.0,
                          instruction=self.instruction(prompt) if prompt["kind"] != "box" else None)


def get_runner(name: str, **kwargs) -> Runner:
    if name == "dummy":
        return ThresholdRunner()
    if name == "stamp":
        return RubberStampRunner()
    if name == "unibiomed":
        from models.unibiomed_runner import UniBiomedRunner
        return UniBiomedRunner(**kwargs)
    if name == "medplib":
        from models.medplib_runner import MedPLIBRunner
        return MedPLIBRunner(**kwargs)
    if name == "medsam3":
        from models.medsam3_runner import MedSAM3Runner
        return MedSAM3Runner(**kwargs)
    if name == "medsam":
        from models.medsam_runner import MedSAMRunner
        return MedSAMRunner(**kwargs)
    if name == "sammed2d":
        from models.sammed2d_runner import SAMMed2DRunner
        return SAMMed2DRunner(**kwargs)
    if name == "biomedparse":
        from models.biomedparse_runner import BiomedParseRunner
        return BiomedParseRunner(**kwargs)
    raise ValueError(f"unknown model {name}")
