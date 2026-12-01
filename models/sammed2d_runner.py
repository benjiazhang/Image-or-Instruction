"""SAM-Med2D ViT-B runner for native bounding-box prompting.

SAM-Med2D's official inference code resizes every image to 256x256 (or centers
smaller images in a 256x256 canvas), accepts a box in that coordinate system,
and selects the highest predicted-IoU mask. This runner follows that path while
using this project's manifest/prompt/result schema.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from models.base import Prediction, Runner


class SAMMed2DRunner(Runner):
    name = "sammed2d"
    supports_box = True
    supports_text = False

    def __init__(self, checkpoint: str, repo_root: str, device: str | None = None, **_):
        root = Path(repo_root)
        if not (root / "segment_anything" / "build_sam.py").is_file():
            raise FileNotFoundError(f"SAM-Med2D source is unavailable: {root}")
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"SAM-Med2D checkpoint is unavailable: {checkpoint}")
        sys.path.insert(0, str(root))
        from segment_anything import sam_model_registry

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.image_size = 256
        args = SimpleNamespace(image_size=self.image_size, sam_checkpoint=checkpoint, encoder_adapter=True)
        self.model = sam_model_registry["vit_b"](args).to(self.device).eval()

    @torch.inference_mode()
    def set_image(self, image: np.ndarray, path: str) -> None:
        self.height, self.width = image.shape[:2]
        # Official TestingDataset uses cv2.imread (BGR) before fixed normalisation.
        bgr = image[..., ::-1].astype(np.float32)
        normalized = (bgr - np.array([123.675, 116.28, 103.53], dtype=np.float32)) / np.array(
            [58.395, 57.12, 57.375], dtype=np.float32
        )
        if self.height < self.image_size and self.width < self.image_size:
            top = (self.image_size - self.height) // 2
            left = (self.image_size - self.width) // 2
            prepared = np.zeros((self.image_size, self.image_size, 3), dtype=np.float32)
            prepared[top : top + self.height, left : left + self.width] = normalized
            self.box_scale, self.pad = None, (top, left)
        else:
            prepared = F.interpolate(
                torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0),
                size=(self.image_size, self.image_size), mode="nearest"
            ).squeeze(0).permute(1, 2, 0).numpy()
            self.box_scale = np.array(
                [self.image_size / self.width, self.image_size / self.height,
                 self.image_size / self.width, self.image_size / self.height], dtype=np.float32
            )
            self.pad = None
        tensor = torch.from_numpy(prepared).permute(2, 0, 1).unsqueeze(0).to(self.device)
        self.embedding = self.model.image_encoder(tensor)

    @torch.inference_mode()
    def predict(self, prompt: dict) -> Prediction:
        if prompt["kind"] != "box":
            raise ValueError("SAM-Med2D supports native box prompts only")
        box = np.asarray(prompt["box"], dtype=np.float32)
        if self.box_scale is not None:
            box *= self.box_scale
        else:
            top, left = self.pad
            box += np.array([left, top, left, top], dtype=np.float32)
        sparse, dense = self.model.prompt_encoder(
            points=None, boxes=torch.from_numpy(box[None]).to(self.device), masks=None
        )
        masks, scores = self.model.mask_decoder(
            image_embeddings=self.embedding, image_pe=self.model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=True,
        )
        best = scores.argmax(dim=1)
        logits = masks[torch.arange(masks.shape[0], device=self.device), best][:, None]
        if self.pad is not None:
            top, left = self.pad
            logits = logits[..., top : top + self.height, left : left + self.width]
        else:
            logits = F.interpolate(logits, size=(self.height, self.width), mode="bilinear", align_corners=False)
        mask = logits.squeeze().detach().cpu().numpy() > 0.0
        confidence = torch.sigmoid(scores[0, best[0]]).item()
        return Prediction(mask=mask if mask.any() else None, score=float(confidence))
