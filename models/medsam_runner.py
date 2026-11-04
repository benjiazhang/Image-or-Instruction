"""MedSAM ViT-B box-prompted segmentation control.

MedSAM accepts geometric prompts only. It is therefore intentionally run on the
box_correct, box_partial, and box_decoy conditions, not text conditions. The
preprocessing and decoder call below follow the official MedSAM inference script.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from skimage import transform

from models.base import Prediction, Runner


class MedSAMRunner(Runner):
    name = "medsam"
    supports_box = True
    supports_text = False

    def __init__(self, checkpoint: str, device: str | None = None, threshold: float = 0.5, **_):
        from segment_anything import sam_model_registry

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = sam_model_registry["vit_b"](checkpoint=checkpoint).to(self.device).eval()
        self.threshold = threshold

    @torch.inference_mode()
    def set_image(self, image: np.ndarray, path: str) -> None:
        self.height, self.width = image.shape[:2]
        image_1024 = transform.resize(
            image, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True
        ).astype(np.uint8)
        image_1024 = (image_1024 - image_1024.min()) / np.clip(
            image_1024.max() - image_1024.min(), a_min=1e-8, a_max=None
        )
        tensor = torch.from_numpy(image_1024).float().permute(2, 0, 1).unsqueeze(0).to(self.device)
        self.embedding = self.model.image_encoder(tensor)

    @torch.inference_mode()
    def predict(self, prompt: dict) -> Prediction:
        if prompt["kind"] != "box":
            raise ValueError("MedSAM supports box prompts only")
        x0, y0, x1, y1 = prompt["box"]
        box = np.array([[x0, y0, x1, y1]], dtype=np.float32)
        box_1024 = box / np.array([self.width, self.height, self.width, self.height]) * 1024
        box_tensor = torch.as_tensor(box_1024, dtype=torch.float, device=self.device)[:, None, :]
        sparse, dense = self.model.prompt_encoder(points=None, boxes=box_tensor, masks=None)
        logits, _ = self.model.mask_decoder(
            image_embeddings=self.embedding,
            image_pe=self.model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        probability = torch.sigmoid(F.interpolate(
            logits, size=(self.height, self.width), mode="bilinear", align_corners=False
        )).squeeze().cpu().numpy()
        mask = probability > self.threshold
        return Prediction(mask=mask if mask.any() else None)
