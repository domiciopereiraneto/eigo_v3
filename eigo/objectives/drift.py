"""Drift from the unmodified-prompt image: DINOv2 similarity to the baseline image.

score = cos(DINO(image), DINO(baseline image with the same initial noise)), in [-1, 1];
1 means no drift (drift = 1 - score). Typical use is as a held-out scorer::

    - {type: dino_similarity, eval_only: true}

``model_id`` selects the DINOv2 checkpoint (default facebook/dinov2-small; also
-base, -large, -giant). ``params.feature``: ``cls`` (default) or ``mean`` (mean patch token).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..registry import OBJECTIVES
from .base import ReferenceObjective, clip_preprocess

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@OBJECTIVES.register("dino_similarity", "drift")
class DinoSimilarity(ReferenceObjective):
    type = "dino_similarity"
    default_range = (0.0, 1.0)

    def __init__(self, spec, device, dtype="float16"):
        super().__init__(spec, device, dtype)
        from transformers import AutoModel

        self.model_id = spec.model_id or "facebook/dinov2-small"
        self.feature = self.params.get("feature", "cls")
        if self.feature not in ("cls", "mean"):
            raise ValueError("dino_similarity: params.feature must be cls | mean")
        self.model = self.freeze(AutoModel.from_pretrained(self.model_id, torch_dtype=self.dtype).to(self.device))

    def features(self, images):
        x = clip_preprocess(images, 224, IMAGENET_MEAN, IMAGENET_STD).to(self.dtype)
        h = self.model(pixel_values=x).last_hidden_state.float()
        f = h[:, 0] if self.feature == "cls" else h[:, 1:].mean(1)
        return F.normalize(f, dim=-1)

    def compare(self, feats, ref):
        return (feats * ref.to(feats.device)).sum(-1)

    def describe(self):
        return {**super().describe(), "model_id": self.model_id, "feature": self.feature}
