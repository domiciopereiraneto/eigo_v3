"""Aesthetic predictors: small heads on frozen CLIP image embeddings.

variant      CLIP backbone (HF id)              head                          source
-----------  ---------------------------------  ----------------------------  -----------------------------------------
sac          openai/clip-vit-base-patch16 (*)   linear on sqrt(d)*normalised  crowsonkb/simulacra-aesthetic-models
laion_v1     openai/clip-vit-large-patch14      linear on normalised          LAION-AI/aesthetic-predictor
laion_v2     openai/clip-vit-large-patch14      5-layer MLP on normalised     christophschuhmann/improved-aesthetic-predictor

(*) ``params.clip`` selects the Simulacra backbone: vit_b_16 (default), vit_b_32 or vit_l_14.
All three output scores on the ~1-10 rating scale.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import OBJECTIVES
from .base import Objective, clip_preprocess, download, hf_clip, hf_clip_image_features

_SAC_CLIP = {"vit_b_16": "openai/clip-vit-base-patch16", "vit_b_32": "openai/clip-vit-base-patch32",
             "vit_l_14": "openai/clip-vit-large-patch14"}
_SAC_URL = ("https://github.com/crowsonkb/simulacra-aesthetic-models/raw/master/models/"
            "sac_public_2022_06_29_{}_linear.pth")
_LAION_V1_URL = "https://github.com/LAION-AI/aesthetic-predictor/raw/main/sa_0_4_vit_l_14_linear.pth"
_LAION_V2_URL = ("https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/"
                 "sac%2Blogos%2Bava1-l14-linearMSE.pth")


class _LaionV2MLP(nn.Module):
    def __init__(self, d=768):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(d, 1024), nn.Dropout(0.2), nn.Linear(1024, 128), nn.Dropout(0.2),
                                    nn.Linear(128, 64), nn.Dropout(0.1), nn.Linear(64, 16), nn.Linear(16, 1))

    def forward(self, x):
        return self.layers(x)


@OBJECTIVES.register("aesthetic")
class AestheticObjective(Objective):
    type = "aesthetic"
    default_range = (1.0, 10.0)

    def __init__(self, spec, device, dtype="float16"):
        super().__init__(spec, device, dtype)
        self.variant = (spec.variant or "laion_v2").lower()
        if self.variant == "sac":
            backbone = self.params.get("clip", "vit_b_16")
            clip_id, url = _SAC_CLIP[backbone], _SAC_URL.format(backbone)
        elif self.variant == "laion_v1":
            clip_id, url = "openai/clip-vit-large-patch14", _LAION_V1_URL
        elif self.variant == "laion_v2":
            clip_id, url = "openai/clip-vit-large-patch14", _LAION_V2_URL
        else:
            raise ValueError(f"Unknown aesthetic variant '{self.variant}' (sac | laion_v1 | laion_v2)")
        clip_id = spec.model_id or clip_id
        self.clip, _ = hf_clip(clip_id, self.device, self.dtype)
        dim = self.clip.config.projection_dim
        state = torch.load(download(url, "aesthetic"), map_location="cpu", weights_only=True)
        if self.variant == "laion_v2":
            head = _LaionV2MLP(dim)
        else:
            head = nn.Linear(dim, 1)
            state = {k.removeprefix("linear."): v for k, v in state.items()}
        head.load_state_dict(state)
        self.head = self.freeze(head.to(self.device, torch.float32))
        self.dim = dim

    def _score(self, images, prompt):
        feats = hf_clip_image_features(self.clip, clip_preprocess(images), self.dtype)
        feats = F.normalize(feats, dim=-1)
        if self.variant == "sac":
            feats = feats * self.dim ** 0.5
        return self.head(feats)[:, 0]

    def describe(self):
        return {**super().describe(), "variant": self.variant, "clip": self.clip.config._name_or_path}
