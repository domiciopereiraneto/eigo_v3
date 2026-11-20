"""Text-image alignment / human-preference scorers: CLIPScore, PickScore, HPSv2, ImageReward."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..registry import OBJECTIVES
from .base import (Objective, clip_preprocess, hf_clip, hf_clip_image_features,
                   hf_clip_text_features)


@OBJECTIVES.register("clipscore", "clip")
class CLIPScoreObjective(Objective):
    """CLIPScore = w * max(cos(img, text), 0).

    Defaults follow torchmetrics (ViT-L/14, w=100). For the original Hessel et
    al. definition use ``model_id: openai/clip-vit-base-patch32`` and
    ``params: {w: 2.5}``.
    """

    type = "clipscore"
    default_range = (0.0, 50.0)

    def __init__(self, spec, device, dtype="float16"):
        super().__init__(spec, device, dtype)
        self.model_id = spec.model_id or "openai/clip-vit-large-patch14"
        self.model, self.tok = hf_clip(self.model_id, self.device, self.dtype)
        self.w = float(self.params.get("w", 100.0))

    def _score(self, images, prompt):
        text = self.cached_text(prompt, lambda p: hf_clip_text_features(self.model, self.tok, p, self.device))
        img = F.normalize(hf_clip_image_features(self.model, clip_preprocess(images), self.dtype), dim=-1)
        return self.w * (img @ text.T)[:, 0].clamp(min=0)


@OBJECTIVES.register("pickscore")
class PickScoreObjective(Objective):
    """PickScore (Kirstain et al. 2023): logit_scale * cos(img, text) of a fine-tuned CLIP-H."""

    type = "pickscore"
    default_range = (0.0, 30.0)

    def __init__(self, spec, device, dtype="float16"):
        super().__init__(spec, device, dtype)
        from transformers import AutoTokenizer, CLIPModel

        self.model_id = spec.model_id or "yuvalkirstain/PickScore_v1"
        proc_id = self.params.get("processor_id", "laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
        self.model = self.freeze(CLIPModel.from_pretrained(self.model_id, torch_dtype=self.dtype).to(self.device))
        self.tok = AutoTokenizer.from_pretrained(proc_id)

    def _score(self, images, prompt):
        text = self.cached_text(prompt, lambda p: hf_clip_text_features(self.model, self.tok, p, self.device))
        img = F.normalize(hf_clip_image_features(self.model, clip_preprocess(images), self.dtype), dim=-1)
        return self.model.logit_scale.exp().float() * (img @ text.T)[:, 0]


@OBJECTIVES.register("hpsv2", "hps")
class HPSv2Objective(Objective):
    """HPSv2 / v2.1 (Wu et al. 2023): cosine similarity of an OpenCLIP ViT-H-14
    fine-tuned on human preferences. ``variant``: v2.1 (default) or v2.0."""

    type = "hpsv2"
    default_range = (0.0, 0.5)
    _FILES = {"v2.0": "HPS_v2_compressed.pt", "v2.1": "HPS_v2.1_compressed.pt"}

    def __init__(self, spec, device, dtype="float16"):
        super().__init__(spec, device, dtype)
        import open_clip
        from huggingface_hub import hf_hub_download

        self.version = spec.variant or "v2.1"
        if self.version not in self._FILES:
            raise ValueError(f"HPSv2 variant must be one of {list(self._FILES)}")
        model = open_clip.create_model("ViT-H-14", pretrained=None)
        ckpt = spec.model_id or hf_hub_download("xswu/HPSv2", self._FILES[self.version])
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        state = state.get("state_dict", state)
        missing, unexpected = model.load_state_dict(state, strict=False)
        bad = [k for k in missing if not k.startswith("logit_bias")]
        if bad or unexpected:
            raise RuntimeError(f"HPSv2 checkpoint mismatch: missing={bad[:5]} unexpected={unexpected[:5]}")
        self.model = self.freeze(model.to(self.device, self.dtype))
        self.tokenizer = open_clip.get_tokenizer("ViT-H-14")

    def _text(self, prompt):
        tokens = self.tokenizer([prompt]).to(self.device)
        return F.normalize(self.model.encode_text(tokens).float(), dim=-1)

    def _score(self, images, prompt):
        text = self.cached_text(prompt, self._text)
        img = self.model.encode_image(clip_preprocess(images).to(self.dtype)).float()
        return (F.normalize(img, dim=-1) @ text.T)[:, 0]

    def describe(self):
        return {**super().describe(), "variant": self.version}


def _patch_transformers_for_blip():
    """ImageReward's BLIP code imports helpers that moved to transformers.pytorch_utils."""
    import transformers.modeling_utils as mu
    import transformers.pytorch_utils as pu

    for name in ("apply_chunking_to_forward", "find_pruneable_heads_and_indices", "prune_linear_layer"):
        if not hasattr(mu, name) and hasattr(pu, name):
            setattr(mu, name, getattr(pu, name))


@OBJECTIVES.register("imagereward")
class ImageRewardObjective(Objective):
    """ImageReward v1.0 (Xu et al. 2023), BLIP-based; differentiable via ``score_gard``."""

    type = "imagereward"
    default_range = (-2.5, 2.5)

    def __init__(self, spec, device, dtype="float32"):
        super().__init__(spec, device, dtype)
        _patch_transformers_for_blip()
        import ImageReward as RM

        model = RM.load(spec.model_id or "ImageReward-v1.0", device=str(self.device))
        self.model = self.freeze(model.to(self.device))
        # BLIP is numerically fragile in fp16; keep fp32 unless explicitly asked.
        if self.params.get("half", False):
            self.model.half()
        self.mdtype = next(self.model.parameters()).dtype

    def _text(self, prompt):
        t = self.model.blip.tokenizer(prompt, padding="max_length", truncation=True, max_length=35,
                                      return_tensors="pt").to(self.device)
        return t.input_ids, t.attention_mask

    def _score(self, images, prompt):
        ids, mask = self.cached_text(prompt, self._text)
        n = images.shape[0]
        pixels = clip_preprocess(images).to(self.mdtype)
        return self.model.score_gard(ids.expand(n, -1), mask.expand(n, -1), pixels)[:, 0]
