"""Objective (reward model) interface.

Every scorer takes float images in [0, 1] of shape (B, 3, H, W) and the prompt
string, and returns a float32 tensor of shape (B,). Preprocessing is done in
torch (bicubic antialiased resize of the short side, centre crop, normalise),
so scores are differentiable w.r.t. the pixels. Note: PIL and torch bicubic
resizing differ slightly, so absolute values can deviate from the reference
implementations by a small amount (~1e-2 for aesthetic scores).
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from ..backends.base import DTYPES
from ..config import ObjectiveSpec

OPENAI_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_STD = (0.26862954, 0.26130258, 0.27577711)


def cache_dir() -> Path:
    d = Path(os.environ.get("EIGO_CACHE", Path.home() / ".cache" / "eigo"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def download(url: str, subdir: str) -> Path:
    target = cache_dir() / subdir / Path(url).name.replace("%2B", "+")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(target), progress=False)
    return target


def clip_preprocess(images: torch.Tensor, size: int = 224, mean=OPENAI_MEAN, std=OPENAI_STD) -> torch.Tensor:
    """Resize short side to ``size`` (bicubic, antialias), centre crop, normalise."""
    h, w = images.shape[-2:]
    scale = size / min(h, w)
    nh, nw = max(size, round(h * scale)), max(size, round(w * scale))
    x = F.interpolate(images.float(), size=(nh, nw), mode="bicubic", align_corners=False, antialias=True)
    top, left = (nh - size) // 2, (nw - size) // 2
    x = x[..., top:top + size, left:left + size].clamp(0, 1)
    m = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


class Objective(ABC):
    """Base class. Subclasses set ``default_range`` used for range normalisation."""

    type: str = "base"
    default_range: Tuple[float, float] = (0.0, 1.0)
    differentiable: bool = True
    #: True for scorers that compare each image with the unmodified-prompt image of the
    #: same seed (see ``ReferenceObjective``).
    uses_reference: bool = False

    def __init__(self, spec: ObjectiveSpec, device: str, dtype: str = "float16"):
        self.spec = spec
        self.device = torch.device(device)
        self.dtype = DTYPES[dtype]
        self.params = dict(spec.params)
        self._text_cache: dict = {}

    @abstractmethod
    def _score(self, images: torch.Tensor, prompt: str) -> torch.Tensor:
        ...

    def score(self, images: torch.Tensor, prompt: str, seeds=None) -> torch.Tensor:
        """``seeds``: initial-noise seed of each image (used by reference scorers)."""
        self._seeds = None if seeds is None else [int(s) for s in seeds]
        images = images.to(self.device)
        if torch.is_grad_enabled() and images.requires_grad:
            return self._score(images, prompt).float().reshape(-1)
        with torch.no_grad():
            return self._score(images, prompt).float().reshape(-1)

    def cached_text(self, prompt: str, fn):
        if prompt not in self._text_cache:
            self._text_cache.clear()  # one prompt at a time; avoids unbounded growth
            with torch.no_grad():
                self._text_cache[prompt] = fn(prompt)
        return self._text_cache[prompt]

    @staticmethod
    def freeze(module: torch.nn.Module) -> torch.nn.Module:
        module.requires_grad_(False)
        module.eval()
        return module

    def describe(self) -> dict:
        return {"type": self.type, "variant": self.spec.variant, "model_id": self.spec.model_id}


def hf_clip(model_id: str, device, dtype):
    from transformers import CLIPModel, CLIPTokenizer

    model = CLIPModel.from_pretrained(model_id, torch_dtype=dtype).to(device)
    tok = CLIPTokenizer.from_pretrained(model_id)
    return Objective.freeze(model), tok


def hf_clip_text_features(model, tok, prompt: str, device) -> torch.Tensor:
    ids = tok([prompt], padding="max_length", truncation=True, max_length=77, return_tensors="pt").to(device)
    feats = model.get_text_features(**ids).float()
    return F.normalize(feats, dim=-1)


def hf_clip_image_features(model, pixels: torch.Tensor, dtype) -> torch.Tensor:
    return model.get_image_features(pixel_values=pixels.to(dtype)).float()


def resolve_device(spec: ObjectiveSpec, default: Optional[str]) -> str:
    return spec.device or default or ("cuda:0" if torch.cuda.is_available() else "cpu")


class ReferenceObjective(Objective):
    """Scores each image against the baseline (unmodified-prompt) image rendered from
    the same initial noise. The evaluator registers baseline images with
    ``set_reference`` (per prompt and seed) before scoring."""

    uses_reference = True

    def __init__(self, spec: ObjectiveSpec, device: str, dtype: str = "float16"):
        super().__init__(spec, device, dtype)
        self._ref_prompt: Optional[str] = None
        self._ref: dict = {}

    @abstractmethod
    def features(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) in [0, 1] -> (B, D) features."""

    @abstractmethod
    def compare(self, feats: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """(B, D), (B, D) -> (B,) score."""

    def has_reference(self, prompt: str, seeds) -> bool:
        return self._ref_prompt == prompt and all(int(s) in self._ref for s in seeds)

    def set_reference(self, prompt: str, seeds, images: torch.Tensor) -> None:
        if self._ref_prompt != prompt:
            self._ref_prompt, self._ref = prompt, {}
        with torch.no_grad():
            feats = self.features(images.to(self.device).float()).float()
        for s, f in zip(seeds, feats):
            self._ref.setdefault(int(s), f.detach())

    def _score(self, images, prompt):
        if self._seeds is None or not self.has_reference(prompt, self._seeds):
            raise RuntimeError(f"{self.type}: no baseline reference for this prompt/seed")
        ref = torch.stack([self._ref[s] for s in self._seeds])
        return self.compare(self.features(images.float()).float(), ref)
