"""Backend interface: a frozen text-to-image model that renders images from
(possibly modified) prompt embeddings.

Design rules shared by every backend:

* All model weights are frozen (``requires_grad_(False)`` + ``eval()``).
* Sampling is deterministic given a seed: initial latents (and any per-step
  noise) are drawn from a CPU ``torch.Generator`` seeded per image, so the noise
  for a candidate never depends on its position in a batch. Only deterministic
  schedulers are allowed.
* ``generate`` is differentiable w.r.t. the embeddings when ``grad=True``
  (used by gradient-based optimisers); each denoiser call and the VAE decode are
  wrapped in activation checkpointing to keep memory bounded.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
from torch.utils.checkpoint import checkpoint

from ..config import BackendConfig

DTYPES = {"float16": torch.float16, "fp16": torch.float16, "bfloat16": torch.bfloat16,
          "bf16": torch.bfloat16, "float32": torch.float32, "fp32": torch.float32}


@dataclass
class PromptEncoding:
    """Output of ``encode_prompt``.

    ``components``: searchable tensors, each with a leading batch dim of 1.
    ``token_masks``: per component, a bool vector over the token axis marking
    non-padding positions (``None`` for pooled / token-less tensors).
    ``fixed``: everything the generator needs that is never searched
    (negative embeddings, attention masks, ...).
    """

    prompt: str
    components: Dict[str, torch.Tensor]
    token_masks: Dict[str, Optional[torch.Tensor]] = field(default_factory=dict)
    fixed: Dict[str, torch.Tensor] = field(default_factory=dict)


class DiffusionBackend(ABC):
    name: str = "base"
    default_model_id: str = ""
    default_dtype: str = "float16"
    default_steps: int = 25
    default_guidance: float = 7.5
    default_size: Optional[int] = None  # None = model native size

    def __init__(self, cfg: BackendConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.dtype = DTYPES[cfg.dtype or self.default_dtype]
        self.model_id = cfg.model_id or self.default_model_id
        self.steps = cfg.num_inference_steps or self.default_steps
        self.guidance_scale = cfg.guidance_scale if cfg.guidance_scale is not None else self.default_guidance
        self._noise_cache: Dict[tuple, torch.Tensor] = {}
        self.pipe = None
        self.load()
        if self.pipe is not None:
            for m in self.pipe.components.values():
                if isinstance(m, torch.nn.Module):
                    m.requires_grad_(False)
                    m.eval()
            # Progress bars inside pipelines would spam logs.
            self.pipe.set_progress_bar_config(disable=True)

    # ------------------------------------------------------------- abstract
    @abstractmethod
    def load(self) -> None:
        ...

    @abstractmethod
    def encode_prompt(self, prompt: str) -> PromptEncoding:
        ...

    @abstractmethod
    def _generate_batch(self, components: Dict[str, torch.Tensor], enc: PromptEncoding,
                        seeds: List[int], grad: bool) -> torch.Tensor:
        """Render one batch. ``components`` have batch size == len(seeds).
        Returns float images in [0, 1], shape (B, 3, H, W), on ``self.device``."""

    @property
    @abstractmethod
    def latent_shape(self) -> tuple:
        ...

    # ------------------------------------------------------------- public
    def generate(self, components: Dict[str, torch.Tensor], enc: PromptEncoding,
                 seeds: List[int], grad: bool = False) -> torch.Tensor:
        """Render ``len(seeds)`` images; ``components[k]`` has matching batch size.

        Splits into chunks of ``cfg.batch_size`` when not differentiating.
        """
        n = len(seeds)
        for k, v in components.items():
            if v.shape[0] != n:
                raise ValueError(f"component '{k}' has batch {v.shape[0]} but {n} seeds were given")
        if grad:
            return self._generate_batch(components, enc, seeds, grad=True)
        out = []
        bs = max(1, int(self.cfg.batch_size))
        with torch.no_grad():
            for i in range(0, n, bs):
                chunk = {k: v[i:i + bs] for k, v in components.items()}
                chunk_seeds = list(seeds[i:i + bs])
                m = len(chunk_seeds)
                if self.cfg.pad_batches and m < bs:
                    # GPU kernels are batch-shape dependent in fp16/bf16: always render at the
                    # same batch size so an image never depends on how many were rendered with it.
                    pad = bs - m
                    chunk = {k: torch.cat([v, v[-1:].expand(pad, *v.shape[1:])]) for k, v in chunk.items()}
                    chunk_seeds += [chunk_seeds[-1]] * pad
                out.append(self._generate_batch(chunk, enc, chunk_seeds, grad=False)[:m])
        return torch.cat(out, 0)

    # ------------------------------------------------------------- helpers
    def initial_noise(self, seeds: List[int], shape: Optional[tuple] = None, tag: str = "init") -> torch.Tensor:
        """Seeded standard normal noise, one sample per seed, cached on device."""
        shape = shape or self.latent_shape
        out = []
        for s in seeds:
            key = (tag, int(s), tuple(shape))
            if key not in self._noise_cache:
                g = torch.Generator("cpu").manual_seed(int(s))
                self._noise_cache[key] = torch.randn(shape, generator=g, dtype=torch.float32).to(self.device)
            out.append(self._noise_cache[key])
        return torch.stack(out, 0)

    def maybe_checkpoint(self, fn, *args, grad: bool):
        if grad and self.cfg.gradient_checkpointing:
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    @staticmethod
    def to_unit_range(decoded: torch.Tensor) -> torch.Tensor:
        return (decoded.float() / 2 + 0.5).clamp(0, 1)

    def describe(self) -> Dict[str, object]:
        return {"backend": self.name, "model_id": self.model_id, "steps": self.steps,
                "guidance_scale": self.guidance_scale, "dtype": str(self.dtype).replace("torch.", ""),
                "latent_shape": list(self.latent_shape)}
