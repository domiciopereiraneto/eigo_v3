"""Prompt-embedding search space.

A genotype ``x in R^d`` is decoded into modified prompt embeddings::

    E(x) = E_0 + s * scatter(B x)

* ``E_0``: the backend's encoding of the original prompt (``x = 0`` reproduces
  the unmodified generation exactly).
* selection: which components (e.g. ``prompt_embeds`` and/or
  ``pooled_prompt_embeds``) and which token positions are searched
  (``all``, ``active`` = non-padding tokens, or explicit indices).
* ``B``: identity, or a fixed random orthonormal basis (``projection_dim``)
  scaled by sqrt(D/d) so that one genotype unit keeps the same per-coordinate
  magnitude as in the direct parameterisation.
* ``s``: per-component scale; with ``scale_mode: std`` one genotype unit equals
  ``step_scale`` times the std of the selected base values, which makes optimiser
  step sizes comparable across backends and components.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

from ..backends.base import PromptEncoding
from ..config import SearchSpaceConfig


@dataclass
class _Slot:
    name: str
    shape: tuple  # shape without batch dim
    token_index: Optional[torch.Tensor]  # LongTensor of searched token positions (None = token-less)
    size: int  # number of searched scalars
    scale: float


class PromptEmbeddingSpace:
    def __init__(self, enc: PromptEncoding, cfg: SearchSpaceConfig, device=None):
        self.enc = enc
        self.cfg = cfg
        first = next(iter(enc.components.values()))
        self.device = torch.device(device) if device is not None else first.device
        names = cfg.components or list(enc.components)
        unknown = [n for n in names if n not in enc.components]
        if unknown:
            raise KeyError(f"Unknown embedding component(s) {unknown}; backend exposes {list(enc.components)}")

        self.base = {k: v.detach().float().to(self.device) for k, v in enc.components.items()}
        self.slots: List[_Slot] = []
        for name in names:
            base = self.base[name][0]
            idx = None
            if base.dim() == 2:  # (tokens, channels)
                idx = self._token_index(name, base.shape[0])
                values = base[idx]
            else:
                values = base
            size = values.numel()
            scale = cfg.step_scale * (float(values.std()) if cfg.scale_mode == "std" else 1.0)
            if cfg.scale_mode not in ("std", "absolute"):
                raise ValueError("search_space.scale_mode must be 'std' or 'absolute'")
            self.slots.append(_Slot(name, tuple(base.shape), idx, size, scale))

        self.full_dim = sum(s.size for s in self.slots)
        self.projection: Optional[torch.Tensor] = None
        if cfg.projection_dim:
            d = int(cfg.projection_dim)
            if d >= self.full_dim:
                raise ValueError(f"projection_dim={d} must be < selected dimension {self.full_dim}")
            g = torch.Generator("cpu").manual_seed(int(cfg.projection_seed))
            q, _ = torch.linalg.qr(torch.randn(self.full_dim, d, generator=g))
            self.projection = (q * math.sqrt(self.full_dim / d)).to(self.device)
        self.dim = int(cfg.projection_dim) if cfg.projection_dim else self.full_dim
        # Clip genotypes to search_space.bound when decoding. The runner turns this off
        # for optimisers that enforce the bound themselves (CMA-ES, sep-CMA-ES).
        self.clip_bound = True

    def _token_index(self, name: str, n_tokens: int) -> torch.Tensor:
        tok = self.cfg.tokens
        if tok == "all":
            idx = torch.arange(n_tokens)
        elif tok == "active":
            mask = self.enc.token_masks.get(name)
            idx = torch.arange(n_tokens) if mask is None else torch.nonzero(mask.cpu(), as_tuple=False)[:, 0]
        elif isinstance(tok, list):
            idx = torch.tensor([i if i >= 0 else n_tokens + i for i in tok])
            if (idx < 0).any() or (idx >= n_tokens).any():
                raise IndexError(f"token index out of range for '{name}' with {n_tokens} tokens")
        else:
            raise ValueError("search_space.tokens must be 'all', 'active' or a list of indices")
        return idx.to(self.device)

    # ---------------------------------------------------------------- api
    def zeros(self) -> np.ndarray:
        return np.zeros(self.dim, dtype=np.float64)

    def decode(self, x) -> Dict[str, torch.Tensor]:
        """Genotypes (n, d) [numpy or torch] -> component tensors of batch n.

        Differentiable when ``x`` is a torch tensor requiring grad.
        """
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(np.atleast_2d(x)).float()
        x = x.to(self.device, torch.float32)
        if x.dim() == 1:
            x = x[None]
        if self.cfg.bound is not None and self.clip_bound:
            x = x.clamp(-self.cfg.bound, self.cfg.bound)
        delta = x @ self.projection.T if self.projection is not None else x
        n = delta.shape[0]
        out = {k: v.expand(n, *v.shape[1:]).clone() for k, v in self.base.items()}
        offset = 0
        for s in self.slots:
            d = delta[:, offset:offset + s.size] * s.scale
            offset += s.size
            if s.token_index is not None:
                d = d.reshape(n, len(s.token_index), s.shape[1])
                out[s.name] = out[s.name].index_add(1, s.token_index, d)
            else:
                out[s.name] = out[s.name] + d.reshape(n, *s.shape)
        return out

    def describe(self) -> Dict[str, object]:
        return {
            "dim": self.dim,
            "full_dim": self.full_dim,
            "projection_dim": self.cfg.projection_dim,
            "tokens": self.cfg.tokens,
            "components": {s.name: {"shape": list(s.shape), "searched": s.size,
                                    "n_tokens": None if s.token_index is None else len(s.token_index),
                                    "scale": s.scale} for s in self.slots},
        }
