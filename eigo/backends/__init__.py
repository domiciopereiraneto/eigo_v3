from ..config import BackendConfig
from ..registry import BACKENDS
from .base import DiffusionBackend, PromptEncoding
from . import stable_diffusion, sana_sprint  # noqa: F401  (registration)


def build_backend(cfg: BackendConfig) -> DiffusionBackend:
    return BACKENDS.get(cfg.name)(cfg)


__all__ = ["DiffusionBackend", "PromptEncoding", "build_backend", "BACKENDS"]
