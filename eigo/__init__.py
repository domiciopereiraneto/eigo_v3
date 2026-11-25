"""eigo: inference-time optimisation of prompt embeddings for frozen text-to-image diffusion models."""

from .config import Config, load_config

__version__ = "3.0.0"
__all__ = ["Config", "load_config", "__version__"]
