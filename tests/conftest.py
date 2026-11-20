"""A toy backend and objective so the full pipeline can be tested on CPU in seconds."""

from typing import Dict, List

import numpy as np
import pytest
import torch

from eigo.backends.base import DiffusionBackend, PromptEncoding
from eigo.objectives.base import Objective
from eigo.registry import BACKENDS, OBJECTIVES


if "toy" not in BACKENDS:

    @BACKENDS.register("toy")
    class ToyBackend(DiffusionBackend):
        """'Renders' an 8x8 image whose pixels are a fixed linear map of the embeddings + seeded noise."""

        name = "toy"
        default_dtype = "float32"

        def load(self):
            g = torch.Generator().manual_seed(123)
            self.W = torch.randn(4 * 6 + 3, 3 * 8 * 8, generator=g) * 0.2

        @property
        def latent_shape(self):
            return (3, 8, 8)

        def encode_prompt(self, prompt):
            g = torch.Generator().manual_seed(abs(hash(prompt)) % 2 ** 31)
            pe = torch.randn(1, 4, 6, generator=g)
            pooled = torch.randn(1, 3, generator=g)
            mask = torch.tensor([True, True, True, False])
            return PromptEncoding(prompt, {"prompt_embeds": pe, "pooled": pooled},
                                  {"prompt_embeds": mask, "pooled": None}, {})

        def _generate_batch(self, components, enc, seeds, grad):
            flat = torch.cat([components["prompt_embeds"].flatten(1), components["pooled"].flatten(1)], 1)
            img = torch.sigmoid(flat @ self.W).view(-1, 3, 8, 8)
            return (img + 0.01 * self.initial_noise(seeds)).clamp(0, 1)

if "toy_target" not in OBJECTIVES:

    @OBJECTIVES.register("toy_target")
    class ToyTarget(Objective):
        """Higher when the image is close to a fixed target colour pattern."""

        type = "toy_target"
        default_range = (-1.0, 0.0)

        def _score(self, images, prompt):
            target = torch.linspace(0.2, 0.8, images[0].numel()).view_as(images[0]).to(images.device)
            return -((images - target) ** 2).mean(dim=(1, 2, 3))

    @OBJECTIVES.register("toy_bright")
    class ToyBright(Objective):
        type = "toy_bright"
        default_range = (0.0, 1.0)

        def _score(self, images, prompt):
            return images.mean(dim=(1, 2, 3))


def toy_config_dict(tmp_path, optimizer="snes", params=None, **budget):
    return {
        "experiment": {"name": "t", "output_dir": str(tmp_path), "verbose": False},
        "backend": {"name": "toy", "device": "cpu", "batch_size": 5},
        "optimizer": {"name": optimizer, "seed": 1, "params": params or {}},
        "objectives": {"device": "cpu", "dtype": "float32",
                       "items": [{"type": "toy_target", "weight": 1.0}, {"type": "toy_bright", "weight": 0.5}]},
        "budget": {"max_evaluations": 40, **budget},
        "evaluation": {"seeds": [0, 1]},
    }


@pytest.fixture
def toy_cfg(tmp_path):
    from eigo.config import config_from_dict

    def make(**kw):
        return config_from_dict(toy_config_dict(tmp_path, **kw))

    return make


if "toy_drift" not in OBJECTIVES:
    from eigo.objectives.base import ReferenceObjective

    @OBJECTIVES.register("toy_drift")
    class ToyDrift(ReferenceObjective):
        """Similarity to the baseline image of the same seed: -mean squared pixel difference."""

        type = "toy_drift"
        default_range = (-1.0, 0.0)

        def features(self, images):
            return images.flatten(1)

        def compare(self, feats, ref):
            return -((feats - ref.to(feats.device)) ** 2).mean(1)
