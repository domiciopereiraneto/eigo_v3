"""Sana-Sprint backend (few-step sCM / TrigFlow distilled Sana).

Re-implements the sampler of diffusers' ``SanaSprintPipeline`` so that the
intermediate re-noising noise is seeded per image (deterministic, batch-order
independent) and the whole chain is differentiable.
"""

from __future__ import annotations

import inspect
import math
from typing import Dict, List

import torch

from ..registry import BACKENDS
from .base import DiffusionBackend, PromptEncoding


@BACKENDS.register("sana_sprint", "sana")
class SanaSprintBackend(DiffusionBackend):
    name = "sana_sprint"
    default_model_id = "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers"
    default_dtype = "bfloat16"
    default_steps = 2
    default_guidance = 4.5  # embedded guidance (no CFG passes)

    def load(self) -> None:
        from diffusers import SanaSprintPipeline

        kwargs = dict(self.cfg.extra.get("from_pretrained", {}))
        pipe = SanaSprintPipeline.from_pretrained(self.model_id, torch_dtype=self.dtype, **kwargs)
        pipe.to(self.device)
        self.pipe = pipe
        self.vae_scale = 2 ** (len(pipe.vae.config.encoder_block_out_channels) - 1)
        native = pipe.transformer.config.sample_size * self.vae_scale
        self.height = self.cfg.height or native
        self.width = self.cfg.width or native
        self.sigma_data = float(pipe.scheduler.config.sigma_data)
        self.max_timestep = float(self.cfg.extra.get("max_timesteps", 1.57080))
        self.intermediate_timestep = float(self.cfg.extra.get("intermediate_timesteps", 1.3))
        self.max_sequence_length = int(self.cfg.extra.get("max_sequence_length", 300))
        self.use_chi = bool(self.cfg.extra.get("complex_human_instruction", True))

    @property
    def latent_shape(self) -> tuple:
        return (self.pipe.transformer.config.in_channels, self.height // self.vae_scale, self.width // self.vae_scale)

    def _timesteps(self) -> List[float]:
        if self.steps == 2:
            return [self.max_timestep, self.intermediate_timestep, 0.0]
        return torch.linspace(self.max_timestep, 0.0, self.steps + 1).tolist()

    def encode_prompt(self, prompt: str) -> PromptEncoding:
        # ``encode_prompt`` defaults to no instruction, while ``__call__`` prepends the
        # "complex human instruction" (CHI); use the pipeline's own default to match it.
        chi = None
        if self.use_chi:
            chi = inspect.signature(self.pipe.__call__).parameters["complex_human_instruction"].default
        with torch.no_grad():
            pe, mask = self.pipe.encode_prompt(prompt, num_images_per_prompt=1, device=self.device,
                                               max_sequence_length=self.max_sequence_length,
                                               complex_human_instruction=chi)
        return PromptEncoding(prompt=prompt, components={"prompt_embeds": pe},
                              token_masks={"prompt_embeds": mask[0].bool()},
                              fixed={"prompt_attention_mask": mask})

    def _generate_batch(self, components: Dict[str, torch.Tensor], enc: PromptEncoding,
                        seeds: List[int], grad: bool) -> torch.Tensor:
        n = len(seeds)
        tr = self.pipe.transformer
        pe = components["prompt_embeds"].to(self.dtype)
        mask = enc.fixed["prompt_attention_mask"].expand(n, -1)
        guidance = torch.full((n,), self.guidance_scale, device=self.device, dtype=torch.float32)
        guidance = (guidance * tr.config.guidance_embeds_scale).to(self.dtype)
        sd = self.sigma_data
        ts = self._timesteps()

        def tr_fn(x, scm_t):
            return tr(x, encoder_hidden_states=pe, encoder_attention_mask=mask, guidance=guidance,
                      timestep=scm_t, return_dict=False)[0]

        latents = self.initial_noise(seeds) * sd
        pred_x0 = latents
        for i in range(len(ts) - 1):
            s, t = ts[i], ts[i + 1]
            scm = math.sin(s) / (math.cos(s) + math.sin(s))
            norm = math.sqrt(scm ** 2 + (1 - scm) ** 2)
            x_in = latents / sd * norm
            scm_t = torch.full((n,), scm, device=self.device, dtype=torch.float32)
            out = self.maybe_checkpoint(tr_fn, x_in.to(self.dtype), scm_t, grad=grad)
            out = ((1 - 2 * scm) * x_in + (1 - 2 * scm + 2 * scm ** 2) * out.float()) / norm
            out = out * sd
            pred_x0 = math.cos(s) * latents - math.sin(s) * out
            if t > 0:
                noise = self.initial_noise(seeds, tag=f"step{i}") * sd
                latents = math.cos(t) * pred_x0 + math.sin(t) * noise
        z = pred_x0 / sd
        vae = self.pipe.vae

        def dec(z_):
            return vae.decode((z_ / vae.config.scaling_factor).to(vae.dtype), return_dict=False)[0]

        return self.to_unit_range(self.maybe_checkpoint(dec, z, grad=grad))
