"""Stable Diffusion 1.x / 2.x and SDXL / SDXL-Turbo backends.

Both use a hand-written denoising loop around the frozen UNet (instead of the
pipeline ``__call__``) so that
  * initial noise is per-seed and batch-composition independent,
  * the loop can be differentiated end-to-end with activation checkpointing.
"""

from __future__ import annotations

import warnings
from typing import Dict, List

import torch

from ..registry import BACKENDS
from .base import DiffusionBackend, PromptEncoding

# Deterministic schedulers only (ancestral / LCM samplers inject fresh noise).
SCHEDULERS = {
    "ddim": ("DDIMScheduler", {}),
    "euler": ("EulerDiscreteScheduler", {}),
    "dpmpp_2m": ("DPMSolverMultistepScheduler", {"algorithm_type": "dpmsolver++", "solver_order": 2}),
    "pndm": ("PNDMScheduler", {}),
    "heun": ("HeunDiscreteScheduler", {}),
}


def _make_scheduler(base_scheduler, name: str):
    import diffusers

    if name not in SCHEDULERS:
        raise ValueError(f"Unknown/stochastic scheduler '{name}'. Deterministic choices: {sorted(SCHEDULERS)}")
    cls_name, kwargs = SCHEDULERS[name]
    return getattr(diffusers, cls_name).from_config(base_scheduler.config, **kwargs)


class _UNetBackend(DiffusionBackend):
    default_scheduler = "dpmpp_2m"
    pipeline_cls = ""
    upcast_vae_by_default = False

    def load(self) -> None:
        import diffusers

        cls = getattr(diffusers, self.pipeline_cls)
        kwargs = dict(self.cfg.extra.get("from_pretrained", {}))
        if "variant" not in kwargs and self.dtype == torch.float16:
            kwargs["variant"] = "fp16"
        try:
            pipe = cls.from_pretrained(self.model_id, torch_dtype=self.dtype, **kwargs)
        except (OSError, ValueError):
            kwargs.pop("variant", None)  # repo has no fp16 variant files
            pipe = cls.from_pretrained(self.model_id, torch_dtype=self.dtype, **kwargs)
        if getattr(pipe, "safety_checker", None) is not None:
            pipe.safety_checker = None
        pipe.to(self.device)
        self.pipe = pipe
        self.scheduler_name = self.cfg.scheduler or self.default_scheduler
        self.scheduler_template = _make_scheduler(pipe.scheduler, self.scheduler_name)
        self.vae_scale = 2 ** (len(pipe.vae.config.block_out_channels) - 1)
        native = pipe.unet.config.sample_size * self.vae_scale
        size = self.default_size or native
        self.height = self.cfg.height or size
        self.width = self.cfg.width or size
        if self.height % 8 or self.width % 8:
            raise ValueError("height and width must be multiples of 8")
        vae_fp32 = self.cfg.vae_fp32
        if vae_fp32 is None:  # the SDXL VAE overflows in fp16 (unless it is an fp16-fix VAE)
            vae_fp32 = (self.upcast_vae_by_default and self.dtype == torch.float16
                        and bool(getattr(pipe.vae.config, "force_upcast", False)))
        if vae_fp32:
            pipe.vae.to(torch.float32)
        self.do_cfg = self.guidance_scale > 1.0

    @property
    def latent_shape(self) -> tuple:
        return (self.pipe.unet.config.in_channels, self.height // self.vae_scale, self.width // self.vae_scale)

    # ------------------------------------------------------------- shared
    def _token_mask(self, prompt: str, tokenizer) -> torch.Tensor:
        ids = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length,
                        truncation=True, return_tensors="pt")
        return ids.attention_mask[0].bool().to(self.device)

    def _new_scheduler(self):
        sched = self.scheduler_template.__class__.from_config(self.scheduler_template.config)
        sched.set_timesteps(self.steps, device=self.device)
        return sched

    def _decode(self, latents: torch.Tensor, grad: bool) -> torch.Tensor:
        vae = self.pipe.vae

        def dec(z):
            mean = getattr(vae.config, "latents_mean", None)
            std = getattr(vae.config, "latents_std", None)
            if mean is not None and std is not None:
                m = torch.tensor(mean, device=z.device, dtype=z.dtype).view(1, -1, 1, 1)
                s = torch.tensor(std, device=z.device, dtype=z.dtype).view(1, -1, 1, 1)
                z = z * s / vae.config.scaling_factor + m
            else:
                z = z / vae.config.scaling_factor
            return vae.decode(z.to(vae.dtype), return_dict=False)[0]

        return self.to_unit_range(self.maybe_checkpoint(dec, latents, grad=grad))

    def _denoise(self, latents: torch.Tensor, unet_fn, grad: bool) -> torch.Tensor:
        sched = self._new_scheduler()
        latents = latents * sched.init_noise_sigma
        for t in sched.timesteps:
            x_in = torch.cat([latents, latents]) if self.do_cfg else latents
            x_in = sched.scale_model_input(x_in, t)
            out = self.maybe_checkpoint(unet_fn, x_in.to(self.dtype), t, grad=grad).float()
            if self.do_cfg:
                uncond, cond = out.chunk(2)
                out = uncond + self.guidance_scale * (cond - uncond)
            latents = sched.step(out, t, latents, return_dict=False)[0]
        return latents


@BACKENDS.register("sd", "sd1", "sd2", "stable_diffusion")
class StableDiffusionBackend(_UNetBackend):
    """SD 1.x / 2.x (epsilon- or v-prediction; taken from the scheduler config)."""

    name = "sd"
    pipeline_cls = "StableDiffusionPipeline"
    default_model_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    default_steps = 25
    default_guidance = 7.5

    def encode_prompt(self, prompt: str) -> PromptEncoding:
        with torch.no_grad():
            pe, ne = self.pipe.encode_prompt(prompt, self.device, 1, self.do_cfg,
                                             negative_prompt=self.cfg.negative_prompt or None)
        fixed = {"negative_prompt_embeds": ne} if self.do_cfg else {}
        return PromptEncoding(prompt=prompt, components={"prompt_embeds": pe},
                              token_masks={"prompt_embeds": self._token_mask(prompt, self.pipe.tokenizer)},
                              fixed=fixed)

    def _generate_batch(self, components: Dict[str, torch.Tensor], enc: PromptEncoding,
                        seeds: List[int], grad: bool) -> torch.Tensor:
        n = len(seeds)
        pe = components["prompt_embeds"].to(self.dtype)
        if self.do_cfg:
            pe = torch.cat([enc.fixed["negative_prompt_embeds"].expand(n, -1, -1).to(self.dtype), pe])
        unet = self.pipe.unet

        def unet_fn(x, t):
            return unet(x, t, encoder_hidden_states=pe, return_dict=False)[0]

        latents = self._denoise(self.initial_noise(seeds), unet_fn, grad)
        return self._decode(latents, grad)


@BACKENDS.register("sdxl", "sdxl_turbo")
class StableDiffusionXLBackend(_UNetBackend):
    """SDXL base and SDXL-Turbo. Turbo is detected from the model id ("turbo")
    and gets 1-step / no-CFG / 512px / trailing-Euler defaults."""

    name = "sdxl"
    pipeline_cls = "StableDiffusionXLPipeline"
    upcast_vae_by_default = True
    default_model_id = "stabilityai/stable-diffusion-xl-base-1.0"
    default_scheduler = "euler"

    def __init__(self, cfg):
        model_id = (cfg.model_id or self.default_model_id).lower()
        self.is_turbo = "turbo" in model_id or cfg.name.lower() == "sdxl_turbo"
        if self.is_turbo:
            if cfg.model_id is None:
                self.default_model_id = "stabilityai/sdxl-turbo"
            self.default_steps, self.default_guidance, self.default_size = 1, 0.0, 512
        else:
            self.default_steps, self.default_guidance = 30, 5.0
        super().__init__(cfg)
        if self.is_turbo and self.guidance_scale > 1.0:
            warnings.warn("SDXL-Turbo was distilled without CFG; guidance_scale > 1 is unusual.")

    def encode_prompt(self, prompt: str) -> PromptEncoding:
        with torch.no_grad():
            pe, ne, pooled, npooled = self.pipe.encode_prompt(
                prompt, device=self.device, num_images_per_prompt=1, do_classifier_free_guidance=self.do_cfg,
                negative_prompt=self.cfg.negative_prompt or None)
        proj_dim = self.pipe.text_encoder_2.config.projection_dim
        time_ids = self.pipe._get_add_time_ids((self.height, self.width), (0, 0), (self.height, self.width),
                                               dtype=self.dtype, text_encoder_projection_dim=proj_dim).to(self.device)
        fixed = {"add_time_ids": time_ids}
        if self.do_cfg:
            fixed.update(negative_prompt_embeds=ne, negative_pooled_prompt_embeds=npooled)
        mask = self._token_mask(prompt, self.pipe.tokenizer)
        return PromptEncoding(prompt=prompt,
                              components={"prompt_embeds": pe, "pooled_prompt_embeds": pooled},
                              token_masks={"prompt_embeds": mask, "pooled_prompt_embeds": None},
                              fixed=fixed)

    def _generate_batch(self, components: Dict[str, torch.Tensor], enc: PromptEncoding,
                        seeds: List[int], grad: bool) -> torch.Tensor:
        n = len(seeds)
        pe = components["prompt_embeds"].to(self.dtype)
        pooled = components["pooled_prompt_embeds"].to(self.dtype)
        time_ids = enc.fixed["add_time_ids"].expand(n, -1)
        if self.do_cfg:
            pe = torch.cat([enc.fixed["negative_prompt_embeds"].expand(n, -1, -1).to(self.dtype), pe])
            pooled = torch.cat([enc.fixed["negative_pooled_prompt_embeds"].expand(n, -1).to(self.dtype), pooled])
            time_ids = torch.cat([time_ids, time_ids])
        unet = self.pipe.unet

        def unet_fn(x, t):
            return unet(x, t, encoder_hidden_states=pe,
                        added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids}, return_dict=False)[0]

        latents = self._denoise(self.initial_noise(seeds), unet_fn, grad)
        return self._decode(latents, grad)
