"""Nuark seamless: make SDXL paint pictures that tile, by wrap-around (circular) padding.

Our own code (Nuark Studios, 2026-12-04), no third-party parts. Source of truth:
Q:/claude/imagegen/comfy_nodes/nuark_seamless/; groundgen.py copies it into ComfyUI's custom_nodes.

Every Conv2d pads its input with zeros at the picture's edges, so the edges know nothing of each
other. Switched to "circular", the left edge's padding is taken from the right edge, and so on:
the model then paints a picture whose opposite edges continue each other.

The switch is made only while one of these nodes is running and is undone straight after, so
other workflows on the same loaded model (icons) are untouched:
  - Seamless Model (Nuark): a clone of the model whose UNet runs with circular padding;
  - VAE Decode Seamless (Nuark) and VAE Encode Seamless (Nuark): the same for the VAE.
"""
import contextlib

import torch


@contextlib.contextmanager
def circular(module):
    """Every Conv2d inside `module` pads circularly until the block ends, then goes back."""
    convs = [m for m in module.modules() if isinstance(m, torch.nn.Conv2d)]
    saved = [m.padding_mode for m in convs]
    try:
        for m in convs:
            m.padding_mode = "circular"
        yield
    finally:
        for m, mode in zip(convs, saved):
            m.padding_mode = mode


class SeamlessModel:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "nuark"

    def patch(self, model):
        m = model.clone()
        before = m.model_options.get("model_function_wrapper")

        def wrapper(apply_model, args):
            with circular(m.model.diffusion_model):
                if before is not None:
                    return before(apply_model, args)
                return apply_model(args["input"], args["timestep"], **args["c"])

        m.set_model_unet_function_wrapper(wrapper)
        return (m,)


class SeamlessVAEDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "nuark"

    def decode(self, samples, vae):
        with circular(vae.first_stage_model):
            images = vae.decode(samples["samples"])
        if images.ndim == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return (images,)


class SeamlessVAEEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"pixels": ("IMAGE",), "vae": ("VAE",)}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "encode"
    CATEGORY = "nuark"

    def encode(self, pixels, vae):
        with circular(vae.first_stage_model):
            latent = vae.encode(pixels[:, :, :, :3])
        return ({"samples": latent},)


NODE_CLASS_MAPPINGS = {
    "NuarkSeamlessModel": SeamlessModel,
    "NuarkSeamlessVAEDecode": SeamlessVAEDecode,
    "NuarkSeamlessVAEEncode": SeamlessVAEEncode,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "NuarkSeamlessModel": "Seamless Model (Nuark)",
    "NuarkSeamlessVAEDecode": "VAE Decode Seamless (Nuark)",
    "NuarkSeamlessVAEEncode": "VAE Encode Seamless (Nuark)",
}
