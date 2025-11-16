from ..core.model_spec import ModelRegistry
from ..config.schemas import ModelSpec, UNetSpec, VAESpec, TextEncoderSpec, Precision


def create_sd15_spec() -> ModelSpec:
    return ModelSpec(
        name="sd15",
        family="stable-diffusion",
        unet=UNetSpec(
            parameters=859520000,
            blocks={
                "64x64": {"channels": 320, "num_blocks": 2},
                "32x32": {"channels": 640, "num_blocks": 2},
                "16x16": {"channels": 1280, "num_blocks": 2},
                "8x8": {"channels": 1280, "num_blocks": 1}
            },
            attention_layers=16,
            attention_heads=8
        ),
        vae=VAESpec(
            parameters=83653863,
            latent_scale=8,
            latent_channels=4
        ),
        text_encoder=TextEncoderSpec(
            parameters=123060480,
            max_seq_length=77
        ),
        total_parameters=1066234343,
        default_precision=Precision.FP16
    )


def create_sdxl_spec() -> ModelSpec:
    return ModelSpec(
        name="sdxl",
        family="stable-diffusion",
        unet=UNetSpec(
            parameters=2560000000,
            blocks={
                "128x128": {"channels": 320, "num_blocks": 2},
                "64x64": {"channels": 640, "num_blocks": 2},
                "32x32": {"channels": 1280, "num_blocks": 3},
                "16x16": {"channels": 1280, "num_blocks": 3}
            },
            attention_layers=24,
            attention_heads=20
        ),
        vae=VAESpec(
            parameters=83653863,
            latent_scale=8,
            latent_channels=4
        ),
        text_encoder=TextEncoderSpec(
            parameters=817000000,
            max_seq_length=77
        ),
        total_parameters=3460653863,
        default_precision=Precision.FP16
    )


def register_builtin_models():
    """Register all built-in models"""
    ModelRegistry.register(create_sd15_spec())
    ModelRegistry.register(create_sdxl_spec())
