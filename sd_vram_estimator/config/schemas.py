from pydantic import BaseModel, Field, validator
from typing import Dict, Optional, List
from enum import Enum


class Precision(str, Enum):
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    INT8 = "int8"


class AttentionType(str, Enum):
    STANDARD = "standard"
    FLASH = "flash"
    XFORMERS = "xformers"
    SAGE = "sage"


class UNetSpec(BaseModel):
    parameters: int
    blocks: Dict[str, Dict[str, int]]
    attention_layers: int
    attention_heads: int


class VAESpec(BaseModel):
    parameters: int
    latent_scale: int = 8
    latent_channels: int = 4


class TextEncoderSpec(BaseModel):
    parameters: int
    max_seq_length: int = 77


class ModelSpec(BaseModel):
    name: str
    family: str
    unet: UNetSpec
    vae: VAESpec
    text_encoder: TextEncoderSpec
    total_parameters: int
    default_precision: Precision = Precision.FP16


class InferenceConfig(BaseModel):
    model_config = {"protected_namespaces": ()}
    
    model_name: str
    image_height: int = Field(gt=0)
    image_width: int = Field(gt=0)
    batch_size: int = Field(gt=0, default=1)
    precision: Precision = Precision.FP16
    attention_type: AttentionType = AttentionType.STANDARD


class MemoryBreakdown(BaseModel):
    model_config = {"protected_namespaces": ()}
    
    model_weights: float
    activations: float
    attention: float
    framework_overhead: float
    total: float
    safety_margin: float
    notes: List[str] = []
