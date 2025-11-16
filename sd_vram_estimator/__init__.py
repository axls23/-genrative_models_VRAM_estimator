"""SD vRAM Estimator - GPU memory estimation for diffusion models"""

__version__ = "1.0.0"

from .interface.api import VRAMEstimator
from .config.schemas import (
    InferenceConfig,
    MemoryBreakdown,
    Precision,
    AttentionType,
    ModelSpec
)
from .core.model_spec import ModelRegistry
from .core.model_loader import ModelLoader
from .config.presets import register_builtin_models

# Register built-in models on import
register_builtin_models()

__all__ = [
    "VRAMEstimator",
    "InferenceConfig",
    "MemoryBreakdown",
    "Precision",
    "AttentionType",
    "ModelSpec",
    "ModelRegistry",
    "ModelLoader"
]
