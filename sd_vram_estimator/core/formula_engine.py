from typing import Tuple
from ..config.schemas import ModelSpec, InferenceConfig, MemoryBreakdown, Precision
from .constants import EmpiricalConstants, PRECISION_BYTES, DEFAULT_CONSTANTS


class FormulaEngine:
    """Core mathematical formulas for memory estimation"""
    
    def __init__(self, constants: EmpiricalConstants = DEFAULT_CONSTANTS):
        self.constants = constants
    
    def estimate_weights_memory(
        self,
        model_spec: ModelSpec,
        precision: Precision
    ) -> float:
        """
        Calculate model weights memory in GB.
        Formula: M_weights = (total_parameters * bytes_per_param) / 1e9
        """
        bytes_per_param = PRECISION_BYTES[precision.value]
        memory_gb = (model_spec.total_parameters * bytes_per_param) / 1e9
        return round(memory_gb, 2)
    
    def estimate_activations_memory(
        self,
        model_spec: ModelSpec,
        config: InferenceConfig
    ) -> Tuple[float, str]:
        """
        Calculate activation memory in GB.
        Formula: M_act = (alpha * B * N_latent * C_avg * bytes_per_elem) / 1e9
        
        Returns: (memory_gb, peak_layer_name)
        """
        # Calculate latent dimensions
        h_latent = config.image_height // model_spec.vae.latent_scale
        w_latent = config.image_width // model_spec.vae.latent_scale
        n_latent_tokens = h_latent * w_latent
        
        # Get bytes per element
        bytes_per_elem = PRECISION_BYTES[config.precision.value]
        
        # Apply formula
        memory_gb = (
            self.constants.alpha * 
            config.batch_size * 
            n_latent_tokens * 
            self.constants.c_avg * 
            bytes_per_elem
        ) / 1e9
        
        peak_layer = "bottleneck_16x16"  # Typical for SD models
        return round(memory_gb, 2), peak_layer
    
    def estimate_attention_memory(
        self,
        model_spec: ModelSpec,
        config: InferenceConfig
    ) -> float:
        """
        Calculate attention memory in GB.
        
        Standard: M_attn = (B * H * N^2 * bytes * L) / 1e9
        Optimized: M_attn = standard * reduction_factor
        """
        # Calculate sequence length (latent tokens)
        h_latent = config.image_height // model_spec.vae.latent_scale
        w_latent = config.image_width // model_spec.vae.latent_scale
        seq_length = h_latent * w_latent
        
        bytes_per_elem = PRECISION_BYTES[config.precision.value]
        
        # Standard attention (O(N^2))
        standard_memory = (
            config.batch_size *
            model_spec.unet.attention_heads *
            (seq_length ** 2) *
            bytes_per_elem *
            model_spec.unet.attention_layers
        ) / 1e9
        
        # Apply attention-specific factor
        attention_factors = {
            "standard": self.constants.attention_standard_factor,
            "flash": self.constants.attention_flash_factor,
            "xformers": self.constants.attention_xformers_factor,
            "sage": self.constants.attention_sage_factor
        }
        
        factor = attention_factors.get(config.attention_type.value, 1.0)
        memory_gb = standard_memory * factor
        
        return round(memory_gb, 2)
    
    def estimate_framework_overhead(
        self,
        weights_mem: float,
        activations_mem: float
    ) -> float:
        """
        Calculate PyTorch/CUDA overhead in GB.
        Formula: overhead = additive + multiplicative * (weights + activations)
        """
        overhead = (
            self.constants.overhead_additive +
            self.constants.overhead_multiplicative * (weights_mem + activations_mem)
        )
        return round(overhead, 2)
    
    def calculate_safety_margin(self, total_estimate: float) -> float:
        """Recommend 15% safety margin or minimum 1GB"""
        return round(max(total_estimate * 0.15, 1.0), 2)
