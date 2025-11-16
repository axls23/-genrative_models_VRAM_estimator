from ..config.schemas import InferenceConfig, MemoryBreakdown
from ..core.formula_engine import FormulaEngine
from ..core.model_spec import ModelRegistry
from ..core.constants import EmpiricalConstants, DEFAULT_CONSTANTS


class Estimator:
    """Main estimation orchestrator"""
    
    def __init__(self, constants: EmpiricalConstants = DEFAULT_CONSTANTS):
        self.formula_engine = FormulaEngine(constants)
    
    def estimate(self, config: InferenceConfig) -> MemoryBreakdown:
        """
        Perform complete memory estimation
        
        Args:
            config: Inference configuration
        
        Returns:
            Complete memory breakdown
        """
        # Get model spec
        model_spec = ModelRegistry.get(config.model_name)
        
        # Validate resolution
        self._validate_resolution(config, model_spec)
        
        # Calculate each component
        weights = self.formula_engine.estimate_weights_memory(
            model_spec, config.precision
        )
        
        activations, peak_layer = self.formula_engine.estimate_activations_memory(
            model_spec, config
        )
        
        attention = self.formula_engine.estimate_attention_memory(
            model_spec, config
        )
        
        overhead = self.formula_engine.estimate_framework_overhead(
            weights, activations
        )
        
        total = weights + activations + attention + overhead
        safety_margin = self.formula_engine.calculate_safety_margin(total)
        
        return MemoryBreakdown(
            model_weights=weights,
            activations=activations,
            attention=attention,
            framework_overhead=overhead,
            total=round(total, 2),
            safety_margin=safety_margin,
            notes=[f"Peak activation layer: {peak_layer}"]
        )
    
    def _validate_resolution(self, config: InferenceConfig, model_spec):
        """Validate resolution is compatible with model"""
        scale = model_spec.vae.latent_scale
        if config.image_height % scale != 0:
            raise ValueError(f"Height {config.image_height} must be multiple of {scale}")
        if config.image_width % scale != 0:
            raise ValueError(f"Width {config.image_width} must be multiple of {scale}")
