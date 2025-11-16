from typing import Union, Dict, Any, List


from ..config.schemas import InferenceConfig, MemoryBreakdown, Precision, AttentionType
from ..estimation.estimator import Estimator
from ..estimation.optimizer import BatchSizeOptimizer
from ..core.constants import DEFAULT_CONSTANTS


class VRAMEstimator:
    """Main library interface"""
    
    def __init__(self):
        self.estimator = Estimator(DEFAULT_CONSTANTS)
        self.optimizer = BatchSizeOptimizer(self.estimator)
    
    def estimate(
        self,
        model: str,
        height: int,
        width: int,
        batch_size: int = 1,
        precision: str = "fp16",
        attention: str = "standard"
    ) -> MemoryBreakdown:
        """
        Simple estimation interface
        
        Args:
            model: Model name ("sd15", "sdxl")
            height: Image height in pixels
            width: Image width in pixels
            batch_size: Batch size (default: 1)
            precision: Precision ("fp32", "fp16", "bf16", "int8")
            attention: Attention type ("standard", "flash", "xformers", "sage")
        
        Returns:
            MemoryBreakdown with detailed estimates
        
        Example:
            >>> estimator = VRAMEstimator()
            >>> result = estimator.estimate("sd15", 768, 768, batch_size=2)
            >>> print(f"Total: {result.total:.2f} GB")
        """
        config = InferenceConfig(
            model_name=model,
            image_height=height,
            image_width=width,
            batch_size=batch_size,
            precision=Precision(precision),
            attention_type=AttentionType(attention)
        )
        
        return self.estimator.estimate(config)
    
    def find_optimal_batch(
        self,
        model: str,
        height: int,
        width: int,
        gpu_memory_gb: float,
        precision: str = "fp16",
        attention: str = "standard"
    ) -> Dict[str, Any]:
        """
        Find optimal batch size for given GPU memory
        
        Args:
            model: Model name
            height: Image height
            width: Image width
            gpu_memory_gb: Available GPU memory in GB
            precision: Precision mode
            attention: Attention type
        
        Returns:
            Dict with keys: max, recommended, safe (batch sizes) and memory_breakdown
        
        Example:
            >>> estimator = VRAMEstimator()
            >>> result = estimator.find_optimal_batch("sdxl", 1024, 1024, gpu_memory_gb=24)
            >>> print(f"Recommended batch size: {result['recommended']}")
        """
        config = InferenceConfig(
            model_name=model,
            image_height=height,
            image_width=width,
            batch_size=1,
            precision=Precision(precision),
            attention_type=AttentionType(attention)
        )
        
        recommendations = self.optimizer.recommend_batch_sizes(config, gpu_memory_gb)
        max_batch = recommendations["max"]
        
        # Get memory breakdown at recommended batch
        final_config = InferenceConfig(
            model_name=model,
            image_height=height,
            image_width=width,
            batch_size=recommendations["recommended"],
            precision=Precision(precision),
            attention_type=AttentionType(attention)
        )
        breakdown = self.estimator.estimate(final_config)
        
        return {
            "max_batch": max_batch,
            "recommended_batch": recommendations["recommended"],
            "safe_batch": recommendations["safe"],
            "memory_breakdown": breakdown,
            "utilization_percent": round(breakdown.total / gpu_memory_gb * 100, 1)
        }
