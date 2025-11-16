from typing import Tuple, Dict
from ..config.schemas import InferenceConfig, MemoryBreakdown
from .estimator import Estimator


class BatchSizeOptimizer:
    """Find optimal batch size for given GPU memory"""
    
    def __init__(self, estimator: Estimator):
        self.estimator = estimator
    
    def find_max_batch_size(
        self,
        config: InferenceConfig,
        gpu_memory_gb: float,
        safety_margin: float = 0.15
    ) -> Tuple[int, MemoryBreakdown]:
        """
        Binary search for maximum batch size that fits in GPU memory
        
        Args:
            config: Base configuration (batch_size will be overridden)
            gpu_memory_gb: Available GPU memory in GB
            safety_margin: Fraction to reserve (0.15 = 15%)
        
        Returns:
            (optimal_batch_size, memory_breakdown_at_optimal)
        """
        usable_memory = gpu_memory_gb * (1 - safety_margin)
        
        low, high = 1, 64
        best_batch = 1
        best_breakdown = None
        
        while low <= high:
            mid = (low + high) // 2
            
            # Test this batch size
            test_config = InferenceConfig(
                model_name=config.model_name,
                image_height=config.image_height,
                image_width=config.image_width,
                batch_size=mid,
                precision=config.precision,
                attention_type=config.attention_type
            )
            
            breakdown = self.estimator.estimate(test_config)
            
            if breakdown.total <= usable_memory:
                # Fits! Try larger
                best_batch = mid
                best_breakdown = breakdown
                low = mid + 1
            else:
                # Too large, try smaller
                high = mid - 1
        
        return best_batch, best_breakdown
    
    def recommend_batch_sizes(
        self,
        config: InferenceConfig,
        gpu_memory_gb: float
    ) -> Dict[str, int]:
        """Get conservative, recommended, and maximum batch sizes"""
        max_batch, _ = self.find_max_batch_size(config, gpu_memory_gb, safety_margin=0.10)
        recommended, _ = self.find_max_batch_size(config, gpu_memory_gb, safety_margin=0.20)
        safe, _ = self.find_max_batch_size(config, gpu_memory_gb, safety_margin=0.30)
        
        return {
            "max": max_batch,
            "recommended": recommended,
            "safe": safe
        }
