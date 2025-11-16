from ..config.schemas import MemoryBreakdown, InferenceConfig
from ..gpu.database import GPUDatabase


def format_breakdown_table(breakdown: MemoryBreakdown, config: InferenceConfig) -> str:
    """Format memory breakdown as ASCII table"""
    
    total = breakdown.total
    width = 60
    
    lines = []
    lines.append("=" * width)
    lines.append(f"GPU vRAM Estimate: {config.model_name}")
    lines.append(f"Resolution: {config.image_height}x{config.image_width} | Batch: {config.batch_size}")
    lines.append(f"Precision: {config.precision.value} | Attention: {config.attention_type.value}")
    lines.append("=" * width)
    lines.append("")
    lines.append(f"{'Component':<25} {'Memory (GB)':>15} {'Percentage':>15}")
    lines.append("-" * width)
    lines.append(f"{'Model Weights':<25} {breakdown.model_weights:>15.2f} {breakdown.model_weights/total*100:>14.1f}%")
    lines.append(f"{'Activations':<25} {breakdown.activations:>15.2f} {breakdown.activations/total*100:>14.1f}%")
    lines.append(f"{'Attention':<25} {breakdown.attention:>15.2f} {breakdown.attention/total*100:>14.1f}%")
    lines.append(f"{'Framework Overhead':<25} {breakdown.framework_overhead:>15.2f} {breakdown.framework_overhead/total*100:>14.1f}%")
    lines.append("-" * width)
    lines.append(f"{'TOTAL':<25} {total:>15.2f} {100:>14.1f}%")
    lines.append(f"{'+ Safety Margin':<25} {breakdown.safety_margin:>15.2f}")
    lines.append(f"{'Recommended Minimum':<25} {total + breakdown.safety_margin:>15.2f}")
    lines.append("=" * width)
    
    # GPU recommendations
    suitable_gpus = GPUDatabase.find_suitable_gpus(total + breakdown.safety_margin)
    if suitable_gpus:
        lines.append("")
        lines.append(f"✓ Suitable GPUs: {', '.join(suitable_gpus[:5])}")
    else:
        lines.append("")
        lines.append("⚠️  Requires GPU with >24GB memory")
    
    return "\n".join(lines)


def format_json(breakdown: MemoryBreakdown, config: InferenceConfig) -> dict:
    """Format as JSON-serializable dict"""
    suitable_gpus = GPUDatabase.find_suitable_gpus(breakdown.total + breakdown.safety_margin)
    
    return {
        "config": {
            "model": config.model_name,
            "resolution": f"{config.image_height}x{config.image_width}",
            "batch_size": config.batch_size,
            "precision": config.precision.value,
            "attention": config.attention_type.value
        },
        "estimates": {
            "model_weights_gb": breakdown.model_weights,
            "activations_gb": breakdown.activations,
            "attention_gb": breakdown.attention,
            "framework_overhead_gb": breakdown.framework_overhead,
            "total_gb": breakdown.total,
            "safety_margin_gb": breakdown.safety_margin
        },
        "recommendation": {
            "minimum_gpu_memory_gb": round(breakdown.total + breakdown.safety_margin, 2),
            "suitable_gpus": suitable_gpus[:5],
            "fits_on_gpu": len(suitable_gpus) > 0
        }
    }
