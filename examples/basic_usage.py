"""
Basic usage examples for SD vRAM Estimator
"""
from sd_vram_estimator import VRAMEstimator

# Initialize estimator
estimator = VRAMEstimator()

# Example 1: Basic estimation
print("Example 1: Basic Estimation")
print("-" * 50)
result = estimator.estimate("sd15", 768, 768, batch_size=2, attention="flash")
print(f"Model: SD 1.5")
print(f"Resolution: 768x768")
print(f"Batch Size: 2")
print(f"Total vRAM: {result.total:.2f} GB")
print(f"  - Weights: {result.model_weights:.2f} GB")
print(f"  - Activations: {result.activations:.2f} GB")
print(f"  - Attention: {result.attention:.2f} GB")
print(f"  - Overhead: {result.framework_overhead:.2f} GB")
print()

# Example 2: Find optimal batch size
print("Example 2: Batch Size Optimization")
print("-" * 50)
optimal = estimator.find_optimal_batch(
    model="sdxl",
    height=1024,
    width=1024,
    gpu_memory_gb=24  # RTX 4090
)
print(f"GPU: 24GB (RTX 4090)")
print(f"Model: SDXL")
print(f"Resolution: 1024x1024")
print(f"Recommended batch size: {optimal['recommended_batch']}")
print(f"Maximum batch size: {optimal['max_batch']}")
print(f"GPU utilization: {optimal['utilization_percent']}%")
print()

# Example 3: Compare attention types
print("Example 3: Attention Type Comparison")
print("-" * 50)
for attention_type in ["standard", "flash", "xformers"]:
    result = estimator.estimate("sd15", 768, 768, batch_size=1, attention=attention_type)
    print(f"{attention_type:10s}: {result.total:.2f} GB (attention: {result.attention:.2f} GB)")
print()

# Example 4: Compare precisions
print("Example 4: Precision Comparison")
print("-" * 50)
for precision in ["fp32", "fp16", "int8"]:
    result = estimator.estimate("sd15", 512, 512, precision=precision)
    print(f"{precision:5s}: {result.total:.2f} GB (weights: {result.model_weights:.2f} GB)")
