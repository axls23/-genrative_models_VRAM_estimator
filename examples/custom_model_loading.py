"""
Examples of loading custom diffusion models
"""
from sd_vram_estimator import VRAMEstimator, ModelLoader, ModelRegistry

print("=" * 60)
print("Custom Model Loading Examples")
print("=" * 60)
print()

# Example 1: Load model from parameter counts
print("Example 1: Create model from parameter counts")
print("-" * 60)
custom_model = ModelLoader.from_parameters(
    name="my_custom_sd",
    unet_params=900000000,  # 900M parameters
    vae_params=83653863,
    text_encoder_params=150000000,
    attention_layers=18,
    attention_heads=12,
    latent_scale=8
)

# Register the model
ModelRegistry.register(custom_model)
print(f"✓ Registered model: {custom_model.name}")
print(f"  Total parameters: {custom_model.total_parameters:,}")
print(f"  UNet parameters: {custom_model.unet.parameters:,}")
print()

# Use it for estimation
estimator = VRAMEstimator()
result = estimator.estimate("my_custom_sd", 512, 512, batch_size=1)
print(f"Estimated vRAM: {result.total:.2f} GB")
print()

# Example 2: Load model from dictionary
print("Example 2: Create model from configuration dict")
print("-" * 60)
config = {
    "name": "my_model_v2",
    "family": "diffusion",
    "unet": {
        "parameters": 800000000,
        "blocks": {
            "64x64": {"channels": 320, "num_blocks": 2},
            "32x32": {"channels": 640, "num_blocks": 2},
            "16x16": {"channels": 1280, "num_blocks": 2},
            "8x8": {"channels": 1280, "num_blocks": 1}
        },
        "attention_layers": 16,
        "attention_heads": 8
    },
    "vae": {
        "parameters": 83653863,
        "latent_scale": 8,
        "latent_channels": 4
    },
    "text_encoder": {
        "parameters": 123060480,
        "max_seq_length": 77
    },
    "total_parameters": 1006714343,
    "default_precision": "fp16"
}

model_v2 = ModelLoader.from_dict(config)
ModelRegistry.register(model_v2)
print(f"✓ Registered model: {model_v2.name}")
print()

# Example 3: List all available models
print("Example 3: List all registered models")
print("-" * 60)
all_models = ModelRegistry.list_models()
print("Available models:")
for model_name in all_models:
    model_spec = ModelRegistry.get(model_name)
    print(f"  - {model_name}: {model_spec.total_parameters:,} parameters")
print()

# Example 4: Load from HuggingFace (optional - requires huggingface_hub)
print("Example 4: Load from HuggingFace Hub")
print("-" * 60)
print("To load a model from HuggingFace:")
print()
print("from sd_vram_estimator import ModelLoader, ModelRegistry")
print()
print("# Load model from HuggingFace")
print("model = ModelLoader.from_huggingface(")
print("    model_id='stabilityai/stable-diffusion-2-1',")
print("    name='sd21'")
print(")")
print("ModelRegistry.register(model)")
print()
print("# Use it for estimation")
print("estimator = VRAMEstimator()")
print("result = estimator.estimate('sd21', 768, 768)")
print()
print("Note: Requires 'pip install huggingface_hub'")
print()

# Example 5: Batch optimization with custom model
print("Example 5: Batch optimization with custom model")
print("-" * 60)
optimal = estimator.find_optimal_batch(
    model="my_custom_sd",
    height=512,
    width=512,
    gpu_memory_gb=16  # RTX 3080
)
print(f"GPU: 16GB (RTX 3080)")
print(f"Model: my_custom_sd")
print(f"Recommended batch size: {optimal['recommended_batch']}")
print(f"Maximum batch size: {optimal['max_batch']}")
print(f"Safe batch size: {optimal['safe_batch']}")
