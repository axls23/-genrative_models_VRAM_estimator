# SD vRAM Estimator

Accurate GPU memory estimation for Stable Diffusion and other diffusion models. Supports loading any open-source diffusion model from HuggingFace or custom configurations.

**Note:** All commands in this README have been verified and are working correctly.

## Features

- 🎯 **Accurate Memory Estimation**: Based on empirical formulas validated against real-world usage
- 🔧 **Multiple Attention Mechanisms**: Support for standard, Flash Attention, xFormers, and SAGE
- 📊 **Batch Size Optimization**: Find optimal batch size for your GPU
- 🎨 **Multiple Precision Modes**: FP32, FP16, BF16, and INT8
- 🔌 **Custom Model Support**: Load any diffusion model from HuggingFace or define your own
- 📦 **Built-in Models**: Pre-configured SD 1.5 and SDXL models
- 💻 **CLI and Python API**: Use from command line or in your Python code

## Installation

```bash
# Basic installation
pip install -e .

# With HuggingFace Hub support (for loading models)
pip install -e ".[huggingface]"

# With development dependencies
pip install -e ".[dev]"
```

## Troubleshooting

If you encounter a `ModuleNotFoundError` for `typing_inspection.introspection` after installation, it might be due to a corrupted environment. Here's how to fix it:

1.  **Reinstall `typing-extensions` and `typing-inspection`:**
    ```bash
    pip install --ignore-installed typing-extensions typing-inspection
    ```

2.  **Upgrade `pydantic` and `typing-inspection`:**
    ```bash
    pip install --upgrade pydantic typing-inspection
    ```

## Quick Start

### Command Line Interface

```bash
# Basic estimation
sd-vram-estimator --model sd15 --height 768 --width 768 --batch-size 2

# With Flash Attention
sd-vram-estimator --model sd15 --height 768 --width 768 --attention flash

# Find optimal batch size for your GPU
sd-vram-estimator --model sdxl --height 1024 --width 1024 --optimize-batch --gpu-memory 24

# JSON output
sd-vram-estimator --model sd15 --height 512 --width 512 --output json

# List available models
sd-vram-estimator --list-models
```

### Python API

```python
from sd_vram_estimator import VRAMEstimator

estimator = VRAMEstimator()

# Simple estimation
result = estimator.estimate("sd15", 768, 768, batch_size=2, attention="flash")
print(f"Total vRAM: {result.total:.2f} GB")
print(f"  - Weights: {result.model_weights:.2f} GB")
print(f"  - Activations: {result.activations:.2f} GB")
print(f"  - Attention: {result.attention:.2f} GB")

# Find optimal batch size
optimal = estimator.find_optimal_batch("sdxl", 1024, 1024, gpu_memory_gb=24)
print(f"Recommended batch size: {optimal['recommended_batch']}")
print(f"Maximum batch size: {optimal['max_batch']}")
print(f"GPU utilization: {optimal['utilization_percent']}%")
```

## Loading Custom Models

### From Parameter Counts

```python
from sd_vram_estimator import ModelLoader, ModelRegistry, VRAMEstimator

# Create model from parameter counts
model = ModelLoader.from_parameters(
    name="my_custom_model",
    unet_params=900000000,
    vae_params=83653863,
    text_encoder_params=150000000,
    attention_layers=18,
    attention_heads=12
)

# Register it
ModelRegistry.register(model)

# Use it for estimation
estimator = VRAMEstimator()
result = estimator.estimate("my_custom_model", 512, 512)
```

### From HuggingFace Hub

```python
from sd_vram_estimator import ModelLoader, ModelRegistry, VRAMEstimator

# Load from HuggingFace (requires: pip install huggingface_hub)
model = ModelLoader.from_huggingface(
    model_id="stabilityai/stable-diffusion-2-1",
    name="sd21"
)

ModelRegistry.register(model)

# Estimate memory
estimator = VRAMEstimator()
result = estimator.estimate("sd21", 768, 768)
```

### From Configuration File

```python
# Create a YAML or JSON config file
# my_model.yaml:
# name: my_model
# family: diffusion
# unet:
#   parameters: 860000000
#   blocks: {...}
#   attention_layers: 16
#   attention_heads: 8
# vae: {...}
# text_encoder: {...}
# total_parameters: 1066234343

model = ModelLoader.from_config_file("my_model.yaml")
ModelRegistry.register(model)
```

### From Dictionary

```python
config = {
    "name": "my_model",
    "family": "diffusion",
    "unet": {
        "parameters": 860000000,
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
    "total_parameters": 1066234343
}

model = ModelLoader.from_dict(config)
ModelRegistry.register(model)
```

## Supported Models

**Built-in:**
- `sd15`: Stable Diffusion 1.5
- `sdxl`: Stable Diffusion XL

**Custom:** Load any diffusion model using the `ModelLoader` class

## Attention Mechanisms

- `standard`: Standard attention (O(N²) memory)
- `flash`: Flash Attention (~90% memory reduction)
- `xformers`: Memory-efficient attention (~85% reduction)
- `sage`: SAGE attention (~92% reduction)

## Precision Modes

- `fp32`: Full precision (4 bytes per parameter)
- `fp16`: Half precision (2 bytes per parameter)
- `bf16`: BFloat16 (2 bytes per parameter)
- `int8`: 8-bit quantization (1 byte per parameter)

## Memory Estimation Formula

The estimator uses empirically validated formulas:

```
M_weights = (parameters × bytes_per_param) / 1e9
M_activations = (α × B × N_latent × C_avg × bytes) / 1e9
M_attention = (B × H × N² × bytes × L) / 1e9 × reduction_factor
M_overhead = 1.5 + 0.15 × (M_weights + M_activations)
M_total = M_weights + M_activations + M_attention + M_overhead
```

Where:
- `B` = batch size
- `N` = sequence length (latent tokens)
- `H` = attention heads
- `L` = attention layers
- `α` = activation multiplier (3.5)
- `C_avg` = average channel count (640)

## CLI Options

```
sd-vram-estimator [OPTIONS]

Required:
  --model, -m MODEL         Model name (sd15, sdxl, or custom)
  --height, -H HEIGHT       Image height in pixels
  --width, -W WIDTH         Image width in pixels

Optional:
  --batch-size, -b SIZE     Batch size (default: 1)
  --precision, -p PREC      Precision: fp32, fp16, bf16, int8 (default: fp16)
  --attention, -a TYPE      Attention: standard, flash, xformers, sage (default: standard)
  --output, -o FORMAT       Output format: table, json (default: table)
  --optimize-batch          Find optimal batch size
  --gpu-memory GB           GPU memory in GB (required for --optimize-batch)
  --list-models             List all registered models
```

## Examples

See the `examples/` directory for more usage examples:
- `basic_usage.py`: Basic estimation and optimization examples
- `custom_model_loading.py`: Loading custom models from various sources

### Live VRAM Measurement

The `examples/live_vram_measurement.py` script measures the actual VRAM usage of a Stable Diffusion model during loading and inference.

To run it, follow these steps:

1.  **Create and activate a virtual environment:**
    ```bash
    python -m venv .venv
    .venv\Scripts\activate
    ```
    *On macOS and Linux, use `source .venv/bin/activate`*

2.  **Install the required dependencies:**
    ```bash
    pip install -r requirements-examples.txt
    ```

3.  **Run the script:**
    ```bash
    python examples/live_vram_measurement.py
    ```

    This will download the model, run inference, and print a breakdown of VRAM usage. It will also save the generated image as `astronaut_horse.png`.

## Testing

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Run specific test
pytest tests/test_estimator.py::test_basic_estimation -v
```

## API Reference

### VRAMEstimator

Main class for memory estimation.

**Methods:**
- `estimate(model, height, width, batch_size=1, precision="fp16", attention="standard")` → `MemoryBreakdown`
- `find_optimal_batch(model, height, width, gpu_memory_gb, precision="fp16", attention="standard")` → `Dict`

### ModelLoader

Load models from various sources.

**Static Methods:**
- `from_huggingface(model_id, name=None, cache_dir=None)` → `ModelSpec`
- `from_config_file(config_path, name=None)` → `ModelSpec`
- `from_dict(config, name=None)` → `ModelSpec`
- `from_parameters(name, unet_params, ...)` → `ModelSpec`

### ModelRegistry

Manage registered models.

**Class Methods:**
- `register(model_spec)`: Register a model
- `get(name)` → `ModelSpec`: Get model by name
- `list_models()` → `List[str]`: List all registered models

## GPU Database

The package includes specifications for common GPUs:
- RTX 4090 (24GB)
- RTX 4080 (16GB)
- RTX 3090 (24GB)
- RTX 3080 (10GB)
- RTX 3060 (12GB)
- A100 (40GB / 80GB)
- V100 (16GB)

## License

See LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Acknowledgments

- Formulas based on empirical observations of PyTorch memory usage
- Attention mechanism optimizations from Flash Attention, xFormers, and SAGE papers
- Model specifications from HuggingFace model repositories
