from typing import Optional, Dict, Any
from pathlib import Path
import json
import yaml
from ..config.schemas import ModelSpec, UNetSpec, VAESpec, TextEncoderSpec, Precision
from .model_spec import ModelRegistry


class ModelLoader:
    """Load diffusion models from various sources"""
    
    @staticmethod
    def from_huggingface(
        model_id: str,
        name: Optional[str] = None,
        cache_dir: Optional[str] = None
    ) -> ModelSpec:
        """
        Load model specification from HuggingFace model
        
        Args:
            model_id: HuggingFace model ID (e.g., "stabilityai/stable-diffusion-xl-base-1.0")
            name: Custom name for the model (default: model_id)
            cache_dir: Optional cache directory
        
        Returns:
            ModelSpec object
        
        Example:
            >>> loader = ModelLoader()
            >>> model = loader.from_huggingface("stabilityai/stable-diffusion-2-1")
            >>> ModelRegistry.register(model)
        """
        try:
            from huggingface_hub import hf_hub_download, model_info
        except ImportError:
            raise ImportError(
                "huggingface_hub is required to load models from HuggingFace. "
                "Install it with: pip install huggingface_hub"
            )
        
        # Get model info
        info = model_info(model_id)
        
        # Try to download config files
        config_path = hf_hub_download(
            repo_id=model_id,
            filename="model_index.json",
            cache_dir=cache_dir
        )
        
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Parse model architecture
        model_name = name or model_id.replace("/", "_")
        
        # Try to extract UNet config
        try:
            unet_config_path = hf_hub_download(
                repo_id=model_id,
                filename="unet/config.json",
                cache_dir=cache_dir
            )
            with open(unet_config_path, 'r') as f:
                unet_config = json.load(f)
            
            unet_spec = ModelLoader._parse_unet_config(unet_config)
        except:
            # Use default UNet spec
            unet_spec = UNetSpec(
                parameters=860000000,
                blocks={
                    "64x64": {"channels": 320, "num_blocks": 2},
                    "32x32": {"channels": 640, "num_blocks": 2},
                    "16x16": {"channels": 1280, "num_blocks": 2},
                    "8x8": {"channels": 1280, "num_blocks": 1}
                },
                attention_layers=16,
                attention_heads=8
            )
        
        # VAE spec (most models use same VAE)
        vae_spec = VAESpec(
            parameters=83653863,
            latent_scale=8,
            latent_channels=4
        )
        
        # Text encoder spec
        text_encoder_spec = TextEncoderSpec(
            parameters=123060480,
            max_seq_length=77
        )
        
        total_params = (
            unet_spec.parameters +
            vae_spec.parameters +
            text_encoder_spec.parameters
        )
        
        return ModelSpec(
            name=model_name,
            family="diffusion",
            unet=unet_spec,
            vae=vae_spec,
            text_encoder=text_encoder_spec,
            total_parameters=total_params,
            default_precision=Precision.FP16
        )
    
    @staticmethod
    def from_config_file(config_path: str, name: Optional[str] = None) -> ModelSpec:
        """
        Load model specification from JSON or YAML config file
        
        Args:
            config_path: Path to config file
            name: Optional model name override
        
        Returns:
            ModelSpec object
        
        Example:
            >>> model = ModelLoader.from_config_file("my_model.yaml")
            >>> ModelRegistry.register(model)
        """
        path = Path(config_path)
        
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(path, 'r') as f:
            if path.suffix in ['.yaml', '.yml']:
                data = yaml.safe_load(f)
            elif path.suffix == '.json':
                data = json.load(f)
            else:
                raise ValueError(f"Unsupported file format: {path.suffix}")
        
        if name:
            data['name'] = name
        
        return ModelSpec(**data)
    
    @staticmethod
    def from_dict(config: Dict[str, Any], name: Optional[str] = None) -> ModelSpec:
        """
        Create model specification from dictionary
        
        Args:
            config: Dictionary with model configuration
            name: Optional model name override
        
        Returns:
            ModelSpec object
        
        Example:
            >>> config = {
            ...     "name": "my_model",
            ...     "family": "diffusion",
            ...     "unet": {...},
            ...     "vae": {...},
            ...     "text_encoder": {...},
            ...     "total_parameters": 1000000000
            ... }
            >>> model = ModelLoader.from_dict(config)
        """
        if name:
            config['name'] = name
        
        return ModelSpec(**config)
    
    @staticmethod
    def from_parameters(
        name: str,
        unet_params: int,
        vae_params: int = 83653863,
        text_encoder_params: int = 123060480,
        attention_layers: int = 16,
        attention_heads: int = 8,
        latent_scale: int = 8,
        family: str = "diffusion"
    ) -> ModelSpec:
        """
        Create model specification from parameter counts
        
        Args:
            name: Model name
            unet_params: Number of UNet parameters
            vae_params: Number of VAE parameters
            text_encoder_params: Number of text encoder parameters
            attention_layers: Number of attention layers
            attention_heads: Number of attention heads
            latent_scale: VAE latent downscaling factor
            family: Model family name
        
        Returns:
            ModelSpec object
        
        Example:
            >>> model = ModelLoader.from_parameters(
            ...     name="custom_sd",
            ...     unet_params=900000000,
            ...     attention_layers=20,
            ...     attention_heads=10
            ... )
            >>> ModelRegistry.register(model)
        """
        unet_spec = UNetSpec(
            parameters=unet_params,
            blocks={
                "64x64": {"channels": 320, "num_blocks": 2},
                "32x32": {"channels": 640, "num_blocks": 2},
                "16x16": {"channels": 1280, "num_blocks": 2},
                "8x8": {"channels": 1280, "num_blocks": 1}
            },
            attention_layers=attention_layers,
            attention_heads=attention_heads
        )
        
        vae_spec = VAESpec(
            parameters=vae_params,
            latent_scale=latent_scale,
            latent_channels=4
        )
        
        text_encoder_spec = TextEncoderSpec(
            parameters=text_encoder_params,
            max_seq_length=77
        )
        
        total_params = unet_params + vae_params + text_encoder_params
        
        return ModelSpec(
            name=name,
            family=family,
            unet=unet_spec,
            vae=vae_spec,
            text_encoder=text_encoder_spec,
            total_parameters=total_params,
            default_precision=Precision.FP16
        )
    
    @staticmethod
    def _parse_unet_config(config: Dict[str, Any]) -> UNetSpec:
        """Parse UNet configuration from HuggingFace config"""
        
        # Extract parameters
        block_out_channels = config.get("block_out_channels", [320, 640, 1280, 1280])
        attention_head_dim = config.get("attention_head_dim", 8)
        layers_per_block = config.get("layers_per_block", 2)
        
        # Build blocks dict
        blocks = {}
        resolutions = [64, 32, 16, 8]
        for res, channels in zip(resolutions[:len(block_out_channels)], block_out_channels):
            blocks[f"{res}x{res}"] = {
                "channels": channels,
                "num_blocks": layers_per_block
            }
        
        # Estimate parameters (rough approximation)
        total_channels = sum(block_out_channels)
        unet_params = total_channels * 4000 * layers_per_block  # Rough estimate
        
        # Count attention layers
        down_blocks = config.get("down_block_types", [])
        attention_layers = sum(1 for block in down_blocks if "Cross" in block or "Attention" in block)
        attention_layers *= 2  # Up and down blocks
        
        # Determine attention heads
        if isinstance(attention_head_dim, int):
            attention_heads = attention_head_dim
        elif isinstance(attention_head_dim, list):
            attention_heads = max(attention_head_dim)
        else:
            attention_heads = 8
        
        return UNetSpec(
            parameters=unet_params,
            blocks=blocks,
            attention_layers=attention_layers,
            attention_heads=attention_heads
        )
