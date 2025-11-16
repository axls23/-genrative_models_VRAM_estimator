from typing import Dict, Optional
from ..config.schemas import ModelSpec
import yaml
from pathlib import Path


class ModelRegistry:
    """Central registry for model specifications"""
    _models: Dict[str, ModelSpec] = {}
    
    @classmethod
    def register(cls, model_spec: ModelSpec):
        cls._models[model_spec.name] = model_spec
    
    @classmethod
    def get(cls, name: str) -> ModelSpec:
        if name not in cls._models:
            raise ValueError(f"Model '{name}' not found. Available: {cls.list_models()}")
        return cls._models[name]
    
    @classmethod
    def list_models(cls) -> list:
        return list(cls._models.keys())
    
    @classmethod
    def load_from_yaml(cls, yaml_path: str) -> ModelSpec:
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        return ModelSpec(**data)
