from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class GPUSpec:
    name: str
    memory_gb: float
    compute_capability: str
    architecture: str


class GPUDatabase:
    """Database of common GPU specifications"""
    
    GPUS: Dict[str, GPUSpec] = {
        "RTX 4090": GPUSpec("RTX 4090", 24.0, "8.9", "Ada Lovelace"),
        "RTX 4080": GPUSpec("RTX 4080", 16.0, "8.9", "Ada Lovelace"),
        "RTX 3090": GPUSpec("RTX 3090", 24.0, "8.6", "Ampere"),
        "RTX 3080": GPUSpec("RTX 3080", 10.0, "8.6", "Ampere"),
        "RTX 3060": GPUSpec("RTX 3060", 12.0, "8.6", "Ampere"),
        "A100": GPUSpec("A100", 40.0, "8.0", "Ampere"),
        "A100-80GB": GPUSpec("A100-80GB", 80.0, "8.0", "Ampere"),
        "V100": GPUSpec("V100", 16.0, "7.0", "Volta"),
    }
    
    @classmethod
    def find_suitable_gpus(cls, required_memory_gb: float) -> List[str]:
        """Find GPUs with sufficient memory"""
        suitable = []
        for name, spec in cls.GPUS.items():
            if spec.memory_gb >= required_memory_gb:
                suitable.append(name)
        suitable.sort(key=lambda x: cls.GPUS[x].memory_gb)
        return suitable
