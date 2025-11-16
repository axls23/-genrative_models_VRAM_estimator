from pydantic import BaseModel


class EmpiricalConstants(BaseModel):
    alpha: float = 3.5  # Activation memory multiplier
    c_avg: float = 640.0  # Average channel count
    overhead_additive: float = 1.5  # GB
    overhead_multiplicative: float = 0.15  # 15%
    attention_standard_factor: float = 1.0
    attention_flash_factor: float = 0.1
    attention_xformers_factor: float = 0.15
    attention_sage_factor: float = 0.08
    
    class Config:
        frozen = True


DEFAULT_CONSTANTS = EmpiricalConstants()

PRECISION_BYTES = {
    "fp32": 4,
    "fp16": 2,
    "bf16": 2,
    "int8": 1
}
