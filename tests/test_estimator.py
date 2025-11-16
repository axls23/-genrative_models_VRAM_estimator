import pytest
from sd_vram_estimator import VRAMEstimator, ModelRegistry, ModelLoader


def test_basic_estimation():
    """Test basic memory estimation"""
    estimator = VRAMEstimator()
    result = estimator.estimate("sd15", 512, 512, batch_size=1)
    
    assert result.total > 0
    assert result.model_weights > 0
    assert result.activations > 0
    assert result.attention >= 0
    assert result.framework_overhead > 0


def test_batch_size_scaling():
    """Test that memory scales with batch size"""
    estimator = VRAMEstimator()
    
    result1 = estimator.estimate("sd15", 512, 512, batch_size=1)
    result2 = estimator.estimate("sd15", 512, 512, batch_size=2)
    
    # Batch size 2 should use more memory (activations and attention scale)
    assert result2.total > result1.total
    assert result2.activations > result1.activations


def test_flash_attention_reduction():
    """Test that flash attention reduces memory usage"""
    estimator = VRAMEstimator()
    
    standard = estimator.estimate("sd15", 768, 768, attention="standard")
    flash = estimator.estimate("sd15", 768, 768, attention="flash")
    
    # Flash attention should use significantly less memory
    assert flash.attention < standard.attention
    assert flash.total < standard.total


def test_batch_optimization():
    """Test batch size optimization"""
    estimator = VRAMEstimator()
    
    result = estimator.find_optimal_batch("sd15", 512, 512, gpu_memory_gb=24)
    
    assert result["max_batch"] >= 1
    assert result["recommended_batch"] >= 1
    assert result["safe_batch"] >= 1
    assert result["safe_batch"] <= result["recommended_batch"] <= result["max_batch"]


def test_resolution_validation():
    """Test resolution validation"""
    estimator = VRAMEstimator()
    
    # Should work (multiple of 8)
    result = estimator.estimate("sd15", 512, 512)
    assert result.total > 0
    
    # Should fail (not multiple of 8)
    with pytest.raises(ValueError):
        estimator.estimate("sd15", 513, 512)


def test_sdxl_model():
    """Test SDXL model estimation"""
    estimator = VRAMEstimator()
    result = estimator.estimate("sdxl", 1024, 1024, batch_size=1)
    
    assert result.total > 0
    # SDXL should use more memory than SD1.5
    sd15_result = estimator.estimate("sd15", 512, 512, batch_size=1)
    assert result.model_weights > sd15_result.model_weights


def test_precision_scaling():
    """Test that FP32 uses more memory than FP16"""
    estimator = VRAMEstimator()
    
    fp16 = estimator.estimate("sd15", 512, 512, precision="fp16")
    fp32 = estimator.estimate("sd15", 512, 512, precision="fp32")
    
    # FP32 should use exactly 2x memory for weights
    assert fp32.model_weights == fp16.model_weights * 2


def test_model_loader_from_parameters():
    """Test creating custom model from parameters"""
    model = ModelLoader.from_parameters(
        name="custom_model",
        unet_params=900000000,
        attention_layers=20,
        attention_heads=10
    )
    
    ModelRegistry.register(model)
    assert "custom_model" in ModelRegistry.list_models()
    
    # Test estimation with custom model
    estimator = VRAMEstimator()
    result = estimator.estimate("custom_model", 512, 512)
    assert result.total > 0


def test_model_registry():
    """Test model registry functionality"""
    models = ModelRegistry.list_models()
    assert "sd15" in models
    assert "sdxl" in models
    
    sd15_spec = ModelRegistry.get("sd15")
    assert sd15_spec.name == "sd15"
    assert sd15_spec.total_parameters > 0


def test_attention_types():
    """Test all attention types"""
    estimator = VRAMEstimator()
    
    for attention in ["standard", "flash", "xformers", "sage"]:
        result = estimator.estimate("sd15", 512, 512, attention=attention)
        assert result.total > 0


def test_all_precisions():
    """Test all precision modes"""
    estimator = VRAMEstimator()
    
    for precision in ["fp32", "fp16", "bf16", "int8"]:
        result = estimator.estimate("sd15", 512, 512, precision=precision)
        assert result.total > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
