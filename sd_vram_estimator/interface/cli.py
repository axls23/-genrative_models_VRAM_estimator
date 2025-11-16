import argparse
import json
from ..interface.api import VRAMEstimator
from ..utils.formatting import format_breakdown_table, format_json
from ..core.model_spec import ModelRegistry
from ..config.schemas import InferenceConfig


def create_parser():
    parser = argparse.ArgumentParser(
        prog="sd-vram-estimator",
        description="Estimate GPU vRAM usage for diffusion models"
    )
    
    parser.add_argument("--model", "-m", help="Model name (sd15, sdxl)")
    parser.add_argument("--height", "-H", type=int, help="Image height")
    parser.add_argument("--width", "-W", type=int, help="Image width")
    parser.add_argument("--batch-size", "-b", type=int, default=1, help="Batch size")
    parser.add_argument("--precision", "-p", choices=["fp32", "fp16", "bf16", "int8"], default="fp16")
    parser.add_argument("--attention", "-a", choices=["standard", "flash", "xformers", "sage"], default="standard")
    parser.add_argument("--output", "-o", choices=["table", "json"], default="table", help="Output format")
    parser.add_argument("--optimize-batch", action="store_true", help="Find optimal batch size")
    parser.add_argument("--gpu-memory", type=float, help="GPU memory in GB (for optimization)")
    parser.add_argument("--list-models", action="store_true", help="List available models")
    
    return parser


def main():
    parser = create_parser()
    args = parser.parse_args()
    
    # Initialize estimator
    estimator = VRAMEstimator()
    
    # Handle list models
    if args.list_models:
        print("Available models:")
        for model in ModelRegistry.list_models():
            print(f"  - {model}")
        return 0
    
    # Validate required arguments for other operations
    if not args.model or not args.height or not args.width:
        parser.error("--model, --height, and --width are required for estimation")
        return 1
    
    # Handle batch optimization
    if args.optimize_batch:
        if not args.gpu_memory:
            print("Error: --gpu-memory required for batch optimization")
            return
        
        result = estimator.find_optimal_batch(
            args.model,
            args.height,
            args.width,
            args.gpu_memory,
            args.precision,
            args.attention
        )
        
        print(f"\nBatch Size Optimization for {args.gpu_memory}GB GPU:")
        print(f"  Safe batch size:        {result['safe_batch']}")
        print(f"  Recommended batch size: {result['recommended_batch']}")
        print(f"  Maximum batch size:     {result['max_batch']}")
        print(f"  GPU utilization:        {result['utilization_percent']}%")
        print(f"\nMemory at recommended batch:")
        
        config = InferenceConfig(
            model_name=args.model,
            image_height=args.height,
            image_width=args.width,
            batch_size=result['recommended_batch'],
            precision=args.precision,
            attention_type=args.attention
        )
        print(format_breakdown_table(result['memory_breakdown'], config))
        return
    
    # Standard estimation
    try:
        breakdown = estimator.estimate(
            args.model,
            args.height,
            args.width,
            args.batch_size,
            args.precision,
            args.attention
        )
        
        config = InferenceConfig(
            model_name=args.model,
            image_height=args.height,
            image_width=args.width,
            batch_size=args.batch_size,
            precision=args.precision,
            attention_type=args.attention
        )
        
        if args.output == "json":
            print(json.dumps(format_json(breakdown, config), indent=2))
        else:
            print(format_breakdown_table(breakdown, config))
    
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
