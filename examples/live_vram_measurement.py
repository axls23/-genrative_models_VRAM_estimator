import torch
import pynvml
import time
import importlib.metadata
import json

def get_gpu_vram_usage():
    """Gets current GPU VRAM usage in GB."""
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    pynvml.nvmlShutdown()
    return info.used / 1024**3

def main():
    """
    Measures live VRAM usage of a Stable Diffusion model during inference
    and compares it to nvidia-smi estimations.
    """
    try:
        transformers_version = importlib.metadata.version('transformers')
        print(f"transformers version: {transformers_version}")
    except importlib.metadata.PackageNotFoundError:
        transformers_version = "Not found"
        print("transformers not found")

    # --- Hyperparameters ---
    hyperparameters = {
        "model_id": "runwayml/stable-diffusion-v1-5",
        "prompt": " can you genrate a anime style image of a cat hot chick",
        "negative_prompt": "blurry, low quality, distorted, watermark, signature, burn",
        "num_inference_steps": 60,
        "guidance_scale": 7.32,
        "height": 512,
        "width": 512,
        "seed": 3847562910,
        "precision": "fp16",
        "sampler": "DPM++",
        "vae": "default",
        "clip_skip": 5,
    }

    from diffusers import StableDiffusionPipeline

    print("=" * 50)
    print("Live VRAM Measurement")
    print("=" * 50)
    print(f"Model: {hyperparameters['model_id']}")
    print(f"Prompt: '{hyperparameters['prompt']}'")
    print("-" * 50)

    # 1. VRAM before loading the model
    vram_before_load = get_gpu_vram_usage()
    print(f"VRAM before loading model: {vram_before_load:.2f} GB")

    # 2. Load the model
    start_time = time.time()
    pipe = StableDiffusionPipeline.from_pretrained(
        hyperparameters["model_id"],
        torch_dtype=torch.float16 if hyperparameters["precision"] == "fp4" else torch.float32
    )
    pipe = pipe.to("cuda")
    load_time = time.time() - start_time
    print(f"Model loaded in {load_time:.2f} seconds.")

    # 3. VRAM after loading the model
    vram_after_load = get_gpu_vram_usage()
    print(f"VRAM after loading model: {vram_after_load:.2f} GB")
    vram_used_by_model = vram_after_load - vram_before_load
    print(f"VRAM used by model: {vram_used_by_model:.2f} GB")
    print("-" * 50)

    # 4. Run inference
    print("Running inference...")
    start_time = time.time()
    generator = torch.Generator("cuda").manual_seed(hyperparameters["seed"])
    with torch.no_grad():
        image = pipe(
            prompt=hyperparameters["prompt"],
            negative_prompt=hyperparameters["negative_prompt"],
            num_inference_steps=hyperparameters["num_inference_steps"],
            guidance_scale=hyperparameters["guidance_scale"],
            height=hyperparameters["height"],
            width=hyperparameters["width"],
            generator=generator
        ).images[0]
    inference_time = time.time() - start_time
    print(f"Inference completed in {inference_time:.2f} seconds.")

    # 5. VRAM during inference
    vram_during_inference = get_gpu_vram_usage()
    print(f"VRAM during inference: {vram_during_inference:.2f} GB")
    vram_used_for_inference = vram_during_inference - vram_after_load
    print(f"VRAM used for inference: {vram_used_for_inference:.2f} GB")
    print("-" * 50)

    # 6. Save the image
    image_path = "astronaut_horse.png"
    image.save(image_path)
    print(f"Image saved to '{image_path}'")

    # 7. Generate JSON report
    report = {
        "hyperparameters": hyperparameters,
        "vram_metrics": {
            "vram_before_load_gb": round(vram_before_load, 2),
            "vram_after_load_gb": round(vram_after_load, 2),
            "vram_used_by_model_gb": round(vram_used_by_model, 2),
            "vram_during_inference_gb": round(vram_during_inference, 2),
            "vram_used_for_inference_gb": round(vram_used_for_inference, 2),
        },
        "performance_metrics": {
            "model_load_time_seconds": round(load_time, 2),
            "inference_time_seconds": round(inference_time, 2),
        },
        "image_saved_path": image_path,
        "transformers_version": transformers_version
    }

    report_path = "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)
    print(f"Statistics report saved to '{report_path}'")


if __name__ == "__main__":
    main()
