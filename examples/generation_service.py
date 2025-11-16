import torch
import pynvml
import time
import importlib.metadata
import json
from datetime import datetime

# ======================================================================================
# VRAM Measurement Logic (from live_vram_measurement.py)
# ======================================================================================
def get_gpu_vram_usage():
    """Gets current GPU VRAM usage in GB."""
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    pynvml.nvmlShutdown()
    return info.used / 1024**3

# ======================================================================================
# HTML Report Generation Logic (from generate_report.py)
# ======================================================================================
def generate_html_report(data):
    """Generates an HTML report from a dictionary of statistics."""
    html_template = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>VRAM Statistics Report</title>
        <style>
            body {{
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
                line-height: 1.6;
                color: #333;
                max-width: 800px;
                margin: 20px auto;
                padding: 0 20px;
                background-color: #fdfdfd;
            }}
            h1, h2 {{
                color: #2c3e50;
                border-bottom: 2px solid #3498db;
                padding-bottom: 10px;
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
                margin-top: 20px;
                margin-bottom: 30px;
                box-shadow: 0 2px 3px rgba(0,0,0,0.1);
            }}
            th, td {{
                padding: 12px 15px;
                text-align: left;
                border-bottom: 1px solid #ddd;
            }}
            th {{
                background-color: #3498db;
                color: white;
            }}
            tr:nth-child(even) {{
                background-color: #f2f2f2;
            }}
            tr:hover {{
                background-color: #e8f4f8;
            }}
            .footer {{
                text-align: center;
                margin-top: 30px;
                font-size: 0.9em;
                color: #777;
            }}
            .generated-image {{
                max-width: 100%;
                border-radius: 8px;
                margin-top: 10px;
                box-shadow: 0 4px 8px rgba(0,0,0,0.1);
            }}
        </style>
    </head>
    <body>
        <h1>VRAM Generation Report</h1>

        <h2>Hyperparameters</h2>
        <table>
            <tr><th>Parameter</th><th>Value</th></tr>
            {hyperparameters_rows}
        </table>

        <h2>VRAM Metrics</h2>
        <table>
            <tr><th>Metric</th><th>Value (GB)</th></tr>
            {vram_metrics_rows}
        </table>

        <h2>Performance Metrics</h2>
        <table>
            <tr><th>Metric</th><th>Value (Seconds)</th></tr>
            {performance_metrics_rows}
        </table>
        
        <div class="footer">
            <h2>Generated Image</h2>
            <img src="{image_saved_path}" alt="Generated Image" class="generated-image">
            <p>Report generated on {generation_date}</p>
        </div>

    </body>
    </html>
    """

    hp_rows = ""
    for key, value in data['hyperparameters'].items():
        hp_rows += f"<tr><td>{key.replace('_', ' ').title()}</td><td>{value}</td></tr>"

    vram_rows = ""
    for key, value in data['vram_metrics'].items():
        vram_rows += f"<tr><td>{key.replace('_', ' ').replace(' Gb', '').title()}</td><td>{value:.2f}</td></tr>"

    perf_rows = ""
    for key, value in data['performance_metrics'].items():
        perf_rows += f"<tr><td>{key.replace('_', ' ').replace(' Seconds', '').title()}</td><td>{value:.2f}</td></tr>"

    formatted_html = html_template.format(
        hyperparameters_rows=hp_rows,
        vram_metrics_rows=vram_rows,
        performance_metrics_rows=perf_rows,
        image_saved_path=data['image_saved_path'],
        generation_date=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )
    return formatted_html

# ======================================================================================
# Main Service Function
# ======================================================================================
def run_generation_and_reporting(prompt_text):
    """
    Runs the full VRAM measurement and report generation process.
    """
    from diffusers import StableDiffusionPipeline

    print("--- Starting VRAM Measurement and Report Generation ---")

    try:
        transformers_version = importlib.metadata.version('transformers')
    except importlib.metadata.PackageNotFoundError:
        transformers_version = "Not found"

    # --- Hyperparameters ---
    # In a real app, these could be arguments to the function
    hyperparameters = {
        "model_id": "runwayml/stable-diffusion-v1-5",
        "prompt": prompt_text,
        "negative_prompt": "blurry, low quality, distorted, watermark, signature",
        "num_inference_steps": 50,
        "guidance_scale": 7.5,
        "height": 512,
        "width": 512,
        "seed": 3847562910,
        "precision": "fp16",
        "sampler": "DPM++ 2M Karras (default)",
        "vae": "default",
        "clip_skip": "1 (default)",
    }

    # 1. VRAM before loading the model
    vram_before_load = get_gpu_vram_usage()
    print(f"VRAM before loading model: {vram_before_load:.2f} GB")

    # 2. Load the model
    start_time = time.time()
    pipe = StableDiffusionPipeline.from_pretrained(
        hyperparameters["model_id"],
        torch_dtype=torch.float16 if hyperparameters["precision"] == "fp16" else torch.float32
    )
    pipe = pipe.to("cuda")
    load_time = time.time() - start_time
    print(f"Model loaded in {load_time:.2f} seconds.")

    # 3. VRAM after loading the model
    vram_after_load = get_gpu_vram_usage()
    vram_used_by_model = vram_after_load - vram_before_load
    print(f"VRAM after loading model: {vram_after_load:.2f} GB")

    # 4. Run inference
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
    vram_used_for_inference = vram_during_inference - vram_after_load
    print(f"VRAM during inference: {vram_during_inference:.2f} GB")

    # 6. Save the image
    image_path = "static/astronaut_horse.png" # Save to static for the web app
    image.save(image_path)
    print(f"Image saved to '{image_path}'")

    # 7. Structure the report data
    report_data = {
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
    
    # 8. Generate HTML report file
    html_content = generate_html_report(report_data)
    with open("templates/report.html", "w") as f:
        f.write(html_content)
    print("Successfully generated report.html")

    print("--- Process Finished ---")
    return True
