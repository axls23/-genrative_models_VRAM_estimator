import json
from datetime import datetime

def generate_html_report(data):
    """Generates an HTML report from a dictionary of statistics."""

    # Basic CSS for styling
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

    # --- Prepare data for template ---
    
    # Hyperparameters
    hp_rows = ""
    for key, value in data['hyperparameters'].items():
        hp_rows += f"<tr><td>{key.replace('_', ' ').title()}</td><td>{value}</td></tr>"

    # VRAM Metrics
    vram_rows = ""
    for key, value in data['vram_metrics'].items():
        vram_rows += f"<tr><td>{key.replace('_', ' ').replace(' Gb', '').title()}</td><td>{value:.2f}</td></tr>"

    # Performance Metrics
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

def main():
    """Reads the report data and generates an HTML report."""
    try:
        with open("report.json", "r") as f:
            report_data = json.load(f)
    except FileNotFoundError:
        print("Error: report.json not found. Please run live_vram_measurement.py first.")
        return

    html_content = generate_html_report(report_data)

    with open("report.html", "w") as f:
        f.write(html_content)

    print("Successfully generated report.html")

if __name__ == "__main__":
    main()
