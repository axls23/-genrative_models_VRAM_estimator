from flask import Flask, render_template, request, jsonify
from examples.generation_service import run_generation_and_reporting
import os

app = Flask(__name__)

# Ensure the static directory exists
if not os.path.exists('static'):
    os.makedirs('static')

@app.route('/')
def index():
    """Renders the main page."""
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate():
    """
    Receives a prompt, runs the generation service, and returns a status.
    """
    data = request.get_json()
    prompt = data.get('prompt')

    if not prompt:
        return jsonify({'status': 'error', 'message': 'Prompt is required.'}), 400

    try:
        print(f"Received prompt: {prompt}")
        # This is a blocking call. In a real-world app, you'd use a task queue like Celery.
        run_generation_and_reporting(prompt)
        return jsonify({'status': 'success', 'report_url': '/report'})
    except Exception as e:
        print(f"An error occurred: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/report')
def report():
    """Renders the generated report."""
    return render_template('report.html')

if __name__ == '__main__':
    app.run(debug=True)
