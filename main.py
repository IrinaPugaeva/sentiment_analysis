"""
Sentiment Analysis Web & API Server
Serve index.html that perform HTTP RESTFul API request to this main.py
"""

import argparse
import html
import json
import os
import re
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def clean_text(text: str) -> str:
    """Preprocess text matching the notebook preprocessing."""
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def get_device() -> str:
    """Select best available device: mps, cuda, or cpu."""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class SentimentClassifier:
    """Manages the model lifecycle, device allocation, and inference."""

    def __init__(self, model_dir: str = "model", max_length: int = 256):
        self.model_dir = model_dir
        self.max_length = max_length
        self.device = get_device()
        self.tokenizer = None
        self.model = None
        self.is_loaded = False
        self.load_error = None
        self.try_load()

    def try_load(self) -> bool:
        """Attempt to load model and tokenizer from disk."""
        if not os.path.exists(self.model_dir):
            self.is_loaded = False
            self.load_error = (
                f"Directory '{self.model_dir}' not found. "
                "Please run sentiment_bert.ipynb to train and save the model first."
            )
            return False

        try:
            print(f"Loading model from '{self.model_dir}' onto device: {self.device}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
            self.model.to(self.device)
            self.model.eval()
            self.is_loaded = True
            self.load_error = None
            print("Model and tokenizer successfully loaded into memory!")
            return True
        except Exception as e:
            self.is_loaded = False
            self.load_error = f"Error loading model: {str(e)}"
            print(f"Failed to load model: {e}")
            return False

    def predict(self, text: str) -> dict:
        """Run sentiment classification inference."""
        if not self.is_loaded:
            return {"error": self.load_error or "Model is not loaded."}

        cleaned = clean_text(text)
        if not cleaned:
            return {"error": "Input text cannot be empty."}

        encoded = self.tokenizer(
            cleaned,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**encoded)
            probabilities = torch.softmax(outputs.logits, dim=-1)[0]

        best_idx = probabilities.argmax().item()
        confidence = probabilities[best_idx].item()
        label = self.model.config.id2label.get(best_idx, f"Class {best_idx}")

        prob_breakdown = {}
        for idx in range(len(probabilities)):
            class_name = self.model.config.id2label.get(idx, f"Class {idx}")
            prob_breakdown[class_name] = round(probabilities[idx].item(), 4)

        is_positive = "pos" in label.lower()

        return {
            "label": label,
            "sentiment": "positive" if is_positive else "negative",
            "confidence": round(confidence, 4),
            "probabilities": prob_breakdown,
            "device": self.device,
            "cleaned_text": cleaned,
        }

class SentimentRESTRequestHandler(BaseHTTPRequestHandler):
    """HTTP Request Handler serving index.html and JSON API routes."""

    classifier: SentimentClassifier = None
    html_file_path: str = "index.html"

    def log_message(self, format, *args):
        """Format server request logs."""
        sys.stderr.write(f"[{time.strftime('%H:%M:%S')}] {args[0]} - {args[1]}\n")

    def send_json(self, data: dict, status: int = 200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        """CORS pre-flight support."""
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        """Serve index.html and health status."""
        if self.path in ("/", "/index.html"):
            if os.path.exists(self.html_file_path):
                with open(self.html_file_path, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"index.html not found.")
        elif self.path == "/api/health":
            self.send_json({
                "status": "ok",
                "is_loaded": self.classifier.is_loaded,
                "device": self.classifier.device,
                "error": self.classifier.load_error,
                "model_dir": self.classifier.model_dir,
            })
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        """Handle prediction and model reload endpoints."""
        if self.path == "/api/predict":
            content_length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(content_length).decode("utf-8")
            try:
                payload = json.loads(raw_body)
                text = payload.get("text", "")
                result = self.classifier.predict(text)
                self.send_json(result)
            except Exception as e:
                self.send_json({"error": f"Invalid request body: {str(e)}"}, status=400)

        elif self.path == "/api/reload":
            success = self.classifier.try_load()
            self.send_json({
                "is_loaded": success,
                "device": self.classifier.device,
                "error": self.classifier.load_error,
            })
        else:
            self.send_response(404)
            self.end_headers()


def start_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    model_dir: str = "model",
    open_browser: bool = True,
):
    # Locate index.html next to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    html_path = os.path.join(script_dir, "index.html")

    classifier = SentimentClassifier(model_dir=model_dir)
    SentimentRESTRequestHandler.classifier = classifier
    SentimentRESTRequestHandler.html_file_path = html_path

    server_address = (host, port)
    httpd = ThreadingHTTPServer(server_address, SentimentRESTRequestHandler)
    url = f"http://{host}:{port}"

    print("=" * 65)
    print("--> Sentiment Analysis Web UI")
    print(f"   Web Interface: {url}")
    print(f"   Hardware:      {classifier.device.upper()}")
    print(f"   HTML Template: {html_path}")
    if not classifier.is_loaded:
        print(f"    Notice: {classifier.load_error}")
    print("=" * 65)
    print("Press Ctrl+C to stop the server.\n")

    if open_browser:
        def launch_browser():
            time.sleep(0.8)
            webbrowser.open(url)
        import threading
        threading.Thread(target=launch_browser, daemon=True).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server gracefully...")
        httpd.server_close()
        print("Server stopped.")


def main():
    parser = argparse.ArgumentParser(description="Serve the Sentiment Analysis web interface.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", "-p", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument("--model-dir", "-m", default="model", help="Path to saved model directory (default: 'model')")
    parser.add_argument("--no-browser", action="store_true", help="Don't open browser automatically on launch")

    args = parser.parse_args()
    start_server(
        host=args.host,
        port=args.port,
        model_dir=args.model_dir,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
