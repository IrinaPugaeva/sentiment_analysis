"""
Sentiment Analysis Web & API Server
Serve index.html that perform HTTP RESTFul API request to this main.py
"""

import argparse
import html
import json
import mimetypes
import os
import re
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit
import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

BASE_MODEL = "google/electra-small-discriminator"
LABELS = {0: "Negative review", 1: "Positive review"}


class SentimentNetwork(nn.Module):
    """ELECTRA encoder + dropout + linear classifier (SentimentClassifier in sentiment_analysis.ipynb)."""

    def __init__(self, model_name: str = BASE_MODEL, n_classes: int = 2, dropout: float = 0.1):
        super().__init__()
        config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_config(config)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.classifier(self.dropout(hidden[:, 0]))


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

    def __init__(self, model_dir: str = "model", max_length: int = 512):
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
                "Please run sentiment_analysis.ipynb to train and save the model first."
            )
            return False

        weights_path = os.path.join(self.model_dir, "sentiment_classifier.pt")
        if not os.path.exists(weights_path):
            self.is_loaded = False
            self.load_error = (
                f"Model weights '{weights_path}' not found. "
                "Please run sentiment_analysis.ipynb to train and save the model first."
            )
            return False

        try:
            print(f"Loading model from '{self.model_dir}' onto device: {self.device}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self.model = SentimentNetwork(BASE_MODEL)
            self.model.load_state_dict(
                torch.load(weights_path, map_location="cpu", weights_only=True)
            )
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
            logits = self.model(encoded["input_ids"], encoded["attention_mask"])
            probabilities = torch.softmax(logits, dim=-1)[0]

        best_idx = probabilities.argmax().item()
        confidence = probabilities[best_idx].item()
        label = LABELS.get(best_idx, f"Class {best_idx}")

        prob_breakdown = {}
        for idx in range(len(probabilities)):
            class_name = LABELS.get(idx, f"Class {idx}")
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

    def positivity(self, texts: list) -> np.ndarray:
        """Raw score of the network for each text: above 0 is positive, below 0 is negative."""
        chunks = []
        for start in range(0, len(texts), 128):
            encoded = self.tokenizer(
                texts[start:start + 128],
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                chunks.append(
                    self.model(encoded["input_ids"], encoded["attention_mask"]).cpu()
                )
        logits = torch.cat(chunks)
        return (logits[:, 1] - logits[:, 0]).numpy()

    def explain(self, text: str, n_rounds: int = 50, max_words: int = 40) -> dict:
        """Colour each word by how much it moves the answer (section 17 of sentiment_analysis.ipynb)."""
        if not self.is_loaded:
            return {"error": self.load_error or "Model is not loaded."}

        all_words = clean_text(text).split()
        if not all_words:
            return {"error": "Input text cannot be empty."}

        total_words = len(all_words)
        truncated = total_words > max_words
        words = all_words[:max_words]

        # Every round: start from an empty text and add the words back one by one in a random order.
        rng = np.random.default_rng(42)
        orders = [rng.permutation(len(words)) for _ in range(n_rounds)]

        unique_texts = []
        text_to_idx = {}
        variant_indices = []

        def intern(variant: str) -> int:
            idx = text_to_idx.get(variant)
            if idx is None:
                idx = len(unique_texts)
                text_to_idx[variant] = idx
                unique_texts.append(variant)
            return idx

        for order in orders:
            kept = np.zeros(len(words), dtype=bool)
            variant_indices.append(intern(""))
            for i in order:
                kept[i] = True
                variant = " ".join(word for word, k in zip(words, kept) if k)
                variant_indices.append(intern(variant))

        unique_scores = self.positivity(unique_texts)
        scores = unique_scores[variant_indices].reshape(n_rounds, len(words) + 1)

        impact = np.zeros(len(words))
        for round_scores, order in zip(scores, orders):
            impact[order] += np.diff(round_scores)
        impact /= n_rounds

        strongest = max(1.0, float(np.abs(impact).max()))
        spans = []
        word_details = []
        for word, x in zip(words, impact):
            impact_val = float(x)
            strength = abs(impact_val) / strongest
            if strength < 0.25:  # too weak to mean anything
                spans.append(html.escape(word))
                word_details.append({
                    "word": word,
                    "impact": round(impact_val, 4),
                    "strength": round(strength, 4),
                    "direction": "neutral",
                })
                continue

            direction = "positive" if impact_val > 0 else "negative"
            colour = "46, 160, 67" if impact_val > 0 else "218, 54, 51"
            spans.append(
                f'<span style="background: rgba({colour}, {strength:.2f}); '
                f'padding: 2px 4px; border-radius: 4px">{html.escape(word)}</span>'
            )
            word_details.append({
                "word": word,
                "impact": round(impact_val, 4),
                "strength": round(strength, 4),
                "direction": direction,
            })

        return {
            "html": " ".join(spans),
            "words": word_details,
            "word_count": total_words,
            "explained_words": len(words),
            "max_words": max_words,
            "truncated": truncated,
        }

class SentimentRESTRequestHandler(BaseHTTPRequestHandler):
    """HTTP Request Handler serving static files from web/ and JSON API routes."""

    classifier: SentimentClassifier = None
    web_dir: str = "web"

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

    def serve_static_file(self, req_path: str):
        """Serve a file from self.web_dir safely."""
        rel_path = "index.html" if req_path in ("", "/") else unquote(req_path.lstrip("/"))
        web_root = os.path.realpath(self.web_dir)
        target_path = os.path.realpath(os.path.join(web_root, rel_path))

        # Prevent directory traversal outside web_dir
        if os.path.commonpath([web_root, target_path]) != web_root or not os.path.isfile(target_path):
            self.send_response(404)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"File not found.")
            return

        mime_type, _ = mimetypes.guess_type(target_path)
        if not mime_type:
            mime_type = "application/octet-stream"
        if mime_type.startswith("text/") or mime_type in ("application/javascript", "application/json"):
            content_type = f"{mime_type}; charset=utf-8"
        else:
            content_type = mime_type

        with open(target_path, "rb") as f:
            body = f.read()

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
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
        """Serve static frontend assets from web/ and health status."""
        req_path = urlsplit(self.path).path
        if req_path == "/api/health":
            self.send_json({
                "status": "ok",
                "is_loaded": self.classifier.is_loaded,
                "device": self.classifier.device,
                "error": self.classifier.load_error,
                "model_dir": self.classifier.model_dir,
                "model_name": BASE_MODEL,
                "max_length": self.classifier.max_length,
            })
        else:
            self.serve_static_file(req_path)

    def do_POST(self):
        """Handle prediction, explanation, and model reload endpoints."""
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

        elif self.path == "/api/explain":
            content_length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(content_length).decode("utf-8")
            try:
                payload = json.loads(raw_body)
                text = payload.get("text", "")
                result = self.classifier.explain(text)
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
    web_dir: str = "web",
    open_browser: bool = True,
):
    # Resolve web directory relative to this script if not absolute
    script_dir = os.path.dirname(os.path.abspath(__file__))
    resolved_web_dir = web_dir if os.path.isabs(web_dir) else os.path.join(script_dir, web_dir)

    classifier = SentimentClassifier(model_dir=model_dir)
    SentimentRESTRequestHandler.classifier = classifier
    SentimentRESTRequestHandler.web_dir = resolved_web_dir

    server_address = (host, port)
    httpd = ThreadingHTTPServer(server_address, SentimentRESTRequestHandler)
    url = f"http://{host}:{port}"

    print("=" * 65)
    print("--> Sentiment Analysis Web UI")
    print(f"   Web Interface: {url}")
    print(f"   Hardware:      {classifier.device.upper()}")
    print(f"   Web Directory: {resolved_web_dir}")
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
    parser.add_argument("--web-dir", "-w", default="web", help="Path to static web directory (default: 'web')")
    parser.add_argument("--no-browser", action="store_true", help="Don't open browser automatically on launch")

    args = parser.parse_args()
    start_server(
        host=args.host,
        port=args.port,
        model_dir=args.model_dir,
        web_dir=args.web_dir,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
