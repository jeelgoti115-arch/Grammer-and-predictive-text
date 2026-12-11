"""Web UI & REST API server for Grammar Correction and Predictive Text."""

from __future__ import annotations

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from src.pipeline import SmartWritingAssistant

STATIC_DIR = Path(__file__).parent / "static"
REPORT_PATH = Path(__file__).parent / "outputs" / "evaluation_report.json"


class AppState:
    assistant: Optional[SmartWritingAssistant] = None


def _load_report() -> Optional[dict]:
    if REPORT_PATH.exists():
        try:
            return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


class RequestHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def log_message(self, format: str, *args) -> None:
        # Keep console output clean
        return

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            index_file = STATIC_DIR / "index.html"
            if not index_file.exists():
                self.send_error(HTTPStatus.NOT_FOUND, "index.html not found")
                return
            data = index_file.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if self.path == "/api/health":
            assert AppState.assistant is not None
            self._send_json(
                {
                    "status": "ok",
                    "grammar_model": AppState.assistant.grammar.model_source,
                    "predictive_model": AppState.assistant.predictive.model_source,
                    "device": AppState.assistant.grammar.device,
                    "evaluation_report": _load_report(),
                }
            )
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

    def do_POST(self) -> None:
        assert AppState.assistant is not None
        try:
            data = self._read_json_body()
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON payload: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        text = str(data.get("text", ""))
        top_k = int(data.get("top_k", 5))
        num_completions = int(data.get("num_completions", 3))
        max_new_tokens = int(data.get("max_new_tokens", 18))

        if self.path == "/api/grammar":
            res = AppState.assistant.grammar.correct(text)
            self._send_json(res.to_dict())
            return

        if self.path == "/api/predict":
            res = AppState.assistant.predictive.predict(
                text,
                top_k=top_k,
                num_completions=num_completions,
                max_new_tokens=max_new_tokens,
            )
            self._send_json(res.to_dict())
            return

        if self.path == "/api/assist":
            use_corr = bool(data.get("use_corrected_for_prediction", True))
            res = AppState.assistant.assist(
                text,
                top_k=top_k,
                num_completions=num_completions,
                max_new_tokens=max_new_tokens,
                use_corrected_for_prediction=use_corr,
            )
            self._send_json(res.to_dict())
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    if AppState.assistant is None:
        AppState.assistant = SmartWritingAssistant(local_files_only=True)
    return ThreadingHTTPServer((host, port), RequestHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Grammar & Predictive Text Web UI")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    print("Loading Grammar (Flan-T5) & Predictive Text (DistilGPT2) models...")
    server = create_server(host=args.host, port=args.port)
    assert AppState.assistant is not None
    print(f"Grammar model    : {AppState.assistant.grammar.model_source}")
    print(f"Predictive model : {AppState.assistant.predictive.model_source}")
    print(f"Server running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
