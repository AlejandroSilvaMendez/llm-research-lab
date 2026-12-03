"""A small local web page to try prompts. Loopback only; nothing is stored.

Requests must address the loopback host and carry a custom header, so that other web sites
open in the same browser cannot drive the model.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .generate import Sampling

PAGE = Path(__file__).with_name("page.html")
MAX_BODY = 64 * 1024
HEADER = "X-GEN00"
FIELDS = ("max_new_tokens", "seed", "greedy", "temperature", "top_k", "top_p")


def parse_request(body):
    """(prompt, Sampling) from a request body; unknown keys are rejected."""
    data = json.loads(body.decode("utf-8"))
    if not isinstance(data, dict) or set(data) - {"prompt", *FIELDS}:
        raise ValueError("Unknown request fields")
    prompt = data.pop("prompt", None)
    if not isinstance(prompt, str):
        raise ValueError("prompt is required")
    return prompt, Sampling(**data)


def make_handler(generator, port, busy):
    hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "gen00"

        def log_message(self, *_arguments):  # Prompts and requests are not logged.
            pass

        def reply(self, status, content_type, body):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.headers_common()
            self.end_headers()
            self.wfile.write(body)

        def headers_common(self):
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                "connect-src 'self'; frame-ancestors 'none'",
            )

        def error(self, status, message):
            self.reply(status, "application/json", json.dumps({"error": message}).encode())

        def do_GET(self):
            if self.headers.get("Host") not in hosts:
                return self.error(403, "host")
            if self.path != "/":
                return self.error(404, "not found")
            return self.reply(200, "text/html; charset=utf-8", PAGE.read_bytes())

        def do_POST(self):
            if self.headers.get("Host") not in hosts or self.headers.get(HEADER) != "1":
                return self.error(403, "request not allowed")
            if self.path != "/generate":
                return self.error(404, "not found")
            try:
                length = int(self.headers.get("Content-Length", ""))
                if not 0 < length <= MAX_BODY:
                    raise ValueError("Request body size")
                prompt, sampling = parse_request(self.rfile.read(length))
                generator.encode_prompt(prompt)
            except (ValueError, TypeError, UnicodeError) as error:
                return self.error(400, str(error))
            if not busy.acquire(blocking=False):
                return self.error(409, "Ya hay una generación en curso")
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.headers_common()
                self.end_headers()
                for event in generator.stream(prompt, sampling):
                    self.wfile.write(json.dumps(event, ensure_ascii=False).encode() + b"\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # The page was closed or the user pressed stop.
            finally:
                busy.release()

    return Handler


def create_server(generator, port):
    server = ThreadingHTTPServer(("127.0.0.1", port), None)
    server.RequestHandlerClass = make_handler(generator, server.server_address[1], threading.Lock())
    return server


def serve(generator, port):
    server = create_server(generator, port)
    print(f"GEN-00 listo en http://localhost:{port}  (Ctrl+C para cerrar)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
