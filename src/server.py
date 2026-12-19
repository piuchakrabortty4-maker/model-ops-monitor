"""Minimal HTTP API over the monitor (stdlib http.server only).

Endpoints:
    GET  /health  -> {"status": "ok", "service": "model-ops-monitor", ...}
    GET  /        -> endpoint documentation as JSON
    POST /check   -> body {"reference": [records...],
                           "current":   [records...],
                           "config":    {optional overrides}}
                     returns the same report dict the CLI emits as JSON.

Honest limits: no authentication, no TLS, in-memory request bodies
(capped at MAX_BODY_BYTES). It binds to localhost by default and exists
so the report can be integrated/tested over HTTP -- it is not a
production service and must not be exposed as one.
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY_BYTES = 5 * 1024 * 1024  # 5 MiB


def make_handler(base_config: dict):
    """Build a request-handler class bound to a base monitor config.

    Imported lazily inside the handler to avoid a circular import
    (monitor imports this module for the ``serve`` subcommand).
    """
    class MonitorHandler(BaseHTTPRequestHandler):
        server_version = "model-ops-monitor/2.0"

        def log_message(self, *args):  # keep test/CLI output clean
            pass

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 (http.server naming)
            if self.path == "/health":
                self._send_json(200, {"status": "ok",
                                      "service": "model-ops-monitor",
                                      "version": "2.0"})
            elif self.path == "/":
                self._send_json(200, {
                    "service": "model-ops-monitor",
                    "endpoints": {
                        "GET /health": "liveness check",
                        "POST /check": ("body {reference: [...], current: [...], "
                                        "config: {...optional}} -> monitor report"),
                    },
                    "note": "Learning project API: no auth/TLS, localhost by default.",
                })
            else:
                self._send_json(404, {"error": f"unknown path: {self.path}"})

        def do_POST(self):  # noqa: N802
            if self.path != "/check":
                self._send_json(404, {"error": f"unknown path: {self.path}"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json(413, {"error": "body missing or too large "
                                               f"(limit {MAX_BODY_BYTES} bytes)"})
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self._send_json(400, {"error": "request body is not valid JSON"})
                return
            reference, current = payload.get("reference"), payload.get("current")
            if not isinstance(reference, list) or not isinstance(current, list):
                self._send_json(400, {"error": "body must contain 'reference' "
                                               "and 'current' record lists"})
                return
            from .monitor import build_report, merge_config
            config = merge_config(base_config, payload.get("config") or {})
            try:
                report = build_report(reference, current, config)
            except Exception as exc:  # surface as 400, never crash the server
                self._send_json(400, {"error": f"could not build report: {exc}"})
                return
            self._send_json(200, report)

    return MonitorHandler


def create_server(host: str = "127.0.0.1", port: int = 8080,
                  config: dict | None = None) -> ThreadingHTTPServer:
    from .monitor import load_config
    return ThreadingHTTPServer((host, port),
                               make_handler(config or load_config()))


def serve(host: str = "127.0.0.1", port: int = 8080,
          config: dict | None = None) -> int:
    server = create_server(host, port, config)
    print(f"model-ops-monitor API on http://{host}:{server.server_address[1]} "
          "(GET /health, POST /check) -- Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
