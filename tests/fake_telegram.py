"""A Telegram Bot API stand-in on 127.0.0.1 that records every request and can refuse chosen methods."""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from email import message_from_bytes
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock
from urllib import parse

from alttez.reports import telegram_delivery


@dataclass(frozen=True, slots=True)
class Recorded:
    method: str
    content_type: str
    body: bytes

    @property
    def fields(self) -> dict[str, str]:
        """Text fields of the request, form-encoded or multipart."""
        if self.content_type.startswith("multipart/form-data"):
            raw = f"Content-Type: {self.content_type}\r\n\r\n".encode() + self.body
            return {
                part.get_param("name", header="content-disposition"): part.get_content()
                for part in message_from_bytes(raw, policy=HTTP).iter_parts()
                if part.get_filename() is None
            }
        return {k: v[0] for k, v in parse.parse_qs(self.body.decode("utf-8")).items()}

    @property
    def file(self) -> tuple[str, str, bytes]:
        """Name, content type and bytes of the uploaded file of a multipart request."""
        raw = f"Content-Type: {self.content_type}\r\n\r\n".encode() + self.body
        (part,) = (p for p in message_from_bytes(raw, policy=HTTP).iter_parts() if p.get_filename() is not None)
        return part.get_filename(), part.get_content_type(), part.get_payload(decode=True)


class FakeTelegram:
    """Use as a context manager; ``refuse`` maps a method name to the HTTP status it answers with."""

    def __init__(self, refuse: dict[str, int] | None = None) -> None:
        self.refuse = dict(refuse or {})
        self.requests: list[Recorded] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                method = re.fullmatch(r"/bot[^/]+/(\w+)", self.path).group(1)
                outer.requests.append(Recorded(method, self.headers.get("Content-Type", ""), body))
                status = outer.refuse.get(method, 200)
                payload = json.dumps({"ok": status == 200}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def api_url(self, bot_token: str, method: str) -> str:
        return f"{self.base_url}/bot{bot_token}/{method}"

    def __enter__(self) -> FakeTelegram:
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def methods(self) -> list[str]:
        return [r.method for r in self.requests]

    def of(self, method: str) -> list[Recorded]:
        return [r for r in self.requests if r.method == method]


def point_delivery_at(fake: FakeTelegram):
    """Patch the Telegram URL builder of the current process only."""
    return mock.patch.object(telegram_delivery, "_api_url", fake.api_url)
