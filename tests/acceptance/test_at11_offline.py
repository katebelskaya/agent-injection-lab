"""AT-11: the suite runs offline. The guard in tests/conftest.py blocks every non-local
connection."""

import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from netguard import NetworkBlockedError


def test_guard_blocks_outside_connections() -> None:
    with pytest.raises(NetworkBlockedError):
        socket.create_connection(("203.0.113.10", 443), timeout=1)


def test_guard_allows_this_machine() -> None:
    class Hello(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Hello)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with socket.create_connection(server.server_address[:2], timeout=2) as sock:
            sock.sendall(b"GET / HTTP/1.0\r\n\r\n")
            assert sock.recv(64).startswith(b"HTTP/1.0 204")
    finally:
        server.shutdown()
