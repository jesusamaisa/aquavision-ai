import http.server
import io
import re
import threading
import zipfile

import pytest

from aquavision.download import extract_prefix


@pytest.fixture
def server():
    """A small HTTP server that supports range requests and counts the bytes it sends."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for i in range(30):
            archive.writestr(f"real/{i:02d}.bin", bytes([i]) * 1000)
        archive.writestr("synthetic/big.bin", b"\1" * 30_000_000)
    data = buffer.getvalue()

    class Handler(http.server.BaseHTTPRequestHandler):
        sent = 0

        def do_GET(self):
            start, end = map(int, re.match(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups())
            part = data[start : end + 1]
            type(self).sent += len(part)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            self.wfile.write(part)

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/", Handler
    httpd.shutdown()


def test_only_the_requested_folder_is_extracted(server, tmp_path):
    url, handler = server
    assert extract_prefix(url, "real/", tmp_path, workers=2) == 30
    assert (tmp_path / "real" / "07.bin").read_bytes() == bytes([7]) * 1000
    assert not (tmp_path / "synthetic").exists()
    assert not list(tmp_path.rglob("*.part"))


def test_a_second_run_only_fetches_what_is_missing(server, tmp_path):
    url, _ = server
    extract_prefix(url, "real/", tmp_path, workers=2)
    (tmp_path / "real" / "03.bin").write_bytes(b"cut off")
    assert extract_prefix(url, "real/", tmp_path, workers=2) == 1
    assert (tmp_path / "real" / "03.bin").read_bytes() == bytes([3]) * 1000
