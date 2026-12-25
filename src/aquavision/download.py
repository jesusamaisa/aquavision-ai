"""Download the parts of the public datasets that the project needs.

The BrackishMOT archive also holds synthetic renderings that are not used here. A zip file can be
read from any position, so only the byte ranges of the real recordings are requested. That is
0.98 GB instead of 1.96 GB, and several ranges can be fetched at the same time.
"""

import io
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/"
BRACKISH_MOT = KAGGLE + "maltepedersen/brackishmot"
BRACKISH = KAGGLE + "aalborguniversity/brackish-dataset"


class HttpFile(io.RawIOBase):
    """A read-only, seekable view of a remote file, backed by HTTP range requests."""

    def __init__(self, url: str, retries: int = 5) -> None:
        """Resolve redirects once and read the size of the file."""
        self._retries = retries
        self._position = 0
        self._url = url
        with self._request(0, 0) as response:
            self._url = response.geturl()
            self._size = int(response.headers["Content-Range"].split("/")[1])

    def _request(self, start: int, end: int):
        request = urllib.request.Request(self._url, headers={"Range": f"bytes={start}-{end}"})
        response = urllib.request.urlopen(request, timeout=60)
        if response.status != 206:
            raise OSError("the server does not support partial downloads")
        return response

    def seekable(self) -> bool:
        """Return True: any position can be requested."""
        return True

    def readable(self) -> bool:
        """Return True."""
        return True

    def tell(self) -> int:
        """Return the current position."""
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Move without downloading anything."""
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._position, io.SEEK_END: self._size}[whence]
        self._position = base + offset
        return self._position

    def readinto(self, buffer) -> int:
        """Fill ``buffer`` from the current position, retrying on network errors."""
        if self._position >= self._size:
            return 0
        end = min(self._position + len(buffer), self._size) - 1
        for attempt in range(self._retries):
            try:
                with self._request(self._position, end) as response:
                    data = response.read()
                break
            except (urllib.error.URLError, OSError):
                if attempt == self._retries - 1:
                    raise
                time.sleep(2**attempt)
        buffer[: len(data)] = data
        self._position += len(data)
        return len(data)


def open_remote_zip(url: str, buffer_size: int = 1 << 20) -> zipfile.ZipFile:
    """Open a remote zip file; only its table of contents is downloaded at this point."""
    return zipfile.ZipFile(io.BufferedReader(HttpFile(url), buffer_size))


def extract_prefix(url: str, prefix: str, destination: Path, workers: int = 8) -> int:
    """Extract every member below ``prefix`` and return how many files were missing before.

    Files that already exist with the right size are skipped, so an interrupted download can be
    continued by running it again. ``zipfile`` checks the CRC of every member it reads.
    """
    destination = destination.resolve()
    with open_remote_zip(url) as archive:
        members = [m for m in archive.infolist() if m.filename.startswith(prefix)]
    missing = []
    for member in members:
        target = (destination / member.filename).resolve()
        if not target.is_relative_to(destination):
            raise ValueError(f"unsafe path in archive: {member.filename}")
        if member.is_dir() or (target.exists() and target.stat().st_size == member.file_size):
            continue
        missing.append(member)
    missing.sort(key=lambda m: m.header_offset)

    def extract(chunk: list[zipfile.ZipInfo]) -> None:
        # Neighbouring members are read from one buffer, so each request serves many small files.
        with open_remote_zip(url, buffer_size=8 << 20) as archive:
            for member in chunk:
                target = destination / member.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_name(target.name + ".part")
                partial.write_bytes(archive.read(member))
                partial.replace(target)

    size = max(len(missing) // (workers * 4), 1)
    chunks = [missing[i : i + size] for i in range(0, len(missing), size)]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(extract, chunks))
    return len(missing)


def download_all(destination: Path) -> None:
    """Fetch the real BrackishMOT recordings and the original Brackish annotations."""
    # The original annotations keep the recording times that BrackishMOT dropped.
    extract_prefix(BRACKISH, "annotations/annotations_COCO/", destination / "brackish", workers=2)
    extract_prefix(BRACKISH_MOT, "BrackishMOT/", destination / "brackishmot")
