from importlib.resources import files

import pytest
from fastapi.testclient import TestClient

from aquavision.api import create_app
from aquavision.config import Settings

SAMPLES = files("aquavision") / "static" / "samples"


@pytest.fixture(scope="session")
def frame_bytes():
    return (SAMPLES / "frame.jpg").read_bytes()


@pytest.fixture(scope="session")
def clip_bytes():
    return (SAMPLES / "clip.webm").read_bytes()


@pytest.fixture
def make_client(tmp_path):
    clients = []

    def make(**overrides):
        settings = Settings(_env_file=None, storage_dir=tmp_path, **overrides)
        client = TestClient(create_app(settings))
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)
