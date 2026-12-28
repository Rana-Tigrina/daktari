import pytest
from fastapi.testclient import TestClient

from helpers import fake, svc, web
from daktari import guard as g  # noqa: E402  helpers sets the path


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(web, "guard", g.Guard(g.Counter()))
    monkeypatch.setattr(svc, "ai", fake([]))
    return TestClient(web.app)
