import socket

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run integration tests requiring a live Oracle container.",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-integration"):
        return
    skip_int = pytest.mark.skip(reason="needs --run-integration")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip_int)


@pytest.fixture(autouse=True)
def _no_network_in_unit_tests(request, monkeypatch):
    """Unit tests need neither a network nor a database: any connection attempt fails the test.

    Tests that really download from HuggingFace (``slow``) or talk to Oracle (``integration``) opt out.
    """
    if request.node.get_closest_marker("slow") or request.node.get_closest_marker("integration"):
        return

    def refuse(*_args, **_kwargs):
        raise RuntimeError(
            "network access in a unit test: fake the call, or mark the test `slow` (HuggingFace) or "
            "`integration` (Oracle)"
        )

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
