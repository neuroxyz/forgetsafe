import pytest

import forgetsafe
from forgetsafe import ForgetRequest, MemoryGraph, forget, verify
from forgetsafe.testing.fixtures import make_memory_graph


def test_import_and_version() -> None:
    assert forgetsafe.__version__ == "0.0.1"


def test_request_defaults_to_dry_run() -> None:
    assert ForgetRequest(tenant_id="t", user_id="u").dry_run is True


def test_memory_graph_constructs() -> None:
    assert isinstance(make_memory_graph(), MemoryGraph)


def test_forget_and_verify_not_yet_implemented() -> None:
    graph = make_memory_graph()
    with pytest.raises(NotImplementedError):
        forget(graph, ForgetRequest(tenant_id="t", user_id="u"))
    with pytest.raises(NotImplementedError):
        verify(graph, "req")
