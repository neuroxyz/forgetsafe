import pytest

import forgetsafe
from forgetsafe import ForgetRequest, MemoryGraph, verify
from forgetsafe.forget.resolve import UserScope
from forgetsafe.testing.fixtures import make_memory_graph


def test_import_and_version() -> None:
    assert forgetsafe.__version__ == "0.2.1"


def test_request_defaults_to_dry_run() -> None:
    req = ForgetRequest(tenant_id="t", user_id="u", scope=UserScope())
    assert req.dry_run is True and req.reason.value == "other"


def test_memory_graph_constructs() -> None:
    assert isinstance(make_memory_graph(), MemoryGraph)


def test_verify_unknown_request_is_an_error() -> None:
    from forgetsafe.pipeline.errors import PipelineError

    with pytest.raises(PipelineError):
        verify(make_memory_graph(), "req")
