"""Exercise real logging sinks with synthetic graph and database values."""

import logging
import os
import subprocess
import sys
from io import StringIO
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from cognee.infrastructure.databases.relational.sqlalchemy.SqlAlchemyAdapter import (
    SQLAlchemyAdapter,
)
from cognee.modules import observability
from cognee.modules.ontology.construct_data_points_and_edges_with_ontology import (
    canonicalize_extracted_graphs,
)
from cognee.modules.ontology.rdf_xml.RDFLibOntologyResolver import RDFLibOntologyResolver
from cognee.shared.data_models import KnowledgeGraph, Node
from cognee.shared.exception_summary import sanitize_sentry_event, sensitive_error_summary


class DriverError(Exception):
    sqlstate = "40P01"


def test_logging_sinks_do_not_render_statement_or_traceback(tmp_path):
    # Cognee installs its handlers and uncaught exception hook once, at import time.
    log_path = tmp_path / "safe.log"
    program = """
import logging
import sys
from sqlalchemy.exc import DBAPIError
from cognee.shared.logging_utils import get_logger

class DriverError(Exception):
    sqlstate = "40P01"

log = get_logger("pipeline")
secret = "private_fixture_value"
try:
    raise DBAPIError("INSERT INTO " + secret, (secret,), DriverError("DETAIL " + secret))
except DBAPIError as error:
    log.exception("failed " + secret, row=secret)
    log.error("failed %s", error)
    log.error("failed", exc_info=sys.exc_info())
    log.error("failed", error=error)
    log.error(f"formatted: {error}")
    log.error("failed", detail=str(error))
    log.error("wrapped", exc_info=RuntimeError(str(error)))
    logging.getLogger("uvicorn.error").exception("server " + secret)
    logging.getLogger("worker").exception("worker " + secret)
    sys.excepthook(*sys.exc_info())
    try:
        raise RuntimeError(secret) from error
    except RuntimeError as wrapper:
        log.error("failed " + secret, exc_info=wrapper)
log.info("cognee_ledger_deadlock_retry attempt=%d", 2)
try:
    raise ValueError("ordinary diagnostic")
except ValueError:
    log.exception("ordinary failure")
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        env={
            **os.environ,
            "LOG_FILE_NAME": str(log_path),
            "COGNEE_LOG_FILE": "true",
            "LOG_LEVEL": "INFO",
            "TELEMETRY_DISABLED": "1",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    for output in (result.stdout + result.stderr, log_path.read_text()):
        assert "private_fixture_value" not in output
        assert "[parameters:" not in output
        assert "DBAPIError (DriverError) SQLSTATE 40P01" in output
        assert "cognee_ledger_deadlock_retry attempt=2" in output
        assert "ordinary diagnostic" in output
        assert "Logging error" not in output


def test_ontology_reports_distinct_lookup_counts_only(caplog):
    marker = "syntheticprivate"
    ontology = StringIO(
        f"<https://example.test/#{marker}> a <http://www.w3.org/2002/07/owl#Class> ."
    )
    with caplog.at_level(logging.DEBUG):
        resolver = RDFLibOntologyResolver(ontology_file=ontology)
        graph = KnowledgeGraph(
            nodes=[
                Node(id=str(i), name=f"absent{marker}", type=marker, description="")
                for i in range(2)
            ],
            edges=[],
        )
        canonicalize_extracted_graphs([MagicMock()], [graph], resolver)
    assert marker not in caplog.text.lower()
    assert "category=classes matched=1 unmatched=0" in caplog.text
    assert "category=individuals matched=0 unmatched=1" in caplog.text


@pytest.mark.asyncio
async def test_engine_hides_bound_parameters_on_failure():
    engine = SQLAlchemyAdapter("sqlite+aiosqlite:///:memory:").engine
    try:
        async with engine.connect() as connection:
            with pytest.raises(DBAPIError) as failure:
                await connection.execute(
                    text("SELECT :value FROM missing"), {"value": "private_row"}
                )
        assert "private_row" not in str(failure.value)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_postgres_hides_parameters_even_with_pool_overrides():
    pytest.importorskip("asyncpg")
    engine = SQLAlchemyAdapter(
        "postgresql+asyncpg://localhost/test", pool_args={"hide_parameters": False}
    ).engine
    try:
        assert engine.sync_engine.hide_parameters
    finally:
        await engine.dispose()


def test_sentry_omits_frames_and_breadcrumbs_for_nested_database_errors():
    event = {"event_id": "id", "breadcrumbs": ["private"], "exception": {"value": "private"}}
    wrapper = RuntimeError("private")
    wrapper.__cause__ = DBAPIError("private", ("private",), DriverError("private"))
    hint = {"exc_info": (RuntimeError, wrapper, None)}
    assert sanitize_sentry_event(event, hint) == {
        "event_id": "id",
        "message": "DBAPIError (DriverError) SQLSTATE 40P01",
    }
    record = logging.makeLogRecord(hint)
    assert sanitize_sentry_event(event, {"log_record": record}) == sanitize_sentry_event(
        event, hint
    )
    assert sanitize_sentry_event(event, {}) is event


def test_pipeline_trace_summarizes_error_and_propagates_original(monkeypatch):
    tracer = MagicMock()
    monkeypatch.setattr(observability, "is_tracing_enabled", lambda: True)
    monkeypatch.setattr(observability, "get_tracer", lambda: tracer)
    error = DriverError("private")
    with pytest.raises(DriverError) as failure, observability.new_span("task") as span:
        raise error
    assert failure.value is error
    tracer.start_as_current_span.assert_called_once_with(
        "task", record_exception=False, set_status_on_exception=False
    )
    span.record_exception.assert_not_called()
    span.set_status.assert_called_once_with(
        observability.OtelStatusCode.ERROR, "DriverError SQLSTATE 40P01"
    )


def test_exception_group_and_cycle():
    wrapper = RuntimeError("private")
    wrapper.__cause__ = wrapper
    assert sensitive_error_summary(wrapper) is None
    if sys.version_info >= (3, 11):
        from builtins import ExceptionGroup

        group = ExceptionGroup("private", [DriverError("private"), wrapper])
        assert sensitive_error_summary(group) == "DriverError SQLSTATE 40P01"
