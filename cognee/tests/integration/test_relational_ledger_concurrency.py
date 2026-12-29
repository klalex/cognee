"""Concurrent ledger writes against the same PostgreSQL service as the PGVector tests."""

import asyncio
import os
from importlib import import_module
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.schema import CreateSchema, DropSchema

from cognee.infrastructure.engine import DataPoint
from cognee.modules.graph.models import Edge, Node

storage = import_module("cognee.tasks.storage.add_data_points")
PG_URL = os.getenv("TEST_PGVECTOR_URL")


class LedgerPoint(DataPoint):
    text: str
    metadata: dict = {"index_fields": ["text"]}


@pytest.mark.skipif(not PG_URL, reason="TEST_PGVECTOR_URL not set")
@pytest.mark.asyncio
@pytest.mark.parametrize("force_deadlock", [False, True])
async def test_concurrent_ledger_writes(monkeypatch, force_deadlock):
    schema = f"ledger_{uuid4().hex}"
    engine = create_async_engine(PG_URL, execution_options={"schema_translate_map": {None: schema}})
    sessions = async_sessionmaker(engine)
    monkeypatch.setattr(storage, "get_async_session", sessions)
    upsert = storage.upsert_edges
    writers_ready = asyncio.Event()
    attempts = 0
    locked = 0

    async def concurrent_edges(edges, **kwargs):
        nonlocal attempts, locked
        attempts += 1
        if force_deadlock and attempts <= 2:
            # Reproduce the old lock cycle. Each transaction holds one key before
            # it requests the other's. The retry uses the real ordered writer.
            await upsert(edges[:1], **kwargs)
            locked += 1
            if locked == 2:
                writers_ready.set()
            await writers_ready.wait()
            await upsert(edges[1:], **kwargs)
        else:
            await upsert(edges, **kwargs)

    monkeypatch.setattr(storage, "upsert_edges", concurrent_edges)
    points = [LedgerPoint(text="first"), LedgerPoint(text="second")]
    edges = [(points[0].id, points[1].id, label, {}) for label in ("one", "two")]
    scope = {"tenant_id": uuid4(), "user_id": uuid4(), "dataset_id": uuid4()}
    writers = [{"data_id": uuid4(), "pipeline_run_id": uuid4()} for _ in range(2)]

    try:
        async with engine.begin() as conn:
            await conn.execute(CreateSchema(schema))
            await conn.run_sync(Node.__table__.create)
            await conn.run_sync(Edge.__table__.create)

        await asyncio.wait_for(
            asyncio.gather(
                storage._write_relational_ledger(points, edges, **scope, **writers[0]),
                storage._write_relational_ledger(points[::-1], edges[::-1], **scope, **writers[1]),
            ),
            timeout=20,
        )
        assert attempts == (3 if force_deadlock else 2)
        async with sessions() as session:
            nodes = (await session.scalars(select(Node))).all()
            stored = (await session.scalars(select(Edge))).all()
        # Nodes are per document. Shared edges retain the first committing writer's ownership.
        assert len(nodes) == 4
        assert {node.data_id for node in nodes} == {writer["data_id"] for writer in writers}
        assert len(stored) == 2
        assert {edge.relationship_name for edge in stored} == {"one", "two"}
        assert len({edge.pipeline_run_id for edge in stored}) == 1
        assert stored[0].pipeline_run_id in {writer["pipeline_run_id"] for writer in writers}
    finally:
        async with engine.begin() as conn:
            await conn.execute(DropSchema(schema, cascade=True, if_exists=True))
        await engine.dispose()
