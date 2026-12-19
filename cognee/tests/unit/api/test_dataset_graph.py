"""The graph view must keep relationships to nodes that only have an ID."""

from contextlib import nullcontext
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.api.v1.datasets.routers.get_datasets_router import get_datasets_router
from cognee.modules.users.methods import get_authenticated_user

formatter = import_module("cognee.modules.graph.methods.get_formatted_graph_data")


@pytest.mark.parametrize("missing_type", [None, "", "   "])
def test_dataset_graph_preserves_untyped_endpoints(monkeypatch, missing_type):
    dataset_id, owner_id = uuid4(), uuid4()
    source, target, named = (str(uuid4()) for _ in range(3))
    nodes = [
        (source, {"id": source, "type": "Entity", "name": None, "count": 0, "updated_at": 1}),
        (target, {"id": target}),
        (named, {"type": missing_type, "name": "Example", "description": None}),
    ]
    edges = [(source, target, "mentions", {}), (target, named, "references", {})]
    engine = SimpleNamespace(get_graph_data=AsyncMock(return_value=(nodes, edges)))
    monkeypatch.setattr(formatter, "get_graph_engine", AsyncMock(return_value=engine))
    monkeypatch.setattr(
        formatter,
        "get_authorized_dataset",
        AsyncMock(return_value=SimpleNamespace(owner_id=owner_id)),
    )
    monkeypatch.setattr(
        formatter, "set_database_global_context_variables", Mock(return_value=nullcontext())
    )
    warning = Mock()
    monkeypatch.setattr(formatter.logger, "warning", warning)

    app = FastAPI()
    app.include_router(get_datasets_router(), prefix="/api/v1/datasets")
    app.dependency_overrides[get_authenticated_user] = lambda: SimpleNamespace(id=owner_id)
    with TestClient(app) as client:
        response = client.get(f"/api/v1/datasets/{dataset_id}/graph")

    assert response.status_code == 200
    assert response.json() == {
        "nodes": [
            {
                "id": source,
                "type": "Entity",
                "label": f"Entity_{source}",
                "properties": {"count": 0},
            },
            {"id": target, "type": "Node", "label": f"Node_{target}", "properties": {}},
            {"id": named, "type": "Node", "label": "Example", "properties": {}},
        ],
        "edges": [
            {"source": source, "target": target, "label": "mentions"},
            {"source": target, "target": named, "label": "references"},
        ],
    }
    assert nodes[1][1] == {"id": target}
    warning.assert_called_once()
    assert warning.call_args.args[1] == 2
