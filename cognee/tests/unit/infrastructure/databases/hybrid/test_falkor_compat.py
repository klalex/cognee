"""Compatibility patches for older community Falkor adapters."""

import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from cognee.infrastructure.databases.hybrid.falkor import compat


@pytest.mark.asyncio
async def test_provenance_kwargs_wrapper_ignores_extra_args():
    calls = []

    async def original(self, items):
        calls.append(items)
        return "ok"

    wrapped = compat._wrap_ignore_provenance_kwargs(original)
    result = await wrapped(
        SimpleNamespace(),
        ["node-1"],
        source_ref_key="dataset:data",
        pipeline_run_id="run-1",
    )

    assert result == "ok"
    assert calls == [["node-1"]]


@pytest.mark.asyncio
async def test_patch_accepts_provenance_kwargs_on_legacy_adapter(monkeypatch):
    class LegacyAdapter:
        async def add_nodes(self, nodes):
            return len(nodes)

        async def add_edges(self, edges):
            return len(edges)

    parent = types.ModuleType("cognee_community_hybrid_adapter_falkor")
    parent.__path__ = []
    child = types.ModuleType("cognee_community_hybrid_adapter_falkor.falkor_adapter")
    child.FalkorDBAdapter = LegacyAdapter

    monkeypatch.setitem(sys.modules, "cognee_community_hybrid_adapter_falkor", parent)
    monkeypatch.setitem(sys.modules, "cognee_community_hybrid_adapter_falkor.falkor_adapter", child)
    monkeypatch.setattr(compat, "_PROVENANCE_KWARGS_PATCHED", False)

    compat.patch_falkor_adapter_provenance_kwargs()

    adapter = LegacyAdapter()
    assert await adapter.add_nodes(["a"], source_ref_key="sr", pipeline_run_id="run") == 1
    assert await adapter.add_edges([("a", "b", "R", {})], source_ref_key="sr") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_result", [False, True])
async def test_graph_reader_uses_logical_topology_and_preserves_properties(
    monkeypatch, legacy_result
):
    class Adapter:
        pass

    child = types.ModuleType("cognee_community_hybrid_adapter_falkor.falkor_adapter")
    child.FalkorDBAdapter = Adapter
    monkeypatch.setitem(sys.modules, child.__name__, child)
    compat.patch_falkor_adapter_graph_data()
    compat.patch_falkor_adapter_graph_data()  # repeated factory calls are safe

    props = {
        "source_node_id": "stale-source",
        "target_node_id": "stale-target",
        "relationship_name": "made from",
        "weight": 0.7,
    }
    results = [
        [["logical-a", {"id": "logical-a"}], ["logical-b", {"id": "logical-b"}]],
        [
            ["logical-a", "logical-b", "contains", {}],
            ["logical-b", "logical-a", "made_from", props],
        ],
    ]
    if legacy_result:
        results = [SimpleNamespace(result_set=rows) for rows in results]
    adapter = Adapter()
    adapter.query = AsyncMock(side_effect=results)
    nodes, edges = await adapter.get_graph_data()

    assert nodes[0] == ("logical-a", {"id": "logical-a"})
    assert edges[0] == (
        "logical-a",
        "logical-b",
        "contains",
        {
            "source_node_id": "logical-a",
            "target_node_id": "logical-b",
        },
    )
    assert edges[1] == (
        "logical-b",
        "logical-a",
        "made from",
        {
            **props,
            "source_node_id": "logical-b",
            "target_node_id": "logical-a",
        },
    )
    assert props["source_node_id"] == "stale-source"  # no input mutation
    query = adapter.query.call_args_list[1].args[0]
    assert "n.id, m.id" in query
    assert "ID(n)" not in query


@pytest.mark.asyncio
@pytest.mark.parametrize("marker_only", [False, True])
async def test_graph_reader_excludes_dataset_marker_and_its_edges(marker_only):
    marker = "dataset_root"
    nodes = [[marker, {"id": marker}]]
    edges = []
    if not marker_only:
        nodes.extend([["a", {"id": "a"}], ["b", {"id": "b", "type": "Entity"}]])
        edges.extend(
            [
                [marker, "a", "internal", {}],
                ["b", marker, "internal", {}],
                ["a", "b", "mentions", {}],
            ]
        )

    adapter = SimpleNamespace(query=AsyncMock(side_effect=[nodes, edges]))
    visible_nodes, visible_edges = await compat._get_graph_data(adapter)

    assert [node[0] for node in visible_nodes] == ([] if marker_only else ["a", "b"])
    assert [edge[:3] for edge in visible_edges] == ([] if marker_only else [("a", "b", "mentions")])


@pytest.mark.asyncio
async def test_graph_reader_empty_graph():
    adapter = SimpleNamespace(query=AsyncMock(side_effect=[[], []]))
    assert await compat._get_graph_data(adapter) == ([], [])


@pytest.mark.asyncio
async def test_filtered_graph_data_accepts_include_edges(monkeypatch):
    class LegacyAdapter:
        async def get_filtered_graph_data(self, attribute_filters):
            return (["node"], [("a", "b", "R", {})])

    child = types.ModuleType("cognee_community_hybrid_adapter_falkor.falkor_adapter")
    child.FalkorDBAdapter = LegacyAdapter
    monkeypatch.setitem(sys.modules, child.__name__, child)
    monkeypatch.setattr(compat, "_FILTERED_GRAPH_DATA_PATCHED", False)

    compat.patch_falkor_adapter_filtered_graph_data()

    adapter = LegacyAdapter()
    nodes, edges = await adapter.get_filtered_graph_data(
        [{"type": ["FactConflict"]}], include_edges=False
    )
    assert nodes == ["node"]
    assert edges == []

    nodes, edges = await adapter.get_filtered_graph_data([{"type": ["FactConflict"]}])
    assert edges == [("a", "b", "R", {})]


@pytest.mark.asyncio
async def test_retrieve_wraps_falkor_node_rows_as_scored_results(monkeypatch):
    class Node:
        def __init__(self, properties):
            self.properties = properties

    class LegacyAdapter:
        async def retrieve(self, collection_name, data_point_ids):
            return [
                [Node({"id": "3d789d76-638a-5e88-beb1-59e34e1486b4", "text": "chunk"})],
                [Node({"text": "missing id"})],
            ]

    child = types.ModuleType("cognee_community_hybrid_adapter_falkor.falkor_adapter")
    child.FalkorDBAdapter = LegacyAdapter
    monkeypatch.setitem(sys.modules, child.__name__, child)
    monkeypatch.setattr(compat, "_RETRIEVE_PATCHED", False)

    compat.patch_falkor_adapter_retrieve()
    compat.patch_falkor_adapter_retrieve()

    rows = await LegacyAdapter().retrieve(
        "DocumentChunk_text",
        ["3d789d76-638a-5e88-beb1-59e34e1486b4"],
    )
    assert len(rows) == 1
    assert str(rows[0].id) == "3d789d76-638a-5e88-beb1-59e34e1486b4"
    assert rows[0].payload["text"] == "chunk"


@pytest.mark.asyncio
async def test_retrieve_accepts_include_vector_from_node_properties(monkeypatch):
    class Node:
        def __init__(self, properties):
            self.properties = properties

    seen = {}

    class LegacyAdapter:
        async def retrieve(self, collection_name, data_point_ids):
            seen["args"] = (collection_name, data_point_ids)
            return [
                [
                    Node(
                        {
                            "id": "3d789d76-638a-5e88-beb1-59e34e1486b4",
                            "text": "summary",
                            "text_vector": [0.25, 0.5],
                        }
                    )
                ]
            ]

    child = types.ModuleType("cognee_community_hybrid_adapter_falkor.falkor_adapter")
    child.FalkorDBAdapter = LegacyAdapter
    monkeypatch.setitem(sys.modules, child.__name__, child)
    monkeypatch.setattr(compat, "_RETRIEVE_PATCHED", False)

    compat.patch_falkor_adapter_retrieve()
    rows = await LegacyAdapter().retrieve(
        "GlobalContextSummary_text",
        ["3d789d76-638a-5e88-beb1-59e34e1486b4"],
        include_vector=True,
    )

    assert seen["args"] == (
        "GlobalContextSummary_text",
        ["3d789d76-638a-5e88-beb1-59e34e1486b4"],
    )
    assert rows[0].payload["text"] == "summary"
    assert rows[0].payload["vector"] == [0.25, 0.5]
    assert "text_vector" not in rows[0].payload


@pytest.mark.asyncio
async def test_has_collection_uses_the_vector_index_not_the_graph_name(monkeypatch):
    class LegacyAdapter:
        graph_name = "cognee"

        def __init__(self):
            self.driver = self
            self.checked = None

        def select_graph(self, name):
            return f"graph:{name}"

        def has_vector_index(self, graph, label, property_name):
            self.checked = (graph, label, property_name)
            return label == "Entity" and property_name == "name_vector"

        async def has_collection(self, collection_name):
            return collection_name == "cognee"

    child = types.ModuleType("cognee_community_hybrid_adapter_falkor.falkor_adapter")
    child.FalkorDBAdapter = LegacyAdapter
    monkeypatch.setitem(sys.modules, child.__name__, child)
    monkeypatch.setattr(compat, "_HAS_COLLECTION_PATCHED", False)

    compat.patch_falkor_adapter_has_collection()
    compat.patch_falkor_adapter_has_collection()
    adapter = LegacyAdapter()

    assert await adapter.has_collection("Entity_name") is True
    assert adapter.checked == ("graph:cognee", "Entity", "name_vector")
    assert await adapter.has_collection("DocumentChunk_text") is False
    assert await adapter.has_collection("cognee") is True


@pytest.mark.asyncio
async def test_retrieve_leaves_scored_rows_unchanged():
    scored = SimpleNamespace(id="already-scored", payload={"text": "kept"})
    assert compat._scored_retrieve_rows([scored, []]) == [scored]


@pytest.fixture
def vector_adapter(monkeypatch):
    from cognee.infrastructure.databases.vector.vector_db_interface import VectorDBInterface

    class LegacyAdapter:
        upsert_raw_vectors = VectorDBInterface.upsert_raw_vectors
        score_by_ids = VectorDBInterface.score_by_ids
        delete_collection = VectorDBInterface.delete_collection

        async def retrieve(self, collection_name, data_point_ids):
            return ["legacy"]

        async def delete_data_points(self, collection_name, data_point_ids):
            return "legacy"

    module = types.ModuleType("cognee_community_hybrid_adapter_falkor.falkor_adapter")
    module.FalkorDBAdapter = LegacyAdapter
    monkeypatch.setitem(sys.modules, module.__name__, module)
    compat.patch_falkor_adapter_vector_operations()
    original = LegacyAdapter.retrieve
    compat.patch_falkor_adapter_vector_operations()
    assert LegacyAdapter.retrieve is original

    adapter = LegacyAdapter()
    adapter.graph_name = "shared"
    adapter.driver = Mock()
    adapter.embedding_engine = SimpleNamespace(get_vector_size=lambda: 2, embed_text=AsyncMock())
    adapter.query = AsyncMock(return_value=SimpleNamespace(result_set=[]))
    return adapter


@pytest.mark.asyncio
async def test_raw_vectors_create_index_and_merge_tags_without_embedding(vector_adapter):
    adapter = vector_adapter
    uid = uuid4()
    points = [
        {"id": uid, "vector": [0, 1], "payload": {"text": "old", "belongs_to_set": ["a"]}},
        {"id": str(uid), "vector": [1, 0], "payload": {"text": "new", "belongs_to_set": ["b"]}},
    ]
    await adapter.upsert_raw_vectors("DatasetRoute_text", points)
    adapter.embedding_engine.embed_text.assert_not_awaited()
    adapter.driver.select_graph.assert_called_once_with("shared")
    adapter.driver.select_graph.return_value.create_node_vector_index.assert_called_once_with(
        "DatasetRoute", "text_vector", dim=2, similarity_function="cosine"
    )
    query, params = adapter.query.await_args.args
    assert "MERGE (n:DatasetRoute" in query and "n.text_vector = vecf32(row.vector)" in query
    assert "n.belongs_to_set" in query
    assert params["rows"] == [
        {
            "id": str(uid),
            "payload": {"id": str(uid), "text": "new"},
            "vector": [1.0, 0.0],
            "tags": ["a", "b"],
        }
    ]


@pytest.mark.asyncio
async def test_raw_vectors_validate_entire_batch_before_writing(vector_adapter):
    point = {"id": uuid4(), "vector": [1, 0], "payload": {"text": "valid"}}
    for bad in ({"vector": [0]}, {"vector": [0, float("nan")]}, {"payload": {"bad key": "x"}}):
        with pytest.raises(ValueError):
            await vector_adapter.upsert_raw_vectors(
                "DatasetRoute_text", [point, {**point, "id": uuid4(), **bad}]
            )
    vector_adapter.query.assert_not_awaited()
    vector_adapter.query.return_value.result_set = [[3]]
    with pytest.raises(ValueError, match="dimension"):
        await vector_adapter.upsert_raw_vectors("DatasetRoute_text", [point])
    vector_adapter.query.assert_awaited_once()
    vector_adapter.driver.select_graph.assert_not_called()


@pytest.mark.asyncio
async def test_score_by_ids_scopes_each_batch_and_keeps_raw_distances(vector_adapter, monkeypatch):
    monkeypatch.setattr(compat, "_SCORE_ID_BATCH_SIZE", 2)
    a, b, missing = uuid4(), uuid4(), uuid4()
    vector_adapter.query.side_effect = [
        SimpleNamespace(result_set=[[str(a), 0.25]]),
        SimpleNamespace(result_set=[[str(b), 1.5]]),
    ]
    assert await vector_adapter.score_by_ids("DatasetRoute_text", [], [1, 0]) == []
    scores = await vector_adapter.score_by_ids("DatasetRoute_text", [a, missing, str(a), b], [1, 0])
    assert [(r.id, r.score) for r in scores] == [(a, 0.25), (b, 1.5)]
    calls = vector_adapter.query.await_args_list
    assert [call.args[1]["ids"] for call in calls] == [[str(a), str(missing)], [str(b)]]
    for call in calls:
        query, params = call.args
        assert "MATCH (n:DatasetRoute) WHERE n.id IN $ids" in query
        assert "vec.cosineDistance(n.text_vector, vecf32($vector))" in query
        assert params["vector"] == [1, 0]


@pytest.mark.asyncio
async def test_standalone_reads_and_deletes_are_label_scoped(vector_adapter):
    uid = uuid4()
    vector_adapter.query.return_value.result_set = [[{"id": str(uid), "text_vector": [0, 1]}]]
    rows = await vector_adapter.retrieve("DatasetRoute_text", [uid], include_vector=True)
    assert rows[0].id == uid and rows[0].payload["vector"] == [0, 1]
    await vector_adapter.delete_data_points("DatasetRoute_text", [uid])
    for call in vector_adapter.query.await_args_list:
        assert "MATCH (n:DatasetRoute) WHERE n.id IN $ids" in call.args[0]
        assert call.args[1] == {"ids": [str(uid)]}
    assert await vector_adapter.retrieve("Entity_name", [uid]) == ["legacy"]
    assert await vector_adapter.delete_data_points("Entity_name", [uid]) == "legacy"


@pytest.mark.asyncio
async def test_delete_collection_preserves_graph_nodes_and_handles_missing_index(vector_adapter):
    graph = vector_adapter.driver.select_graph.return_value
    vector_adapter.query.return_value.result_set = [[2]]
    await vector_adapter.delete_collection("DatasetRoute_text")
    graph.drop_node_vector_index.assert_called_once_with("DatasetRoute", "text_vector")
    vector_adapter.query.assert_awaited_with("MATCH (n:DatasetRoute) DELETE n")
    vector_adapter.query.return_value.result_set = []
    await vector_adapter.delete_collection("DatasetRoute_text")
    graph.drop_node_vector_index.assert_called_once()
    await vector_adapter.delete_collection("Entity_name")
    assert "REMOVE n.name_vector" in vector_adapter.query.await_args.args[0]
    with pytest.raises(ValueError, match="collection"):
        await vector_adapter.delete_collection("Entity)_name")


@pytest.mark.asyncio
async def test_conflict_review_deletes_only_outgoing_value_and_citation_links(monkeypatch):
    from cognee.infrastructure.databases.graph.graph_db_interface import GraphDBInterface
    from cognee.tasks.memify.review_conflicts.write_conflicts import (
        _delete_value_and_citation_links,
    )

    class Adapter:
        delete_edge_triples = GraphDBInterface.delete_edge_triples

    module = types.ModuleType("cognee_community_hybrid_adapter_falkor.falkor_adapter")
    module.FalkorDBAdapter = Adapter
    monkeypatch.setitem(sys.modules, module.__name__, module)
    compat.patch_falkor_adapter_graph_data()
    adapter = Adapter()
    adapter.query = AsyncMock()
    await adapter.delete_edge_triples([])
    adapter.query.assert_not_awaited()
    adapter.get_neighborhood = AsyncMock(
        return_value=(
            [],
            [
                ("conflict", "v", "conflict_value", {}),
                ("conflict", "chunk", "conflict_cites", {}),
                ("conflict", "v", "conflict_subject", {}),
                ("v", "conflict", "conflict_value", {}),
                ("other", "chunk", "conflict_cites", {}),
            ],
        )
    )
    changes = [SimpleNamespace(conflict_id="conflict", dropped=False)]
    await _delete_value_and_citation_links(adapter, changes)

    adapter.query.assert_awaited_once()
    query, params = adapter.query.await_args.args
    assert "(s {id: e.src})-[r]->(t {id: e.dst})" in query
    assert "coalesce(r.relationship_name, type(r)) = e.rel" in query
    assert query.endswith("DELETE r")
    assert params["edges"] == [
        {"src": "conflict", "dst": "v", "rel": "conflict_value"},
        {"src": "conflict", "dst": "chunk", "rel": "conflict_cites"},
    ]
    adapter.query.side_effect = RuntimeError("failed to delete links")
    with pytest.raises(RuntimeError, match="failed to delete links"):
        await _delete_value_and_citation_links(adapter, changes)


def test_graph_patch_keeps_native_edge_deletion(monkeypatch):
    native_delete = AsyncMock()
    module = types.ModuleType("cognee_community_hybrid_adapter_falkor.falkor_adapter")
    module.FalkorDBAdapter = SimpleNamespace(delete_edge_triples=native_delete)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    compat.patch_falkor_adapter_graph_data()
    assert module.FalkorDBAdapter.delete_edge_triples is native_delete
