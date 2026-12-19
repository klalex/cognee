"""Compatibility shims for the community Falkor hybrid adapter."""

from __future__ import annotations

import inspect
import json
import math
import re
from typing import Callable

# FalkorDatasetDatabaseHandler creates this reserved node to keep an empty
# graph addressable. It has no application UUID and is never part of the data.
_DATASET_MARKER_ID = "dataset_root"

_PROVENANCE_KWARGS_PATCHED = False
_FILTERED_GRAPH_DATA_PATCHED = False
_RETRIEVE_PATCHED = False
_HAS_COLLECTION_PATCHED = False


def patch_falkor_adapter_graph_data() -> None:
    """Read graph topology and delete directed links by their logical identities.

    The community adapter's edge writer permits empty properties, but its
    reader requires source_node_id/target_node_id. Existing graphs therefore
    need a reader fix, not just changes to future writes.
    """
    try:
        from cognee_community_hybrid_adapter_falkor.falkor_adapter import FalkorDBAdapter
    except ImportError:
        return

    from cognee.infrastructure.databases.graph.graph_db_interface import GraphDBInterface

    FalkorDBAdapter.get_graph_data = _get_graph_data
    if (
        getattr(FalkorDBAdapter, "delete_edge_triples", None)
        is GraphDBInterface.delete_edge_triples
    ):
        FalkorDBAdapter.delete_edge_triples = _delete_edge_triples


async def _delete_edge_triples(self, edges) -> None:
    """Remove exact directed links when conflict review replaces values and citations."""
    if not edges:
        return
    # The adapter sanitizes Cypher types, but stores the original name on
    # the edge. As in _get_graph_data, only older edges may lack that name.
    await self.query(
        "UNWIND $edges AS e "
        "MATCH (s {id: e.src})-[r]->(t {id: e.dst}) "
        "WHERE coalesce(r.relationship_name, type(r)) = e.rel "
        "DELETE r",
        {
            "edges": [
                {
                    "src": str(edge.source_id),
                    "dst": str(edge.target_id),
                    "rel": edge.relationship_name,
                }
                for edge in dict.fromkeys(edges)
            ]
        },
    )


async def _get_graph_data(self):
    result = await self.query("MATCH (n) RETURN n.id, properties(n)")
    nodes = [
        (row[0], row[1])
        for row in getattr(result, "result_set", result)
        if row[0] != _DATASET_MARKER_ID
    ]
    result = await self.query("MATCH (n)-[r]->(m) RETURN n.id, m.id, TYPE(r), properties(r)")
    edges = []
    for source_id, target_id, relationship_type, properties in getattr(
        result, "result_set", result
    ):
        if source_id == _DATASET_MARKER_ID or target_id == _DATASET_MARKER_ID:
            continue
        properties = dict(properties or {})
        # Stored names may differ from the sanitized Cypher relationship type.
        relationship_name = properties.get("relationship_name") or relationship_type
        # Do not propagate stale denormalized endpoints during a migration.
        properties.update(source_node_id=source_id, target_node_id=target_id)
        edges.append((source_id, target_id, relationship_name, properties))
    return nodes, edges


def patch_falkor_adapter_provenance_kwargs() -> None:
    """Accept GraphDBInterface provenance kwargs that older Falkor adapters reject.

    Cognee's graph interface stamps ``source_ref_key`` / ``pipeline_run_id`` on
    ``add_nodes`` / ``add_edges``. Community Falkor adapters published before that
    change raise ``TypeError`` on those keyword arguments. Accept and ignore them
    until the adapter is updated upstream.
    """
    global _PROVENANCE_KWARGS_PATCHED
    if _PROVENANCE_KWARGS_PATCHED:
        return

    try:
        from cognee_community_hybrid_adapter_falkor.falkor_adapter import FalkorDBAdapter
    except Exception:
        return

    for method_name in ("add_nodes", "add_edges"):
        original = getattr(FalkorDBAdapter, method_name, None)
        if original is None:
            continue

        try:
            signature = inspect.signature(original)
        except (TypeError, ValueError):
            continue

        if "source_ref_key" in signature.parameters:
            continue

        setattr(FalkorDBAdapter, method_name, _wrap_ignore_provenance_kwargs(original))

    _PROVENANCE_KWARGS_PATCHED = True


def _wrap_ignore_provenance_kwargs(original: Callable):
    async def wrapped(self, items, source_ref_key=None, pipeline_run_id=None):
        return await original(self, items)

    wrapped.__name__ = getattr(original, "__name__", "wrapped")
    wrapped.__doc__ = getattr(original, "__doc__", None)
    return wrapped


def patch_falkor_adapter_filtered_graph_data() -> None:
    """Accept ``include_edges`` on older community Falkor ``get_filtered_graph_data``.

    Cognee's GraphDBInterface added a keyword-only ``include_edges`` flag so
    callers can skip the edge query (e.g. conflict resolution only needs
    ``FactConflict`` nodes). Older community Falkor adapters reject that kwarg
    with ``TypeError``. Accept it here until the adapter catches up; when
    ``include_edges`` is False, drop the edge half of the result.
    """
    global _FILTERED_GRAPH_DATA_PATCHED
    if _FILTERED_GRAPH_DATA_PATCHED:
        return

    try:
        from cognee_community_hybrid_adapter_falkor.falkor_adapter import FalkorDBAdapter
    except Exception:
        return

    original = getattr(FalkorDBAdapter, "get_filtered_graph_data", None)
    if original is None:
        return

    try:
        signature = inspect.signature(original)
    except (TypeError, ValueError):
        return

    if "include_edges" in signature.parameters:
        _FILTERED_GRAPH_DATA_PATCHED = True
        return

    setattr(FalkorDBAdapter, "get_filtered_graph_data", _wrap_include_edges(original))
    _FILTERED_GRAPH_DATA_PATCHED = True


def patch_falkor_adapter_has_collection() -> None:
    """Treat a vector collection as present when its Falkor vector index exists.

    Newer Cognee asks ``existing_collections`` before a graph search and skips
    every name that ``has_collection`` rejects. The community adapter answers
    that with ``list_graphs()``, which is the graph name, not ``Entity_name``
    or ``DocumentChunk_text``. Every collection is skipped, triplet search
    finds nothing, and graph completion returns an empty ``search_result``.
    ``search()`` already decides the same question with ``has_vector_index``.
    """
    global _HAS_COLLECTION_PATCHED
    if _HAS_COLLECTION_PATCHED:
        return

    try:
        from cognee_community_hybrid_adapter_falkor.falkor_adapter import FalkorDBAdapter
    except Exception:
        return

    original = getattr(FalkorDBAdapter, "has_collection", None)
    if original is None:
        return

    setattr(FalkorDBAdapter, "has_collection", _wrap_has_collection(original))
    _HAS_COLLECTION_PATCHED = True


def _vector_index_parts(collection_name: str) -> tuple[str, str] | None:
    if "_" not in collection_name:
        return None
    label, _, attribute = collection_name.partition("_")
    if not label or not attribute:
        return None
    return label, f"{attribute}_vector"


def _wrap_has_collection(original: Callable):
    async def wrapped(self, collection_name: str) -> bool:
        if collection_name in _STANDALONE_COLLECTIONS:
            return (
                await _vector_index_width(self, *_checked_vector_parts(collection_name)) is not None
            )
        parts = _vector_index_parts(collection_name)
        checker = getattr(self, "has_vector_index", None)
        driver = getattr(self, "driver", None)
        graph_name = getattr(self, "graph_name", None)
        if parts and callable(checker) and driver is not None and graph_name:
            label, property_name = parts
            graph = driver.select_graph(graph_name)
            return bool(checker(graph, label, property_name))
        return await original(self, collection_name)

    wrapped.__name__ = getattr(original, "__name__", "wrapped")
    wrapped.__doc__ = getattr(original, "__doc__", None)
    return wrapped


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# These vector collections own their nodes. Other collections are fields on
# graph nodes and may share them with other indexes and relationships.
_STANDALONE_COLLECTIONS = {"DatasetRoute_text", "TruthCentroid_vector"}
_SCORE_ID_BATCH_SIZE = 1000


def patch_falkor_adapter_vector_operations() -> None:
    """Fill in optional VectorDBInterface stubs on the community adapter."""
    try:
        from cognee_community_hybrid_adapter_falkor.falkor_adapter import FalkorDBAdapter
    except ImportError:
        return

    from cognee.infrastructure.databases.vector.vector_db_interface import VectorDBInterface

    if FalkorDBAdapter.upsert_raw_vectors is VectorDBInterface.upsert_raw_vectors:
        FalkorDBAdapter.upsert_raw_vectors = _upsert_raw_vectors
        # The legacy methods ignore collection_name. A routing row reuses the
        # summary's UUID, so an ID-only lookup or delete is unsafe.
        FalkorDBAdapter.retrieve = _scope_standalone_rows(FalkorDBAdapter.retrieve)
        FalkorDBAdapter.delete_data_points = _scope_standalone_rows(
            FalkorDBAdapter.delete_data_points, delete=True
        )
    if FalkorDBAdapter.score_by_ids is VectorDBInterface.score_by_ids:
        FalkorDBAdapter.score_by_ids = _score_by_ids
    if FalkorDBAdapter.delete_collection is VectorDBInterface.delete_collection:
        FalkorDBAdapter.delete_collection = _delete_collection


def _checked_vector_parts(collection_name: str) -> tuple[str, str]:
    # The driver only parameterizes values, not Cypher identifiers.
    parts = _vector_index_parts(collection_name)
    if not parts or not all(_IDENTIFIER.fullmatch(part) for part in parts):
        raise ValueError(f"Invalid FalkorDB vector collection: {collection_name!r}")
    return parts


async def _vector_index_width(self, label: str, key: str) -> int | None:
    # graph.list_indices() uses GRAPH.RO_QUERY, which fails on a new graph.
    # The adapter's GRAPH.QUERY works even on the very first routing write.
    result = await self.query(
        "CALL db.indexes() YIELD label, properties, types, options "
        "WHERE label = $label AND $key IN properties AND 'VECTOR' IN types[$key] "
        "RETURN options[$key].dimension",
        {"label": label, "key": key},
    )
    return result.result_set[0][0] if result.result_set else None


async def _ensure_vector_index(self, label: str, key: str, width: int) -> None:
    from redis.exceptions import ResponseError

    stored = await _vector_index_width(self, label, key)
    if stored is None:
        graph = self.driver.select_graph(self.graph_name)
        try:
            graph.create_node_vector_index(label, key, dim=width, similarity_function="cosine")
            return
        except ResponseError as exc:
            # Another pipeline may have created the shared index concurrently.
            if "already indexed" not in str(exc):
                raise
            stored = await _vector_index_width(self, label, key)
            if stored is None:
                raise
    if stored != width:
        raise ValueError(f"FalkorDB index {label}.{key} has dimension {stored}, expected {width}")


def _scope_standalone_rows(original: Callable, *, delete: bool = False):
    async def wrapped(self, collection_name, data_point_ids, *args, **kwargs):
        if collection_name not in _STANDALONE_COLLECTIONS:
            return await original(self, collection_name, data_point_ids, *args, **kwargs)
        label, _ = _checked_vector_parts(collection_name)
        action = "DELETE n" if delete else "RETURN n"
        result = await self.query(
            f"MATCH (n:{label}) WHERE n.id IN $ids {action}",
            {"ids": [str(point_id) for point_id in data_point_ids]},
        )
        if delete:
            return result
        return _scored_retrieve_rows(
            result.result_set,
            collection_name=collection_name,
            include_vector=kwargs.get("include_vector", False),
        )

    return wrapped


async def _upsert_raw_vectors(self, collection_name: str, points: list[dict], payload_schema=None):
    """Copy precomputed embeddings without calling the embedding service."""
    from pydantic_core import to_jsonable_python

    from cognee.infrastructure.databases.vector.embeddings.vector_size import engine_vector_size
    from cognee.infrastructure.databases.vector.vector_db_interface import (
        validate_raw_vector_points,
    )

    if not points:
        return
    label, key = _checked_vector_parts(collection_name)
    width = await engine_vector_size(self.embedding_engine)
    validated = validate_raw_vector_points(points, width)
    rows = []
    for point_id, point in validated.items():
        payload = to_jsonable_python(point["payload"])
        if payload_schema is not None:
            payload = payload_schema.model_validate(payload).model_dump(mode="json")
        # The pinned driver interpolates map keys without quoting them.
        properties = {"id": point_id}
        for name, value in payload.items():
            if not _IDENTIFIER.fullmatch(name):
                raise ValueError(f"Invalid FalkorDB property: {name!r}")
            if name in {"id", "belongs_to_set"} or name.endswith("_vector") or value is None:
                continue
            properties[name] = json.dumps(value) if isinstance(value, dict) else value
        vector = [float(value) for value in point["vector"]]
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Raw vector must contain finite numbers")
        rows.append(
            {
                "id": point_id,
                "payload": properties,
                "tags": payload.get("belongs_to_set") or [],
                "vector": vector,
            }
        )

    await _ensure_vector_index(self, label, key, width)
    # Replace standalone payloads, but preserve graph fields outside the index.
    assignment = "=" if collection_name in _STANDALONE_COLLECTIONS else "+="
    await self.query(
        f"UNWIND $rows AS row MERGE (n:{label} {{id: row.id}}) "
        "WITH n, row, list.dedup(coalesce(n.belongs_to_set, []) + row.tags) AS tags "
        f"SET n {assignment} row.payload, n.belongs_to_set = tags, n.{key} = vecf32(row.vector)",
        {"rows": rows},
    )


async def _score_by_ids(self, collection_name: str, data_point_ids, query_vector):
    """Compute exact distances only for the IDs authorized by the caller."""
    from cognee.infrastructure.databases.vector.models.ScoredResult import ScoredResult

    label, key = _checked_vector_parts(collection_name)
    ids = list(dict.fromkeys(str(point_id) for point_id in data_point_ids))
    scores = []
    for start in range(0, len(ids), _SCORE_ID_BATCH_SIZE):
        rows = await self.query(
            f"MATCH (n:{label}) WHERE n.id IN $ids AND n.{key} IS NOT NULL "
            f"RETURN n.id, vec.cosineDistance(n.{key}, vecf32($vector))",
            {"ids": ids[start : start + _SCORE_ID_BATCH_SIZE], "vector": query_vector},
        )
        scores.extend(ScoredResult(id=point_id, score=score) for point_id, score in rows.result_set)
    return scores


async def _delete_collection(self, collection_name: str) -> None:
    """Drop only the requested vector index and its rows, never the graph."""
    label, key = _checked_vector_parts(collection_name)
    graph = self.driver.select_graph(self.graph_name)
    if await _vector_index_width(self, label, key) is not None:
        graph.drop_node_vector_index(label, key)
    if collection_name in _STANDALONE_COLLECTIONS:
        await self.query(f"MATCH (n:{label}) DELETE n")
    else:
        await self.query(f"MATCH (n:{label}) WHERE n.{key} IS NOT NULL REMOVE n.{key}")


def patch_falkor_adapter_retrieve() -> None:
    """Return vector lookup rows as scored results, not raw Falkor result rows.

    ``FalkorDBAdapter.retrieve`` hands back ``QueryResult.result_set``. Each
    row is a list whose first cell is the node, so ``row.id`` raises
    ``AttributeError: 'list' object has no attribute 'id'``. Cognify hits
    that in ``find_indexed_chunks`` after the indexing pass, and the remember
    run fails before entity extraction. Other vector adapters return
    ``ScoredResult``. Wrap the community method until it does too. Rows that
    already have ``id`` pass through, so a fixed adapter is left alone.
    """
    global _RETRIEVE_PATCHED
    if _RETRIEVE_PATCHED:
        return

    try:
        from cognee_community_hybrid_adapter_falkor.falkor_adapter import FalkorDBAdapter
    except Exception:
        return

    original = getattr(FalkorDBAdapter, "retrieve", None)
    if original is None:
        return

    setattr(FalkorDBAdapter, "retrieve", _wrap_retrieve(original))
    _RETRIEVE_PATCHED = True


def _node_properties(cell) -> dict:
    properties = getattr(cell, "properties", None)
    if isinstance(properties, dict):
        return dict(properties)
    if isinstance(cell, dict):
        return dict(cell)
    return {}


def _collection_vector_key(collection_name: str | None) -> str | None:
    if not collection_name or "_" not in collection_name:
        return None
    attribute = collection_name.partition("_")[2]
    return f"{attribute}_vector" if attribute else None


def _as_float_vector(value):
    if value is None:
        return None
    if isinstance(value, str):
        start, end = value.find("["), value.rfind("]")
        if start < 0 or end <= start:
            return None
        try:
            return [float(part) for part in value[start + 1 : end].split(",") if part.strip()]
        except ValueError:
            return None
    if hasattr(value, "tolist"):
        value = value.tolist()
    try:
        vector = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    return vector or None


def _take_stored_vector(payload: dict, collection_name: str | None) -> list[float] | None:
    """Move a Falkor ``*_vector`` property to the ``vector`` key other adapters use."""
    preferred = _collection_vector_key(collection_name)
    keys = [preferred] if preferred and preferred in payload else []
    keys.extend(key for key in payload if key.endswith("_vector") and key not in keys)
    vector = None
    for key in keys:
        vector = _as_float_vector(payload.get(key))
        if vector:
            break
    for key in list(payload):
        if key.endswith("_vector"):
            payload.pop(key, None)
    return vector


def _scored_retrieve_rows(rows, *, collection_name: str | None = None, include_vector: bool = False):
    from cognee.infrastructure.databases.vector.models.ScoredResult import ScoredResult
    from cognee.infrastructure.engine.utils.parse_id import parse_id

    if not rows:
        return []

    scored = []
    for row in rows:
        if not isinstance(row, (list, tuple)):
            if include_vector and isinstance(getattr(row, "payload", None), dict):
                if row.payload.get("vector") is None:
                    vector = _take_stored_vector(row.payload, collection_name)
                    if vector is not None:
                        row.payload["vector"] = vector
            scored.append(row)
            continue
        cell = row[0] if row else None
        payload = _node_properties(cell)
        node_id = payload.get("id")
        if node_id is None and cell is not None:
            node_id = getattr(cell, "id", None)
        if node_id is None:
            continue
        if include_vector:
            vector = _take_stored_vector(payload, collection_name)
            if vector is not None:
                payload["vector"] = vector
        scored.append(ScoredResult(id=parse_id(node_id), payload=payload, score=0))
    return scored


def _wrap_retrieve(original: Callable):
    try:
        accepts_include_vector = "include_vector" in inspect.signature(original).parameters
    except (TypeError, ValueError):
        accepts_include_vector = False

    async def wrapped(self, collection_name, data_point_ids, *args, include_vector=False, **kwargs):
        if accepts_include_vector:
            rows = await original(
                self,
                collection_name,
                data_point_ids,
                *args,
                include_vector=include_vector,
                **kwargs,
            )
        else:
            rows = await original(self, collection_name, data_point_ids, *args, **kwargs)
        return _scored_retrieve_rows(
            rows, collection_name=collection_name, include_vector=include_vector
        )

    wrapped.__name__ = getattr(original, "__name__", "wrapped")
    wrapped.__doc__ = getattr(original, "__doc__", None)
    return wrapped


def _wrap_include_edges(original: Callable):
    async def wrapped(self, attribute_filters, *, include_edges: bool = True):
        nodes, edges = await original(self, attribute_filters)
        if include_edges:
            return nodes, edges
        return nodes, []

    wrapped.__name__ = getattr(original, "__name__", "wrapped")
    wrapped.__doc__ = getattr(original, "__doc__", None)
    return wrapped
