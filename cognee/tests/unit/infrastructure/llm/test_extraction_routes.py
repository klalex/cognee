"""Exercise the real native gateway up to the LiteLLM network boundary."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import BaseModel

from cognee.context_global_variables import current_pipeline_stage, llm_config
from cognee.infrastructure.llm.config import LLMConfig, get_llm_context_config
from cognee.infrastructure.llm.exceptions import LLMPaymentRequiredError
from cognee.infrastructure.llm.extraction import extract_content_graph, extract_summary
from cognee.infrastructure.llm.pipeline_stage import pipeline_stage
from cognee.infrastructure.llm.structured_output_framework.litellm_native import native_adapter
from cognee.tasks.memify.cross_connect_entities import _infer_relation
from cognee.tasks.memify.global_context_index.summarize import generate_bucket_summary
from cognee.tasks.memify.review_conflicts.build_review_prompt import ReviewPrompt
from cognee.tasks.memify.review_conflicts.review_entities import _ask_llm


class Graph(BaseModel):
    nodes: list[str]
    edges: list[str]


class Summary(BaseModel):
    summary: str


def _response(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


@pytest.fixture
def complete(monkeypatch):
    monkeypatch.setenv("LLM_EXTRACTION_MODEL", "openai/extract")
    monkeypatch.setenv("LLM_SUMMARIZATION_MODEL", "openai/summarize")
    monkeypatch.setenv("LLM_EXTRACTION_RETRY_MODEL", "openai/retry")
    monkeypatch.setenv("LLM_CONFLICT_MODEL", "openai/review")
    config = LLMConfig(
        llm_model="openai/base",
        llm_provider="openai",
        llm_api_key="test",
        llm_endpoint="https://proxy.invalid/v1",
    )
    token = llm_config.set(config)
    mock = AsyncMock()
    monkeypatch.setattr(native_adapter.litellm, "acompletion", mock)
    monkeypatch.setattr(native_adapter, "_supports_native_schema", lambda _: False)
    try:
        yield mock
    finally:
        llm_config.reset(token)


async def _extract(text):
    with pipeline_stage("extraction"):
        return await extract_content_graph(text, Graph, custom_prompt="Extract graph")


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [True, False])
async def test_bad_graph_retries_on_other_model_with_same_inputs(complete, monkeypatch, native):
    monkeypatch.setattr(native_adapter, "_supports_native_schema", lambda _: native)
    complete.side_effect = [_response("invalid"), _response('{"nodes":["A"],"edges":[]}')]
    assert (await _extract("A")).nodes == ["A"]
    first, second = [call.kwargs for call in complete.await_args_list]
    assert first["model"] == "openai/extract"
    assert first["num_retries"] == 0
    assert second["model"] == "openai/retry"
    assert first["messages"] == second["messages"]
    assert first["api_base"] == second["api_base"] == "https://proxy.invalid/v1"
    assert get_llm_context_config().llm_model == "openai/base"


@pytest.mark.asyncio
async def test_concurrent_model_routes_are_isolated(complete):
    calls = []

    async def respond(model, messages, **kwargs):
        await asyncio.sleep(0)
        stage = current_pipeline_stage.get()
        calls.append((stage, model))
        if stage == "conflict":
            return _response('{"reviewed":["n1"]}')
        if stage == "summarization":
            return _response('{"summary":"Example"}')
        if stage == "extraction" and messages[-1]["content"] == "retry me":
            raise TimeoutError("upstream timeout")
        return _response('{"nodes":[],"edges":[]}')

    complete.side_effect = respond

    async def summarize():
        with pipeline_stage("summarization"):
            return await extract_summary("Example", Summary)

    await asyncio.gather(
        _extract("ok"),
        _extract("retry me"),
        summarize(),
        _ask_llm(ReviewPrompt("facts", {}, {}, {}, {}), "Review"),
    )
    assert sorted(calls) == [
        ("conflict", "openai/review"),
        ("extraction", "openai/extract"),
        ("extraction", "openai/extract"),
        ("extraction_retry", "openai/retry"),
        ("summarization", "openai/summarize"),
    ]
    assert current_pipeline_stage.get() is None
    assert get_llm_context_config().llm_model == "openai/base"


@pytest.mark.asyncio
async def test_budget_exhaustion_is_terminal(complete):
    complete.side_effect = LLMPaymentRequiredError("budget exhausted")
    with pytest.raises(LLMPaymentRequiredError):
        await _extract("A")
    complete.assert_awaited_once()


@pytest.mark.asyncio
async def test_memify_uses_extraction_and_summary_models(complete):
    complete.side_effect = [
        _response('{"related":true,"relationship_name":"mentions","confidence":0.9}'),
        _response('{"summary":"Two test entities."}'),
    ]
    relation = await _infer_relation({"name": "A"}, {"name": "B"})
    assert relation.relationship_name == "mentions"
    assert (
        await generate_bucket_summary([SimpleNamespace(text="A mentions B")])
        == "Two test entities."
    )
    assert [call.kwargs["model"] for call in complete.await_args_list] == [
        "openai/extract",
        "openai/summarize",
    ]


@pytest.mark.asyncio
async def test_authentication_failure_is_terminal(complete):
    from litellm.exceptions import AuthenticationError

    complete.side_effect = AuthenticationError(
        message="invalid key", model="openai/extract", llm_provider="openai"
    )
    with pytest.raises(AuthenticationError):
        await _extract("A")
    complete.assert_awaited_once()


@pytest.mark.asyncio
async def test_unconfigured_extraction_keeps_existing_validation_retry(complete):
    token = llm_config.set(
        get_llm_context_config().model_copy(update={"llm_extraction_retry_model": ""})
    )
    try:
        complete.side_effect = [_response("invalid"), _response('{"nodes":[],"edges":[]}')]
        await _extract("A")
        assert [call.kwargs["model"] for call in complete.await_args_list] == [
            "openai/extract",
            "openai/extract",
        ]
    finally:
        llm_config.reset(token)


@pytest.mark.asyncio
async def test_native_fenced_graph_does_not_trigger_retry(complete, monkeypatch):
    monkeypatch.setattr(native_adapter, "_supports_native_schema", lambda _: True)
    complete.return_value = _response('```json\n{"nodes":["A"],"edges":[]}\n```')

    assert (await _extract("A")).nodes == ["A"]
    complete.assert_awaited_once()
    assert complete.await_args.kwargs["model"] == "openai/extract"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw, reason",
    [
        ("private-content", "first=json_invalid field=response"),
        ('{"nodes":["private-content"]}', "first=missing field=edges"),
        ('```json\n{"nodes":{"private-content":1},"edges":[]}\n```', "first=list_type field=nodes"),
    ],
)
async def test_retry_reports_only_validation_metadata(complete, monkeypatch, raw, reason):
    monkeypatch.setattr(native_adapter, "_supports_native_schema", lambda _: True)
    complete.side_effect = [_response(raw), _response('{"nodes":["A"],"edges":[]}')]

    with patch("cognee.infrastructure.llm.LLMGateway.logger") as log:
        assert (await _extract("sensitive-prompt")).nodes == ["A"]
    log.warning.assert_called_once()
    message, *args = log.warning.call_args.args
    warning = message % tuple(args)
    assert reason in warning
    assert "openai/extract" in warning and "openai/retry" in warning
    assert "private-content" not in str(log.mock_calls)
    assert "sensitive-prompt" not in str(log.mock_calls)
    assert any("retry succeeded" in str(call) for call in log.info.call_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [True, False])
async def test_extraction_sends_resolved_output_limit(complete, monkeypatch, native):
    monkeypatch.setattr(native_adapter, "_supports_native_schema", lambda _: native)
    complete.return_value = _response('{"nodes":["A"],"edges":[]}')
    token = llm_config.set(
        get_llm_context_config().model_copy(update={"llm_max_completion_tokens": 8192})
    )
    try:
        await _extract("A")
    finally:
        llm_config.reset(token)
    complete.assert_awaited_once()
    assert complete.await_args.kwargs["max_tokens"] == 8192
    assert "max_completion_tokens" not in complete.await_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["max_tokens", "max_completion_tokens"])
async def test_extraction_preserves_explicit_output_limit(complete, key):
    complete.return_value = _response('{"nodes":["A"],"edges":[]}')
    with pipeline_stage("extraction"):
        await extract_content_graph("A", Graph, custom_prompt="Extract graph", **{key: 512})
    sent = complete.await_args.kwargs
    assert {k: sent[k] for k in ("max_tokens", "max_completion_tokens") if k in sent} == {key: 512}


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [True, False])
async def test_truncated_graph_retries_without_logging_content(complete, monkeypatch, native):
    monkeypatch.setattr(native_adapter, "_supports_native_schema", lambda _: native)
    truncated = _response('{"nodes":["private-content')
    truncated.choices[0].finish_reason = "length"
    truncated.usage = SimpleNamespace(completion_tokens=4096)
    complete.side_effect = [truncated, _response('{"nodes":["A"],"edges":[]}')]
    with patch.object(native_adapter, "logger") as log:
        assert (await _extract("A")).nodes == ["A"]
    first, second = [call.kwargs for call in complete.await_args_list]
    assert first["model"] == "openai/extract"
    assert second["model"] == "openai/retry"
    assert "max_tokens" not in second
    assert "finish_reason=length" in str(log.info.call_args_list)
    assert "4096" in str(log.info.call_args_list)
    assert "private-content" not in str(log.mock_calls)
