"""One contract suite for both artifact stores (#326).

Each test runs on JsonlArtifactStore and SqliteArtifactStore (ids ``jsonl`` and
``sqlite``) and uses only the surface they share. Backend-specific behaviour (JSONL
line numbers and truncated-tail recovery, SQLite indexes and maintenance) stays in
test_artifacts.py and test_sqlite_artifacts.py.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

import llm_minder.artifacts as artifacts_module
from llm_minder import (
    ArtifactError,
    ArtifactFormatError,
    ArtifactIdentity,
    ArtifactIOError,
    ArtifactSerializationError,
    JsonlArtifactStore,
    LLMCallStrategy,
    LLMWorkItem,
    ProcessorConfig,
    ResumePolicy,
    SqliteArtifactStore,
    TokenUsage,
    WorkItemResult,
    process_prompts,
    process_stream,
)
from tests._crash_points import (
    Action,
    CancelOwnerTask,
    in_process_context,
    install_jsonl_during_close,
    install_sqlite_close_before_checkpoint,
    raise_once,
)
from tests.test_artifacts import _CountingStrategy, _identity, _records


@pytest.fixture(
    params=[
        pytest.param(JsonlArtifactStore, id="jsonl"),
        pytest.param(SqliteArtifactStore, id="sqlite"),
    ]
)
def store_type(request: pytest.FixtureRequest) -> Any:
    """The store class under test."""
    return request.param


@pytest.fixture
def suffix(store_type: Any) -> str:
    """The file suffix conventional for ``store_type``."""
    return ".jsonl" if store_type is JsonlArtifactStore else ".sqlite"


@pytest.mark.asyncio
async def test_inspection_restores_explicitly_persisted_context(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    path = tmp_path / f"stored-context{suffix}"
    await process_prompts(
        _CountingStrategy(),
        [("item", "prompt", {"tenant": "current", "values": [1, 2]})],
        artifact_store=store_type(path, identity=_identity(), include_context=True),
    )

    if store_type is JsonlArtifactStore:
        materialized = store_type.read_results(path)
    else:
        materialized = await store_type.read_results(path)
    assert materialized.results[0].context == {
        "tenant": "current",
        "values": [1, 2],
    }

    reader = store_type(path)
    try:
        streamed = [result async for result in reader.iter_results()]
    finally:
        await reader.close()
    assert streamed[0].context == {"tenant": "current", "values": [1, 2]}


@pytest.mark.asyncio
async def test_replay_uses_current_context_without_decoding_historical_context(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    path = tmp_path / f"replay-context{suffix}"
    await process_prompts(
        _CountingStrategy(),
        [
            ("dummy", "dummy", {"run": "historical"}),
            ("item", "prompt", {"run": "historical"}),
        ],
        artifact_store=store_type(
            path,
            identity=_identity(),
            include_context=True,
            context_in_identity=False,
        ),
    )

    decoder_calls: list[Any] = []

    def context_decoder(value: Any) -> Any:
        decoder_calls.append(value)
        raise AssertionError("historical context must not be decoded during replay")

    current_context = {"run": "current"}
    replay = _CountingStrategy()
    result = await process_prompts(
        replay,
        [("item", "prompt", current_context)],
        artifact_store=store_type(
            path,
            identity=_identity(),
            context_in_identity=False,
            context_decoder=context_decoder,
        ),
        resume=ResumePolicy.REUSE_SUCCESSES,
    )
    assert replay.calls == []
    assert decoder_calls == []
    assert result.results[0].context is current_context
    assert result.results[0].submission_index == 0


@pytest.mark.asyncio
async def test_inspection_applies_custom_context_decoder(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    class ContextPayload:
        def __init__(self, value: str) -> None:
            self.value = value

    def encoder(value: Any) -> Any:
        if isinstance(value, ContextPayload):
            return {"payload": value.value}
        return value

    decoded: list[Any] = []

    def decoder(value: Any) -> ContextPayload:
        decoded.append(value)
        return ContextPayload(value["payload"])

    path = tmp_path / f"custom-context{suffix}"
    await process_prompts(
        _CountingStrategy(),
        [("item", "prompt", ContextPayload("persisted"))],
        artifact_store=store_type(
            path,
            identity=_identity(),
            include_context=True,
            encoder=encoder,
        ),
    )

    if store_type is JsonlArtifactStore:
        materialized = store_type.read_results(path, context_decoder=decoder)
    else:
        materialized = await store_type.read_results(path, context_decoder=decoder)
    restored = materialized.results[0].context
    assert isinstance(restored, ContextPayload)
    assert restored.value == "persisted"

    reader = store_type(path, context_decoder=decoder)
    try:
        streamed = [result async for result in reader.iter_results()]
    finally:
        await reader.close()
    streamed_context = streamed[0].context
    assert isinstance(streamed_context, ContextPayload)
    assert streamed_context.value == "persisted"
    assert decoded == [{"payload": "persisted"}, {"payload": "persisted"}]


@pytest.mark.asyncio
async def test_inspection_does_not_decode_context_that_was_not_persisted(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    path = tmp_path / f"omitted-context{suffix}"
    await process_prompts(
        _CountingStrategy(),
        [
            ("omitted", "one", {"private": True}),
            ("none", "two", None),
        ],
        artifact_store=store_type(path, identity=_identity(), include_context=False),
    )

    decoder_calls: list[Any] = []

    def decoder(value: Any) -> Any:
        decoder_calls.append(value)
        return value

    if store_type is JsonlArtifactStore:
        materialized = store_type.read_results(path, context_decoder=decoder)
    else:
        materialized = await store_type.read_results(path, context_decoder=decoder)
    assert [result.context for result in materialized.results] == [None, None]
    assert decoder_calls == []


@pytest.mark.asyncio
async def test_original_none_context_does_not_invoke_decoder(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    path = tmp_path / f"none-context{suffix}"
    await process_prompts(
        _CountingStrategy(),
        [("none", "prompt", None)],
        artifact_store=store_type(path, identity=_identity(), include_context=True),
    )
    decoder_calls: list[Any] = []

    def decoder(value: Any) -> Any:
        decoder_calls.append(value)
        return value

    if store_type is JsonlArtifactStore:
        materialized = store_type.read_results(path, context_decoder=decoder)
    else:
        materialized = await store_type.read_results(path, context_decoder=decoder)
    assert materialized.results[0].context is None
    assert decoder_calls == []


@pytest.mark.asyncio
async def test_context_decoder_failure_uses_artifact_format_error(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    path = tmp_path / f"context-decoder-error{suffix}"
    await process_prompts(
        _CountingStrategy(),
        [("item", "prompt", {"stored": True})],
        artifact_store=store_type(path, identity=_identity(), include_context=True),
    )

    def fail_decoder(value: Any) -> Any:
        raise RuntimeError(f"cannot decode {value!r}")

    with pytest.raises(ArtifactFormatError, match="Stored context decoder failed"):
        if store_type is JsonlArtifactStore:
            store_type.read_results(path, context_decoder=fail_decoder)
        else:
            await store_type.read_results(path, context_decoder=fail_decoder)


@pytest.mark.asyncio
async def test_output_decoder_failure_uses_specific_artifact_format_error(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    path = tmp_path / f"output-decoder-error{suffix}"
    await process_prompts(
        _CountingStrategy(),
        [("item", "prompt")],
        artifact_store=store_type(path, identity=_identity()),
    )

    def fail_decoder(value: Any) -> Any:
        raise RuntimeError(f"cannot decode {value!r}")

    with pytest.raises(ArtifactFormatError, match="Stored output decoder failed"):
        if store_type is JsonlArtifactStore:
            store_type.read_results(path, output_decoder=fail_decoder)
        else:
            await store_type.read_results(path, output_decoder=fail_decoder)


@pytest.mark.parametrize("explicit", [False, True])
async def test_art2_inspect_then_run_registers_new_identity(tmp_path, store_type, explicit):
    class Named(_CountingStrategy):
        def __init__(self, name):
            super().__init__()
            self.model = type("Model", (), {"_model": name})()

    path = tmp_path / "identity.artifact"
    await process_prompts(Named("old"), ["a"], artifact_store=store_type(path))
    kwargs = {"identity": _identity(model="new")} if explicit else {}
    store = store_type(path, **kwargs)
    assert len([r async for r in store.iter_results()]) == 1
    strategy = Named("new")
    result = await process_prompts(
        strategy,
        ["a", "b"],
        artifact_store=store,
        resume=ResumePolicy.REUSE_SUCCESSES,
    )
    assert result.succeeded == 2
    # Both items run concurrently; only the set of executed prompts is stable.
    assert sorted(strategy.calls) == ["a", "b"]
    reader = store_type(path)
    try:
        assert len([r async for r in reader.iter_results()]) == 3
    finally:
        await reader.close()


@pytest.mark.parametrize("bad", [float("nan"), {1: "value"}, "bad\ud800text"])
@pytest.mark.parametrize("surface", ["batch", "stream"])
async def test_art4_invalid_output_is_local_and_cannot_replay(tmp_path, store_type, bad, surface):
    class Output(_CountingStrategy):
        async def execute(self, prompt, attempt, timeout, state=None):
            self.calls.append(prompt)
            return bad if prompt == "20" else prompt, {"total_tokens": 7}, None

    path = tmp_path / "invalid-output.artifact"
    strategy = Output()
    prompts = [(str(i), str(i)) for i in range(1, 22)]
    kwargs = {
        "artifact_store": store_type(path, identity=_identity()),
        "config": ProcessorConfig(max_workers=4),
    }
    if surface == "batch":
        results = (await process_prompts(strategy, prompts, **kwargs)).results
    else:
        results = [r async for r in process_stream(strategy, prompts, **kwargs)]
    assert sum(r.success for r in results) == 20
    failed = next(r for r in results if r.item_id == "20")
    assert not failed.success
    assert failed.output is bad
    assert failed.error_category == "artifact_serialization_error"
    assert "$." in failed.error
    assert failed.token_usage["total_tokens"] == 7
    reader = store_type(path)
    try:
        stored = [r async for r in reader.iter_results()]
    finally:
        await reader.close()
    assert len(stored) == 21
    stored_bad = next(r for r in stored if r.item_id == "20")
    assert not stored_bad.success
    assert stored_bad.output is None
    strategy.calls.clear()
    replay = await process_prompts(
        strategy,
        prompts,
        artifact_store=store_type(path, identity=_identity()),
        resume=ResumePolicy.REUSE_ALL,
    )
    assert replay.succeeded == 20
    assert strategy.calls == ["20"]


async def test_art3_surrogate_prompt_reports_prompt_path(tmp_path, store_type):
    strategy = _CountingStrategy()
    result = await process_prompts(
        strategy,
        ["\ud800"],
        artifact_store=store_type(tmp_path / "prompt", identity=_identity()),
    )
    failed = result.results[0]
    assert failed.error_category == "artifact_preparation_error"
    assert "$.prompt" in failed.error
    assert "Context fingerprinter failed" not in failed.error
    assert strategy.calls == []


async def test_art6_decoders_only_receive_present_successful_outputs(tmp_path, store_type):
    from pydantic import BaseModel

    class Payload(BaseModel):
        value: int

    path = tmp_path / "decode.artifact"
    strategy = _CountingStrategy()
    store = store_type(path, identity=_identity())
    for name, success, output in [
        ("ok", True, {"value": 1}),
        ("failed", False, None),
        ("empty", True, None),
        ("failed-output", False, {"bad": 1}),
    ]:
        item = LLMWorkItem(name, strategy, name)
        key = await store.prepare_item(item)
        await store.append(item, key, WorkItemResult(name, success, output=output))
    await store.close()
    decoded = []

    def decode(value):
        decoded.append(value)
        return Payload.model_validate(value)

    kwargs = {"output_decoder": decode}
    if store_type is JsonlArtifactStore:
        read = store_type.read_results(path, **kwargs)
    else:
        read = await store_type.read_results(path, **kwargs)
    assert len(read.results) == 4
    reader = store_type(path, **kwargs)
    try:
        assert len([r async for r in reader.iter_results()]) == 4
    finally:
        await reader.close()
    result = await process_prompts(
        strategy,
        [(name, name) for name in ["ok", "failed", "empty", "failed-output"]],
        artifact_store=store_type(path, identity=_identity(), **kwargs),
        resume=ResumePolicy.REUSE_ALL,
    )
    assert all(r.replayed_from_artifact for r in result.results)
    assert decoded == [{"value": 1}] * 3
    assert strategy.calls == []


@pytest.mark.parametrize("mode", ["error", "metadata", "cost"])
async def test_art3_surrogate_diagnostics_and_bad_metadata_are_isolated(tmp_path, store_type, mode):
    from llm_minder.core import RetryConfig

    class Output(_CountingStrategy):
        async def execute(self, prompt, attempt, timeout, state=None):
            if prompt == "bad" and mode == "error":
                raise RuntimeError("provider said \ud800")
            return (
                prompt,
                {"total_tokens": 7},
                {"note": "\udc80"} if prompt == "bad" and mode == "metadata" else None,
            )

    def cost(result):
        if result.item_id == "bad":
            raise ValueError("cost hook failed")
        return 1.0

    path = tmp_path / "surrogates"
    result = await process_prompts(
        Output(),
        [("bad", "bad"), ("good", "good")],
        config=ProcessorConfig(max_workers=2, retry=RetryConfig(max_attempts=1)),
        artifact_store=store_type(
            path, identity=_identity(), cost_calculator=cost if mode == "cost" else None
        ),
    )
    assert result.succeeded == 1
    bad = next(r for r in result.results if r.item_id == "bad")
    if mode == "error":
        assert bad.error_category != "artifact_serialization_error"
        assert "\ud800" in bad.error
    else:
        assert bad.error_category == "artifact_serialization_error"
        assert bad.output == "bad"
    reader = store_type(path)
    try:
        records = [r async for r in reader.iter_results()]
    finally:
        await reader.close()
    assert len(records) == 2
    if mode == "error":
        stored_bad = next(r for r in records if r.item_id == "bad")
        assert "\\ud800" in stored_bad.error
        stored_bad.error.encode("utf-8")


@pytest.mark.parametrize(
    "category",
    [
        "batch_aborted",
        "batch_deadline_exceeded",
        "batch_budget_exceeded",
        "framework_total_item_timeout",
    ],
)
async def test_art4_guardrail_fallback_preserves_category(tmp_path, store_type, category):
    from llm_minder import ParallelBatchProcessor

    path = tmp_path / "audit"
    async with ParallelBatchProcessor(
        artifact_store=store_type(path, identity=_identity())
    ) as processor:

        async def terminal(prepared, worker_id):
            return WorkItemResult(
                prepared.effective_item.item_id,
                False,
                error="stopped",
                error_category=category,
                metadata={"bad": float("nan")},
            )

        processor._executor.execute_prepared = terminal
        await processor.add_work(LLMWorkItem("x", _CountingStrategy(), "x"))
        result = await processor.process_all()
    assert result.results[0].error_category == category
    reader = store_type(path)
    try:
        records = [r async for r in reader.iter_results()]
    finally:
        await reader.close()
    assert records[0].error_category == category
    assert records[0].metadata is None
    strategy = _CountingStrategy()
    await process_prompts(
        strategy,
        [("x", "x")],
        artifact_store=store_type(path, identity=_identity()),
        resume=ResumePolicy.REUSE_ALL,
    )
    assert strategy.calls == ["x"]


async def test_art4_unprepared_key_is_not_a_recoverable_record_error(tmp_path, store_type):
    from llm_minder import ArtifactSerializationError
    from llm_minder.artifacts import _RecordSerializationError

    store = store_type(tmp_path / "unprepared", identity=_identity())
    try:
        with pytest.raises(ArtifactSerializationError) as caught:
            await store.append(
                LLMWorkItem("x", _CountingStrategy(), "x"),
                object(),
                WorkItemResult("x", True, output="x"),
            )
        assert not isinstance(caught.value, _RecordSerializationError)
    finally:
        await store.close()


async def test_art4_custom_store_without_private_fallback_stays_fatal(tmp_path, store_type):
    from llm_minder.artifacts import _RecordSerializationError

    backing = store_type(tmp_path / "custom", identity=_identity())

    class Custom:
        async def prepare_item(self, item):
            return await backing.prepare_item(item)

        async def lookup(self, item, key, policy):
            return None

        async def append(self, item, key, result):
            raise _RecordSerializationError("custom failure")

        async def close(self):
            await backing.close()

    with pytest.raises(_RecordSerializationError, match="custom failure"):
        await process_prompts(_CountingStrategy(), ["x"], artifact_store=Custom())


@pytest.mark.parametrize(
    "category",
    [
        None,
        "batch_aborted",
        "batch_deadline_exceeded",
        "batch_budget_exceeded",
        "framework_total_item_timeout",
    ],
)
async def test_art4_fallback_io_keeps_existing_fatal_vs_best_effort_policy(
    tmp_path, store_type, category
):
    from llm_minder import ParallelBatchProcessor

    store = store_type(tmp_path / "fallback-io", identity=_identity())

    async def fail_fallback(*args):
        raise ArtifactIOError("fallback disk failure")

    store._append_serialization_failure = fail_fallback
    processor = ParallelBatchProcessor(artifact_store=store)

    async def terminal(prepared, worker_id):
        return WorkItemResult("x", category is None, output=float("nan"), error_category=category)

    processor._executor.execute_prepared = terminal
    await processor.add_work(LLMWorkItem("x", _CountingStrategy(), "x"))
    try:
        if category in {"batch_aborted", "batch_deadline_exceeded", "batch_budget_exceeded"}:
            result = await processor.process_all()
            assert result.results[0].error_category == category
        else:
            with pytest.raises(ArtifactIOError, match="fallback disk failure"):
                await processor.process_all()
    finally:
        await processor.cleanup()


async def test_art4_fail_fast_runs_after_failure_checkpoint(tmp_path, store_type):
    from llm_minder import GuardrailConfig

    class Output(_CountingStrategy):
        async def execute(self, prompt, attempt, timeout, state=None):
            self.calls.append(prompt)
            return float("nan"), {}, None

    path = tmp_path / "abort"
    strategy = Output()
    result = await process_prompts(
        strategy,
        [("a", "a"), ("b", "b")],
        artifact_store=store_type(path, identity=_identity()),
        config=ProcessorConfig(
            max_workers=1,
            guardrails=GuardrailConfig(abort_on_error_categories={"artifact_serialization_error"}),
        ),
    )
    assert result.failed == 2
    assert strategy.calls == ["a"]
    assert result.termination.triggering_item_id == "a"
    reader = store_type(path)
    try:
        records = [r async for r in reader.iter_results()]
    finally:
        await reader.close()
    assert (
        next(r for r in records if r.item_id == "a").error_category
        == "artifact_serialization_error"
    )


@pytest.mark.parametrize("channel", ["context", "item_id"])
async def test_art3_surrogate_input_has_accurate_path(tmp_path, store_type, channel):
    prompt = ("x", "x", "\ud800") if channel == "context" else ("\ud800", "x")
    result = await process_prompts(
        _CountingStrategy(),
        [prompt],
        artifact_store=store_type(tmp_path / "input", identity=_identity()),
    )
    assert result.failed == 1
    assert f"$.{channel}" in result.results[0].error
    assert "Context fingerprinter failed" not in result.results[0].error


@pytest.mark.parametrize("consumer", ["read", "iter"])
async def test_art8_decode_error_sequence_messages_are_one_based(tmp_path, store_type, consumer):
    path = tmp_path / "sequence"
    await process_prompts(
        _CountingStrategy(), ["x"], artifact_store=store_type(path, identity=_identity())
    )

    def decoder(value):
        raise ValueError("cannot decode")

    with pytest.raises(ArtifactFormatError, match="sequence 1 .*item"):
        if consumer == "read":
            if store_type is JsonlArtifactStore:
                store_type.read_results(path, output_decoder=decoder)
            else:
                await store_type.read_results(path, output_decoder=decoder)
        else:
            reader = store_type(path, output_decoder=decoder)
            try:
                _ = [r async for r in reader.iter_results()]
            finally:
                await reader.close()
    if store_type is JsonlArtifactStore:
        assert _records(path)[1]["record_sequence"] == 0


async def test_art3_manifest_metadata_is_validated_before_open(tmp_path, store_type):
    from llm_minder import ArtifactSerializationError

    path = tmp_path / "manifest"
    with pytest.raises(ArtifactSerializationError, match="user_metadata"):
        store_type(path, identity=_identity(), user_metadata={"bad": "\ud800"})
    assert not path.exists()


@pytest.mark.asyncio
async def test_append_without_resolved_identity_raises_artifact_error(tmp_path, store_type):
    # Reopening an existing artifact without an identity and appending an item
    # this store never prepared reports the missing identity on both stores. The
    # JSONL store used to wrap it as a "Cost calculator failed" serialization error.
    from llm_minder._internal.artifact_codec import fingerprint_work_item

    path = tmp_path / ("a.jsonl" if store_type is JsonlArtifactStore else "a.sqlite")
    item = LLMWorkItem(item_id="x", strategy=_CountingStrategy(), prompt="p")
    await process_prompts(
        _CountingStrategy(), ["old"], artifact_store=store_type(path, identity=_identity())
    )
    store = store_type(path)
    prepared = fingerprint_work_item(
        item, context_in_identity=True, encoder=None, context_fingerprinter=None
    )
    try:
        with pytest.raises(ArtifactError, match="Artifact identity is not resolved yet") as info:
            await store.append(item, prepared, WorkItemResult(item_id="x", success=True))
        assert not isinstance(info.value, ArtifactSerializationError)
    finally:
        await store.close()


# --- Gaps found by the #326 audit: behaviour asserted on only one backend before. ---


async def _read(store_type: Any, path: Path, **kwargs: Any) -> Any:
    """``read_results`` is sync on JSONL and async on SQLite."""
    result = store_type.read_results(path, **kwargs)
    return await result if inspect.isawaitable(result) else result


def _corrupt_newest_schema_version(store_type: Any, path: Path, value: Any) -> None:
    """Give the newest item record an unsupported schema version (backend-specific)."""
    if store_type is JsonlArtifactStore:
        lines = path.read_text(encoding="utf-8").splitlines()
        record = json.loads(lines[-1])
        record["artifact_schema_version"] = value
        lines[-1] = json.dumps(record)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "UPDATE item_records SET logical_schema_version = ? "
            "WHERE record_sequence = (SELECT MAX(record_sequence) FROM item_records)",
            (value,),
        )


@pytest.mark.parametrize(
    "identity_change",
    [
        {"provider": "other-provider"},
        {"prompt_version": "prompt-v2"},
        {"parser_version": "parser-v2"},
        {"application_version": "app-v2"},
    ],
)
async def test_changed_identity_field_is_not_reused(
    tmp_path: Path, store_type: Any, suffix: str, identity_change: dict[str, str]
) -> None:
    path = tmp_path / f"identity{suffix}"
    await process_prompts(
        _CountingStrategy(), [("x", "one")], artifact_store=store_type(path, identity=_identity())
    )
    strategy = _CountingStrategy()
    await process_prompts(
        strategy,
        [("x", "one")],
        artifact_store=store_type(path, identity=_identity(**identity_change)),
        resume=ResumePolicy.REUSE_SUCCESSES,
    )
    assert strategy.calls == ["one"]


async def test_sensitive_values_change_the_hash_but_are_not_persisted(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    path = tmp_path / f"secret{suffix}"
    await process_prompts(
        _CountingStrategy(),
        [("item", "prompt", {"api_key": "context-old"})],
        artifact_store=store_type(path, identity=_identity()),
    )
    replay = _CountingStrategy()
    result = await process_prompts(
        replay,
        [("item", "prompt", {"api_key": "context-new"})],
        artifact_store=store_type(path, identity=_identity()),
        resume=ResumePolicy.REUSE_SUCCESSES,
    )
    assert replay.calls == ["prompt"]
    assert not result.results[0].replayed_from_artifact

    identity_path = tmp_path / f"identity-secret{suffix}"
    for secret in ("old-secret", "new-secret"):
        identity = ArtifactIdentity(provider="test", model="model", extra={"api_key": secret})
        strategy = _CountingStrategy()
        await process_prompts(
            strategy,
            [("item", "prompt")],
            artifact_store=store_type(identity_path, identity=identity),
            resume=ResumePolicy.REUSE_SUCCESSES,
        )
        assert strategy.calls == ["prompt"]

    for artifact in (path, identity_path):
        stored = b"".join(p.read_bytes() for p in artifact.parent.glob(f"{artifact.name}*"))
        for secret in (b"context-old", b"context-new", b"old-secret", b"new-secret"):
            assert secret not in stored


async def test_concurrent_workers_persist_each_item_exactly_once(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    path = tmp_path / f"concurrent{suffix}"
    result = await process_prompts(
        _CountingStrategy(delay=0.001),
        [(str(index), f"p{index}") for index in range(40)],
        config=ProcessorConfig(max_workers=10),
        artifact_store=store_type(path, identity=_identity()),
    )
    assert result.total_items == 40
    stored = await _read(store_type, path)
    assert sorted(r.item_id for r in stored.results) == sorted(str(i) for i in range(40))


async def test_failures_are_persisted_without_a_traceback(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    path = tmp_path / f"failures{suffix}"
    await process_prompts(
        _CountingStrategy(failures={"bad"}),
        [("ok", "good"), ("failed", "bad")],
        artifact_store=store_type(path, identity=_identity()),
    )
    successes = await _read(store_type, path, successes_only=True)
    assert [r.item_id for r in successes.results] == ["ok"]
    failed = [r for r in (await _read(store_type, path)).results if r.item_id == "failed"]
    assert failed[0].error and "traceback" not in failed[0].error.lower()
    assert b"traceback" not in path.read_bytes().lower()


async def test_interrupted_stream_resumes_only_unfinished_items(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    path = tmp_path / f"interrupted{suffix}"
    items = [(str(index), f"p{index}") for index in range(6)]
    stream = process_stream(
        _CountingStrategy(delay=0.005),
        items,
        config=ProcessorConfig(max_workers=1, max_queue_size=1),
        artifact_store=store_type(path, identity=_identity()),
    )
    async for _ in stream:
        break
    await stream.aclose()

    completed = len((await _read(store_type, path)).results)
    assert 1 <= completed < 6
    second = _CountingStrategy()
    result = await process_prompts(
        second,
        items,
        artifact_store=store_type(path, identity=_identity()),
        resume=ResumePolicy.REUSE_SUCCESSES,
    )
    assert result.total_items == 6
    assert len(second.calls) == 6 - completed


async def test_items_with_and_without_context_both_replay(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    path = tmp_path / f"null-context{suffix}"
    entries: list[Any] = [("none", "a"), ("context", "b", {"v": 1})]
    await process_prompts(
        _CountingStrategy(), entries, artifact_store=store_type(path, identity=_identity())
    )
    replay = _CountingStrategy()
    result = await process_prompts(
        replay,
        entries,
        artifact_store=store_type(path, identity=_identity()),
        resume=ResumePolicy.REUSE_SUCCESSES,
    )
    assert replay.calls == []
    assert all(r.replayed_from_artifact for r in result.results)


@pytest.mark.parametrize("policy", [ResumePolicy.REUSE_SUCCESSES, ResumePolicy.REUSE_ALL])
async def test_newest_unsupported_record_is_not_hidden_by_an_older_one(
    tmp_path: Path, store_type: Any, suffix: str, policy: ResumePolicy
) -> None:
    path = tmp_path / f"newest-unsupported{suffix}"

    class _Fixed(_CountingStrategy):
        def __init__(self, output: str) -> None:
            super().__init__()
            self.output = output

        async def execute(self, *args: Any, **kwargs: Any) -> Any:
            _, usage, metadata = await super().execute(*args, **kwargs)
            return self.output, usage, metadata

    # Same item and prompt twice, so the older record is a compatible fallback.
    for output in ("older", "newer"):
        await process_prompts(
            _Fixed(output),
            [("id", "p")],
            artifact_store=store_type(path, identity=_identity()),
        )
    item = LLMWorkItem(item_id="id", strategy=_CountingStrategy(), prompt="p")
    store = store_type(path, identity=_identity())
    try:
        replayed = await store.lookup(item, await store.prepare_item(item), policy)
        assert replayed is not None and replayed.output == "newer"
    finally:
        await store.close()

    _corrupt_newest_schema_version(store_type, path, 2)
    store = store_type(path, identity=_identity())
    try:
        # JSONL validates the whole file in prepare_item; SQLite reads the row in lookup.
        with pytest.raises(ArtifactFormatError, match="future artifact schema version 2"):
            key = await store.prepare_item(item)
            await store.lookup(item, key, policy)
    finally:
        await store.close()


async def _store_with_one_item(store_type: Any, path: Path) -> tuple[Any, Any, Any]:
    await process_prompts(
        _CountingStrategy(), [("id", "p")], artifact_store=store_type(path, identity=_identity())
    )
    store = store_type(path, identity=_identity())
    item = LLMWorkItem(item_id="id", strategy=_CountingStrategy(), prompt="p")
    key = await store.prepare_item(item)
    return store, item, key


async def test_close_is_idempotent(tmp_path: Path, store_type: Any, suffix: str) -> None:
    store, item, key = await _store_with_one_item(store_type, tmp_path / f"close{suffix}")
    assert await store.lookup(item, key, ResumePolicy.REUSE_ALL) is not None
    await store.close()
    await store.close()


async def test_operations_after_close_raise_closed(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    store, item, key = await _store_with_one_item(store_type, tmp_path / f"closed{suffix}")
    result = WorkItemResult(item_id="id", success=True, output="P")
    await store.close()
    with pytest.raises(ArtifactIOError, match="closed"):
        await store.prepare_item(item)
    with pytest.raises(ArtifactIOError, match="closed"):
        await store.lookup(item, key, ResumePolicy.REUSE_ALL)
    with pytest.raises(ArtifactIOError, match="closed"):
        await store.append(item, key, result)


async def test_iter_results_after_close_raises_closed(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    store, _item, _key = await _store_with_one_item(store_type, tmp_path / f"iter-closed{suffix}")
    await store.close()
    with pytest.raises(ArtifactIOError, match="closed"):
        [r async for r in store.iter_results()]


async def test_running_iterator_raises_closed_at_next_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, store_type: Any, suffix: str
) -> None:
    # #353: the check is per page, so use one-record pages on both stores.
    path = tmp_path / f"iter-mid-close{suffix}"
    prompts = [(f"id{i}", f"p{i}") for i in range(3)]
    await process_prompts(
        _CountingStrategy(), prompts, artifact_store=store_type(path, identity=_identity())
    )
    if store_type is JsonlArtifactStore:
        monkeypatch.setattr(artifacts_module, "_JSONL_ITER_PAGE_SIZE", 1)
        store = store_type(path, identity=_identity())
    else:
        store = store_type(path, identity=_identity(), read_batch_size=1)
    iterator = store.iter_results()
    await anext(iterator)
    await store.close()
    with pytest.raises(ArtifactIOError, match="closed"):
        await anext(iterator)


async def test_iter_results_successes_only_filters_failures(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    path = tmp_path / f"iter-filter{suffix}"
    await process_prompts(
        _CountingStrategy(failures={"bad"}),
        [("ok", "good"), ("failed", "bad")],
        artifact_store=store_type(path, identity=_identity()),
    )
    store = store_type(path, identity=_identity())
    try:
        assert [r.item_id async for r in store.iter_results(successes_only=True)] == ["ok"]
        assert sorted([r.item_id async for r in store.iter_results()]) == ["failed", "ok"]
    finally:
        await store.close()


async def test_directory_path_is_rejected(tmp_path: Path, store_type: Any) -> None:
    directory = tmp_path / "dir"
    directory.mkdir()
    store = store_type(directory, identity=_identity())
    item = LLMWorkItem(item_id="id", strategy=_CountingStrategy(), prompt="p")
    try:
        # The wording differs (JSONL: "Is a directory"; SQLite: "is a directory").
        with pytest.raises(ArtifactIOError, match="(?i)directory"):
            await store.prepare_item(item)
    finally:
        await store.close()


async def test_zero_length_file_starts_a_new_artifact(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    path = tmp_path / f"empty{suffix}"
    path.touch()
    result = await process_prompts(
        _CountingStrategy(), [("id", "p")], artifact_store=store_type(path, identity=_identity())
    )
    assert result.succeeded == 1
    assert [r.item_id for r in (await _read(store_type, path)).results] == ["id"]


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs enforced POSIX modes")
async def test_read_results_needs_no_write_permission(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    directory = tmp_path / "readonly"
    directory.mkdir()
    path = directory / f"artifact{suffix}"
    await process_prompts(
        _CountingStrategy(), [("id", "p")], artifact_store=store_type(path, identity=_identity())
    )
    path.chmod(0o444)
    directory.chmod(0o555)
    try:
        assert [r.item_id for r in (await _read(store_type, path)).results] == ["id"]
    finally:
        directory.chmod(0o755)
        path.chmod(0o644)


# ── Structured message prompts (#315) ────────────────────────────────────────


class _MessagesStrategy(_CountingStrategy):
    """_CountingStrategy that also accepts message lists."""

    def __init__(self) -> None:
        super().__init__()
        self.message_calls: list[Any] = []

    async def execute_messages(
        self, messages: Any, attempt: int, timeout: float, state: Any = None
    ) -> tuple[str, Any, None]:
        self.message_calls.append(messages)
        text = messages[-1]["content"]
        return f"msgs:{text}", {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}, None


_STRUCTURED = [
    {"role": "system", "content": "Be terse."},
    {"role": "user", "content": [{"type": "text", "text": "x", "cache_control": {"t": "e"}}]},
]


def _stored_raw_inputs(store_type: Any, path: Path) -> dict[str, Any]:
    """item_id -> what the store persisted as the raw input."""
    if store_type is JsonlArtifactStore:
        return {
            r["item_id"]: {k: r[k] for k in ("raw_prompt", "raw_messages") if k in r}
            for r in _records(path)
            if r.get("record_type") == "item"
        }
    with closing(sqlite3.connect(path)) as connection:
        rows = connection.execute("SELECT item_id, raw_prompt_json FROM item_records").fetchall()
    return {item_id: None if raw is None else json.loads(raw) for item_id, raw in rows}


@pytest.mark.asyncio
async def test_messages_round_trip_raw_input_and_replay(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    path = tmp_path / f"messages{suffix}"
    entries: list[Any] = [("text", "x"), ("structured", _STRUCTURED)]
    first = _MessagesStrategy()
    batch = await process_prompts(
        first,
        entries,
        artifact_store=store_type(path, identity=_identity(), include_prompt=True),
    )
    assert all(r.success for r in batch.results)
    assert first.calls == ["x"] and first.message_calls == [_STRUCTURED]

    stored = _stored_raw_inputs(store_type, path)
    if store_type is JsonlArtifactStore:
        # raw_prompt stays on every item record (null for messages items, as for
        # private records); raw_messages appears only on messages items.
        assert stored == {
            "text": {"raw_prompt": "x"},
            "structured": {"raw_prompt": None, "raw_messages": _STRUCTURED},
        }
    else:
        # No schema change: the existing column holds a JSON string or a JSON array.
        assert stored == {"text": "x", "structured": _STRUCTURED}

    # Both forms load in inspection.
    if store_type is JsonlArtifactStore:
        inspected = store_type.read_results(path)
    else:
        inspected = await store_type.read_results(path)
    assert sorted(r.item_id for r in inspected.results) == ["structured", "text"]

    replay = _MessagesStrategy()
    resumed = await process_prompts(
        replay,
        entries,
        artifact_store=store_type(path, identity=_identity(), include_prompt=True),
        resume=ResumePolicy.REUSE_SUCCESSES,
    )
    assert replay.calls == [] and replay.message_calls == []
    assert all(r.success for r in resumed.results)


@pytest.mark.asyncio
async def test_messages_are_not_stored_without_include_prompt(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    path = tmp_path / f"private{suffix}"
    await process_prompts(
        _MessagesStrategy(),
        [("structured", _STRUCTURED)],
        artifact_store=store_type(path, identity=_identity()),
    )
    stored = _stored_raw_inputs(store_type, path)
    if store_type is JsonlArtifactStore:
        assert stored == {"structured": {"raw_prompt": None, "raw_messages": None}}
    else:
        assert stored == {"structured": None}


_ONE_MESSAGE = [{"role": "user", "content": "hi"}]
_CANONICAL = json.dumps(_ONE_MESSAGE, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "crafted",
    [_CANONICAL, "llm-minder:messages:v1\0" + _CANONICAL],
    ids=["canonical-json", "digest-preimage"],
)
@pytest.mark.parametrize("messages_first", [False, True], ids=["string-first", "messages-first"])
async def test_crafted_strings_never_replay_against_messages(
    tmp_path: Path, store_type: Any, suffix: str, crafted: str, messages_first: bool
) -> None:
    """No string, even one equal to a messages item's digest preimage, shares its key."""
    path = tmp_path / f"crafted{suffix}"
    first, second = (_ONE_MESSAGE, crafted) if messages_first else (crafted, _ONE_MESSAGE)
    await process_prompts(
        _MessagesStrategy(), [("x", first)], artifact_store=store_type(path, identity=_identity())
    )
    resumed = _MessagesStrategy()
    batch = await process_prompts(
        resumed,
        [("x", second)],
        artifact_store=store_type(path, identity=_identity()),
        resume=ResumePolicy.REUSE_ALL,
    )
    assert batch.results[0].replayed_from_artifact is False
    assert len(resumed.calls) + len(resumed.message_calls) == 1


@pytest.mark.asyncio
async def test_string_and_messages_items_never_replay_against_each_other(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    path = tmp_path / f"cross{suffix}"
    # Same item ids, same visible text: a string item, and a one-message item.
    await process_prompts(
        _MessagesStrategy(),
        [("a", "x"), ("b", [{"role": "user", "content": "x"}])],
        artifact_store=store_type(path, identity=_identity()),
    )

    swapped = _MessagesStrategy()
    await process_prompts(
        swapped,
        [("a", [{"role": "user", "content": "x"}]), ("b", "x")],
        artifact_store=store_type(path, identity=_identity()),
        resume=ResumePolicy.REUSE_ALL,
    )
    # Neither replays: both are re-executed against the provider.
    assert swapped.calls == ["x"]
    assert swapped.message_calls == [[{"role": "user", "content": "x"}]]

    # A changed message (here, only cache_control) is a different input too.
    changed = _MessagesStrategy()
    await process_prompts(
        changed,
        [("a", [{"role": "user", "content": [{"type": "text", "text": "x"}]}])],
        artifact_store=store_type(path, identity=_identity()),
        resume=ResumePolicy.REUSE_ALL,
    )
    assert len(changed.message_calls) == 1


# --- #351: the remaining shared gaps from the #326 audit. ---


async def test_nonnull_only_context_fingerprinter_handles_absent_context(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    """G3: a fingerprinter that only handles non-null context works for ``context=None``."""

    class Tenant:
        def __init__(self, name: str) -> None:
            self.name = name

    def nonnull_only(value: Any) -> str:
        return f"tenant:{value.name}"  # AttributeError on None

    path = tmp_path / f"nonnull-fingerprinter{suffix}"
    items = [("absent", "a", None), ("present", "b", Tenant("t1"))]
    first = await process_prompts(
        _CountingStrategy(),
        items,
        artifact_store=store_type(path, identity=_identity(), context_fingerprinter=nonnull_only),
    )
    assert [r.success for r in first.results] == [True, True], first.results

    replay = _CountingStrategy()
    result = await process_prompts(
        replay,
        [("absent", "a", None), ("present", "b", Tenant("t1"))],
        artifact_store=store_type(path, identity=_identity(), context_fingerprinter=nonnull_only),
        resume=ResumePolicy.REUSE_SUCCESSES,
    )
    assert replay.calls == []
    assert all(r.replayed_from_artifact for r in result.results)

    # An absent context is stored as no context, not as the fingerprinter's view of None, so it
    # replays under a store with no custom fingerprinter at all.
    plain = _CountingStrategy()
    result = await process_prompts(
        plain,
        [("absent", "a")],
        artifact_store=store_type(path, identity=_identity()),
        resume=ResumePolicy.REUSE_SUCCESSES,
    )
    assert plain.calls == []
    assert result.results[0].replayed_from_artifact


async def test_reopen_does_not_decode_history_before_lookup(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    """G9: reopening decodes no history; ``lookup`` decodes only the hit."""
    path = tmp_path / f"lazy-reopen{suffix}"
    await process_prompts(
        _CountingStrategy(),
        [(str(index), f"p{index}") for index in range(30)],
        artifact_store=store_type(path, identity=_identity()),
    )
    decoded: list[Any] = []

    def decoder(value: Any) -> Any:
        decoded.append(value)
        return value

    store = store_type(path, identity=_identity(), output_decoder=decoder)
    try:
        item = LLMWorkItem(item_id="7", strategy=_CountingStrategy(), prompt="p7")
        key = await store.prepare_item(item)
        assert decoded == []
        replayed = await store.lookup(item, key, ResumePolicy.REUSE_SUCCESSES)
        assert replayed is not None
        assert decoded == ["P7"]
    finally:
        await store.close()


async def test_custom_encoder_decoder_and_context_fingerprinter_round_trip(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    """G10: a custom encoder, output decoder and context fingerprinter survive replay."""

    class Payload:
        def __init__(self, value: str) -> None:
            self.value = value

    class PayloadStrategy(LLMCallStrategy[Payload]):
        def __init__(self) -> None:
            self.calls = 0

        async def execute(
            self, prompt: str, attempt: int, timeout: float, state: Any = None
        ) -> tuple[Payload, TokenUsage, dict[str, Any] | None]:
            self.calls += 1
            return Payload(prompt.upper()), {}, None

    def encoder(value: Any) -> Any:
        return {"value": value.value} if isinstance(value, Payload) else value

    def decoder(value: Any) -> Payload:
        return Payload(value["value"])

    def fingerprinter(value: Any) -> str:
        return f"payload:{value.value}"

    def make_store() -> Any:
        return store_type(
            path,
            identity=_identity(),
            encoder=encoder,
            output_decoder=decoder,
            context_fingerprinter=fingerprinter,
        )

    path = tmp_path / f"custom-codec{suffix}"
    await process_prompts(
        PayloadStrategy(), [("id", "p", Payload("context"))], artifact_store=make_store()
    )
    replay = PayloadStrategy()
    current_context = Payload("context")
    result = await process_prompts(
        replay,
        [("id", "p", current_context)],
        artifact_store=make_store(),
        resume=ResumePolicy.REUSE_SUCCESSES,
    )
    assert replay.calls == 0
    output = result.results[0].output
    assert isinstance(output, Payload)
    assert output.value == "P"
    assert result.results[0].context is current_context

    # The fingerprinter is part of the key: a different context value does not replay.
    changed = PayloadStrategy()
    await process_prompts(
        changed,
        [("id", "p", Payload("other"))],
        artifact_store=make_store(),
        resume=ResumePolicy.REUSE_SUCCESSES,
    )
    assert changed.calls == 1


@pytest.mark.parametrize("include_metadata", [True, False])
async def test_include_metadata_controls_persisted_metadata(
    tmp_path: Path, store_type: Any, suffix: str, include_metadata: bool
) -> None:
    """Row 7: ``include_metadata=False`` stores no result metadata, and replay still works."""
    path = tmp_path / f"metadata{suffix}"
    await process_prompts(
        _CountingStrategy(),
        [("id", "secret")],
        artifact_store=store_type(path, identity=_identity(), include_metadata=include_metadata),
    )
    expected = {"provider_request_id": "req-secret"} if include_metadata else None

    assert (await _read(store_type, path)).results[0].metadata == expected
    reader = store_type(path)
    try:
        assert [r.metadata async for r in reader.iter_results()] == [expected]
    finally:
        await reader.close()
    # The value never reaches the file (SQLite's close checkpoints the WAL into it).
    assert (b"req-secret" in path.read_bytes()) is include_metadata

    replay = _CountingStrategy()
    result = await process_prompts(
        replay,
        [("id", "secret")],
        artifact_store=store_type(path, identity=_identity(), include_metadata=include_metadata),
        resume=ResumePolicy.REUSE_SUCCESSES,
    )
    assert replay.calls == []
    assert result.results[0].replayed_from_artifact
    assert result.results[0].metadata == expected


async def test_resume_policy_none_lookup_returns_none(
    tmp_path: Path, store_type: Any, suffix: str
) -> None:
    """Row 32: ``ResumePolicy.NONE`` never reuses a stored result, but still checkpoints."""
    path = tmp_path / f"policy-none{suffix}"
    store, item, key = await _store_with_one_item(store_type, path)
    try:
        assert await store.lookup(item, key, ResumePolicy.REUSE_SUCCESSES) is not None
        assert await store.lookup(item, key, ResumePolicy.NONE) is None
    finally:
        await store.close()

    strategy = _CountingStrategy()
    await process_prompts(
        strategy,
        [("id", "p")],
        artifact_store=store_type(path, identity=_identity()),
        resume=ResumePolicy.NONE,
    )
    assert strategy.calls == ["p"]
    assert [r.item_id for r in (await _read(store_type, path)).results] == ["id", "id"]


# --- #351 PR 2: the per-backend gaps from the #326 audit. ---


@pytest.mark.parametrize(
    ("version", "message"),
    [
        pytest.param(0, "Unsupported artifact schema version 0 at", id="zero"),
        pytest.param(-1, "Unsupported artifact schema version -1 at", id="negative"),
        pytest.param(2, "Unsupported future artifact schema version 2 at", id="future"),
        pytest.param(7, "Unsupported future artifact schema version 7 at", id="other-positive"),
        pytest.param("text", "Unsupported artifact schema version 'text' at", id="text"),
    ],
)
@pytest.mark.parametrize("consumer", ["read", "iter", "lookup-successes", "lookup-all"])
async def test_invalid_record_schema_version_is_rejected_by_every_consumer(
    tmp_path: Path, store_type: Any, suffix: str, version: Any, message: str, consumer: str
) -> None:
    # G12 (audit row 31). JSONL's boolean case stays in test_artifacts.py (SQLite stores True as
    # 1), and SQLite's blob and boolean-like text cases stay in test_sqlite_artifacts.py.
    path = tmp_path / f"row-version-{consumer}{suffix}"
    await process_prompts(
        _CountingStrategy(), [("id", "p")], artifact_store=store_type(path, identity=_identity())
    )
    _corrupt_newest_schema_version(store_type, path, version)

    with pytest.raises(ArtifactFormatError, match=message):
        if consumer == "read":
            await _read(store_type, path)
        elif consumer == "iter":
            reader = store_type(path)
            try:
                _ = [r async for r in reader.iter_results()]
            finally:
                await reader.close()
        else:
            policy = (
                ResumePolicy.REUSE_SUCCESSES
                if consumer == "lookup-successes"
                else ResumePolicy.REUSE_ALL
            )
            item = LLMWorkItem(item_id="id", strategy=_CountingStrategy(), prompt="p")
            store = store_type(path, identity=_identity())
            try:
                # JSONL validates the whole file in prepare_item; SQLite reads the row in lookup.
                key = await store.prepare_item(item)
                await store.lookup(item, key, policy)
            finally:
                await store.close()


def _install_close_point(monkeypatch: pytest.MonkeyPatch, store: Any, action: Action) -> None:
    """Run ``action`` inside ``store``'s close cleanup, at the crash harness's close points.

    JSONL: on entry to ``_close_sync``, before the flush and close. SQLite: at
    ``PRAGMA wal_checkpoint`` inside ``_checkpoint_and_close_sync``. Both run in an executor
    thread. Call before the store connects: the SQLite point replaces ``sqlite3.connect``.
    """
    ctx = in_process_context(store)
    if isinstance(store, JsonlArtifactStore):
        install_jsonl_during_close(ctx, action)
    else:
        # The installer assigns sqlite3.connect directly; registering the original with
        # monkeypatch first restores it after the test.
        monkeypatch.setattr(sqlite3, "connect", sqlite3.connect)
        install_sqlite_close_before_checkpoint(ctx, action)


async def test_close_error_is_raised_once_and_a_later_close_returns_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, store_type: Any, suffix: str
) -> None:
    # G13, second half (audit row 44).
    path = tmp_path / f"close-error{suffix}"
    if store_type is JsonlArtifactStore:
        store = store_type(path, identity=_identity(), fsync=True)
    else:
        store = store_type(path, identity=_identity())
        failure = sqlite3.OperationalError("injected close failure")
        _install_close_point(monkeypatch, store, raise_once(failure))
    item = LLMWorkItem(item_id="id", strategy=_CountingStrategy(), prompt="p")
    key = await store.prepare_item(item)
    await store.append(item, key, WorkItemResult(item_id="id", success=True, output="P"))
    handle = getattr(store, "_handle", None)
    if handle is not None:
        # JSONL: fail the real close step's fsync, after append's own fsync. The handle must
        # still be closed, since close() has already detached it and does not retry (#403).
        real_fsync = os.fsync
        fail = raise_once(OSError("injected close failure"))

        def fsync_failing_once(fd: int) -> None:
            fail()
            real_fsync(fd)

        monkeypatch.setattr(os, "fsync", fsync_failing_once)
    with pytest.raises(ArtifactIOError, match="injected close failure"):
        await store.close()
    if handle is not None:
        assert handle.closed
    assert await store.close() is None
    assert await store.close() is None
    assert [r.item_id for r in (await _read(store_type, path)).results] == ["id"]


async def test_cancelled_close_finishes_cleanup_and_a_later_close_completes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, store_type: Any, suffix: str
) -> None:
    # G16 (audit row 47).
    path = tmp_path / f"cancelled-close{suffix}"
    store = store_type(path, identity=_identity())
    cancel = CancelOwnerTask()
    _install_close_point(monkeypatch, store, cancel)
    item = LLMWorkItem(item_id="id", strategy=_CountingStrategy(), prompt="p")
    key = await store.prepare_item(item)
    await store.append(item, key, WorkItemResult(item_id="id", success=True, output="P"))
    handle = getattr(store, "_handle", None)

    async def close_as_owner() -> None:
        cancel.arm()
        await store.close()

    owner = asyncio.create_task(close_as_owner())
    try:
        with pytest.raises(asyncio.CancelledError):
            await owner
        # The cancellation was delivered from inside close cleanup, which is still held there.
        assert cancel.delivered.is_set()
        assert cancel.cancel_requested is True
        later = asyncio.create_task(store.close())
        done, _ = await asyncio.wait({later}, timeout=0.1)
        assert not done, "a later close() must wait for the cancelled close's cleanup"
    finally:
        cancel.release.set()
    assert await asyncio.wait_for(later, timeout=5) is None
    assert await store.close() is None

    if store_type is JsonlArtifactStore:
        assert handle is not None and handle.closed
        assert store._handle is None
    else:
        assert store._connection is None
        assert store._executor_shutdown
        wal = Path(f"{path}-wal")
        assert not wal.exists() or wal.stat().st_size == 0  # the checkpoint ran
    assert [r.item_id for r in (await _read(store_type, path)).results] == ["id"]
