"""High-level streaming API built on the processor's first-class streaming mode.

:func:`process_stream` yields each result as it completes; :func:`process_prompts`
collects them into a :class:`BatchResult`. Both accept a sync **or** async
iterable of prompts — bare strings get auto-generated item ids (``item_0``,
``item_1``, …), ``(item_id, prompt)`` pairs, or ``(item_id, prompt, context)``
triples (the context flows to ``WorkItemResult.context`` and your post_processor).

Because the processor runs workers while work is still being fed, a bounded
``ProcessorConfig.max_queue_size`` becomes input backpressure: the producer
blocks on a full work queue instead of buffering the complete source up front.
Set ``ProcessorConfig.max_result_queue_size`` to separately bound completed
results waiting for a slow consumer; zero preserves the unbounded default.
``process_prompts()`` still retains every terminal result in its final
``BatchResult``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import logging
import time
import warnings
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from typing import TYPE_CHECKING, Any, TypeVar

from ._internal.capacity import capture_capacity_warning_source
from ._internal.cleanup import CleanupStep, cancel_and_join
from ._internal.input_validation import (
    processor_keyword_hints,
    validate_keywords,
    validate_strategy,
)
from ._internal.messages import build_work_item
from .artifacts import ArtifactStore, ResumePolicy
from .base import (
    BatchAdmissionClosedError,
    BatchResult,
    BatchTermination,
    LLMWorkItem,
    WorkItemResult,
)
from .core import ProcessorConfig
from .parallel import ParallelBatchProcessor
from .strategies.errors import ProviderLimit

if TYPE_CHECKING:
    from .base import ProgressCallbackFunc
    from .llm_strategies import LLMCallStrategy

logger = logging.getLogger(__name__)

TOutput = TypeVar("TOutput")

# A prompt entry is a bare prompt string, an (item_id, prompt) pair, or an
# (item_id, prompt, context) triple. The context is forwarded to
# LLMWorkItem.context — so it reaches WorkItemResult.context and any
# post_processor (handy for carrying DB ids, gold labels, routing keys, etc.).
# In place of each prompt string, a list of Chat-shaped messages becomes the
# item's ``messages`` (#315, provisional). A bare messages entry must be a list:
# a bare tuple is always the (item_id, prompt[, context]) form.
PromptEntry = (
    str
    | Sequence[Mapping[str, Any]]
    | tuple[str, str | Sequence[Mapping[str, Any]]]
    | tuple[str, str | Sequence[Mapping[str, Any]], Any]
)
PromptSource = Iterable[PromptEntry] | AsyncIterable[PromptEntry]


async def _aiter(source: PromptSource) -> AsyncIterator[Any]:
    """Iterate a sync OR async iterable uniformly.

    Yields ``Any`` because ``isinstance(source, AsyncIterable)`` narrows away the
    element type; callers pass each entry straight to :func:`_to_work_item`,
    which validates the shape.
    """
    if isinstance(source, AsyncIterable):
        try:
            async for entry in source:
                yield entry
        finally:
            close = getattr(source, "aclose", None)
            if close is not None:
                await close()
    else:
        for entry in source:
            yield entry


def _to_work_item(
    entry: object, index: int, strategy: LLMCallStrategy[TOutput]
) -> LLMWorkItem[Any, TOutput, Any]:
    # ``entry`` is typed ``object`` (it is a PromptEntry when callers follow the
    # types) so the checks below narrow it without depending on tuple lengths.
    if isinstance(entry, tuple):
        parts: tuple[Any, ...] = entry
        if len(parts) in (2, 3):
            prompt = parts[1]
            if not isinstance(prompt, (list, tuple)):
                prompt = str(prompt)
            return build_work_item(
                str(parts[0]), strategy, prompt, parts[2] if len(parts) == 3 else None
            )
        raise TypeError(
            "prompt tuple must be (item_id, prompt) or (item_id, prompt, context); "
            f"got a tuple of length {len(parts)} at index {index}."
        )
    if isinstance(entry, list):
        return build_work_item(f"item_{index}", strategy, entry)
    if not isinstance(entry, str):
        # Integer prompts were accepted (and converted) before 1.0.
        hint = (
            " For one messages prompt, wrap the message list: [messages]."
            if isinstance(entry, Mapping)
            else ""
        )
        raise TypeError(
            f"Prompt at index {index} must be a string, a list of messages, or a 2- or "
            f"3-tuple; got {type(entry).__name__}.{hint}"
        )
    return LLMWorkItem(item_id=f"item_{index}", strategy=strategy, prompt=entry)


class _ProgressReporter:
    """Coalesced ``progress=True`` reporter: tqdm when importable, else logging.

    Implements the ``progress_callback(completed, total, current_item_id)``
    contract. The tqdm bar's total follows the processor's running total, so
    streaming sources that keep adding work render correctly. The processor
    recognizes this private reporter and awaits it inline, avoiding the generic
    per-item task/thread dispatch used for user callbacks.
    """

    _abl_inline_progress = True

    def __init__(
        self,
        refresh_interval_seconds: float = 0.1,
        *,
        clock: Callable[[], float] = time.monotonic,
        bar_factory: Callable[..., Any] | None = None,
        log_progress: Callable[[int, int], None] | None = None,
    ) -> None:
        self._refresh_interval_seconds = refresh_interval_seconds
        self._fallback_refresh_interval_seconds = max(refresh_interval_seconds, 1.0)
        self._clock = clock
        self._bar_factory = bar_factory
        self._bar_factory_resolved = bar_factory is not None
        self._log_progress = log_progress or self._default_log_progress
        self._bar: Any = None
        self._tqdm_failed = False
        self._closed = False
        self._observed = False
        self._max_completed = 0
        self._max_total = 0
        self._last_rendered: tuple[int, int] | None = None
        self._next_render_at = 0.0
        self._lock = asyncio.Lock()

    @staticmethod
    def _default_log_progress(completed: int, total: int) -> None:
        logger.info("progress: %d/%d items completed", completed, total)

    def _resolve_bar_factory(self) -> Callable[..., Any] | None:
        if self._bar_factory_resolved:
            return self._bar_factory
        self._bar_factory_resolved = True
        try:
            from tqdm.auto import tqdm  # type: ignore[import-not-found,import-untyped]

            self._bar_factory = tqdm
        except ImportError:
            self._tqdm_failed = True
            logger.info(
                "progress=True: tqdm is not installed "
                "(pip install 'llm-minder[progress]'); "
                "falling back to coalesced interval logging."
            )
        return self._bar_factory

    def _render(self, now: float) -> None:
        completed = self._max_completed
        total = self._max_total
        factory = self._resolve_bar_factory()
        if factory is not None and not self._tqdm_failed:
            if self._bar is None:
                self._bar = factory(total=total, unit="item", desc="batch")
            if self._bar.total != total:
                self._bar.total = total
            self._bar.n = completed
            self._bar.refresh()
            interval = self._refresh_interval_seconds
        else:
            self._log_progress(completed, total)
            interval = self._fallback_refresh_interval_seconds
        self._last_rendered = (completed, total)
        self._next_render_at = now + interval

    async def __call__(self, completed: int, total: int, current_item_id: str) -> None:
        del current_item_id
        async with self._lock:
            if self._closed:
                return
            self._observed = True
            self._max_completed = max(self._max_completed, completed)
            self._max_total = max(self._max_total, total)
            now = self._clock()
            if self._last_rendered is None or now >= self._next_render_at:
                self._render(now)

    async def aclose(self, *, completed: int | None = None, total: int | None = None) -> None:
        """Force the latest exact state to render, then close exactly once."""
        async with self._lock:
            if self._closed:
                return
            if completed is not None:
                self._observed = True
                self._max_completed = max(self._max_completed, completed)
            if total is not None:
                self._observed = True
                self._max_total = max(self._max_total, total)
            # Finalization, not completed == total, is the only reliable end
            # signal because a lazy producer may grow total after a temporary
            # equality. Force one final render even if a periodic refresh just
            # displayed the same values.
            if self._observed:
                self._render(self._clock())
            self._closed = True
            if self._bar is not None:
                self._bar.close()


def _resolve_progress(
    progress: bool | ProgressCallbackFunc,
    processor_kwargs: dict[str, Any],
    *,
    refresh_interval_seconds: float,
) -> _ProgressReporter | None:
    """Fold the ``progress=`` option into ``processor_kwargs``.

    Returns the bundled reporter (so the caller can close it) when
    ``progress=True``; a user-supplied callable is passed through untouched.
    """
    if progress is False:
        return None
    if "progress_callback" in processor_kwargs:
        raise ValueError(
            "Pass either progress= or progress_callback=, not both. "
            "progress=True is a convenience wrapper that installs a bundled "
            "progress_callback."
        )
    if progress is True:
        reporter = _ProgressReporter(refresh_interval_seconds)
        processor_kwargs["progress_callback"] = reporter
        return reporter
    processor_kwargs["progress_callback"] = progress
    return None


def _apply_concurrency_shorthand(
    config: ProcessorConfig | None, concurrency: int | None
) -> ProcessorConfig | None:
    """Fold a ``concurrency=N`` shorthand into the effective config.

    With no config, builds ``ProcessorConfig(concurrency=N)``. With a config
    whose ``concurrency`` is unset, returns a derived copy (a default-valued
    ``max_workers`` is treated as unset so the knob can size it). A config
    that already sets a different ``concurrency`` raises.
    """
    if concurrency is None:
        return config
    if config is None:
        return ProcessorConfig(concurrency=concurrency)
    if config.concurrency is not None:
        if config.concurrency == concurrency:
            return config
        raise ValueError(
            f"Conflicting concurrency: config.concurrency={config.concurrency} "
            f"but concurrency={concurrency} was also passed. Set it in one place."
        )
    overrides: dict[str, Any] = {"concurrency": concurrency}
    if config.max_workers == 5:
        # The historical default — treat as unset so derivation applies.
        overrides["max_workers"] = None
    derived = dataclasses.replace(config, **overrides)
    # replace() passes resolved values back in as explicit ones; keep the
    # original's record of what was a default (describe_limits(), #319). A
    # record only applies while the value still matches it.
    derived._derived_limits = {
        **getattr(config, "_derived_limits", {}),
        **derived._derived_limits,
    }
    return derived


# process_prompts/process_stream don't accept ProcessorConfig's keywords either,
# so removed keywords point at the config (or the concurrency= shorthand).
_STREAMING_KEYWORD_HINTS = processor_keyword_hints(
    (f.name for f in dataclasses.fields(ProcessorConfig)), concurrency_shorthand=True
)


async def _process_stream_impl(
    strategy: LLMCallStrategy[TOutput],
    prompts: PromptSource,
    *,
    config: ProcessorConfig | None = None,
    concurrency: int | None = None,
    progress: bool | ProgressCallbackFunc = False,
    artifact_store: ArtifactStore | None = None,
    resume: ResumePolicy = ResumePolicy.NONE,
    termination_out: list[BatchTermination] | None = None,
    provider_limits_out: list[tuple[ProviderLimit, ...]] | None = None,
    **processor_kwargs: Any,
) -> AsyncGenerator[WorkItemResult[TOutput, Any], None]:
    """Yield each :class:`WorkItemResult` as it completes, in completion order.

    Args:
        strategy: The LLM call strategy to run for every prompt.
        prompts: Sync or async iterable of bare prompt strings (ids
            auto-generated), ``(item_id, prompt)`` pairs, and/or
            ``(item_id, prompt, context)`` triples (context → result.context).
            Any prompt may instead be a list of Chat-shaped messages, sent as
            the item's ``messages`` (provisional, new in 1.2).
        config: Processor configuration. Defaults to ``ProcessorConfig()``. Set
            ``max_queue_size`` to bound accepted-but-not-started input and
            ``max_result_queue_size`` to bound completed results waiting for
            the consumer.
        **processor_kwargs: Forwarded to ``ParallelBatchProcessor`` (observers,
            middlewares, ``error_classifier``, ``progress_callback``, …).

    Yields:
        Results (success *and* failure) in the order items finish — generally
        NOT the order submitted. A producer error (e.g. a failing async input)
        propagates to the consumer after already-queued results drain; breaking
        out of the loop early cancels the producer and tears down the workers.
    """
    validate_strategy(strategy)
    if isinstance(prompts, (str, bytes, Mapping)):
        raise TypeError(
            "prompts must be an iterable of prompt entries, not a string, bytes, or mapping. "
            "For one prompt, use call(strategy, prompt) or pass [prompt]."
        )
    validate_keywords(
        processor_kwargs,
        set(inspect.signature(ParallelBatchProcessor).parameters) | {"concurrency", "progress"},
        _STREAMING_KEYWORD_HINTS,
    )
    config = _apply_concurrency_shorthand(config, concurrency) or ProcessorConfig()
    reporter = _resolve_progress(
        progress,
        processor_kwargs,
        refresh_interval_seconds=config.progress_refresh_interval_seconds,
    )
    processor = ParallelBatchProcessor(
        config=config,
        artifact_store=artifact_store,
        resume=resume,
        **processor_kwargs,
    )
    cleanup_steps: list[CleanupStep] = []
    if reporter is not None:
        bundled_reporter = reporter

        async def _close_reporter() -> None:
            # Idempotent: the reporter closes exactly once. Runs as the last
            # ordered cleanup step so its failure follows the same precedence
            # policy as every other cleanup failure instead of replacing the
            # primary error.
            completed, total = processor._completion_counts()
            await bundled_reporter.aclose(completed=completed, total=total)

        cleanup_steps.append(CleanupStep("progress reporter", _close_reporter))
    # Captured here, not inside _own_stream(), so the stack walk starts from
    # this frame and warning deduplication keeps the caller's source.
    processor._own_stream(
        capacity_warning_source=capture_capacity_warning_source(),
        cleanup_steps=cleanup_steps,
    )

    async def _feed() -> None:
        producer_error: BaseException | None = None
        try:
            index = 0
            async for entry in _aiter(prompts):
                await processor.add_work(_to_work_item(entry, index, strategy))  # backpressure here
                index += 1
        except asyncio.CancelledError:
            if not processor.aborted:
                raise  # consumer broke out early; cleanup handles teardown
        except BatchAdmissionClosedError:
            pass  # controlled batch timeout/fail-fast stopped source admission
        except BaseException as exc:  # noqa: BLE001 - surfaced to the consumer below
            producer_error = exc
        finally:
            # Normal completion, controlled abort, or producer error: close the
            # accepted stream so every queued item receives a terminal result.
            await processor._end_stream_production(producer_error)

    body_error: BaseException | None = None
    try:
        processor.start()
        producer = asyncio.create_task(_feed())

        async def _stop_producer_on_abort() -> None:
            await processor.wait_for_abort()
            if not producer.done():
                producer.cancel()

        abort_watcher = asyncio.create_task(_stop_producer_on_abort())
        try:
            async for result in processor.results():
                yield result
        finally:
            abort_watcher.cancel()
            try:
                # Re-raises a producer error; the consumer's own cancellation
                # during this join propagates instead of being swallowed.
                await cancel_and_join(producer, propagate_errors=True)
            finally:
                await asyncio.gather(abort_watcher, return_exceptions=True)
    except BaseException as exc:  # noqa: BLE001 - re-raised after cleanup below
        body_error = exc
        raise
    finally:
        # One ordered close for every exit path (normal end, early consumer
        # exit, producer failure, cancellation). A body exception or the
        # consumer's cancellation stays primary; cleanup failures are logged
        # and, with no body exception, applied by the policy below.
        report = await processor._close_after_run(primary_exception=body_error)

    if termination_out is not None:
        termination_out.append(processor.termination)
    if provider_limits_out is not None:
        provider_limits_out.append(processor._provider_limits_snapshot())

    # Reached only when results() ended normally. Only user strategy cleanup
    # failures are logged rather than raised, so completed results survive.
    report.raise_first(preserve_completed_result=True)


async def process_stream(
    strategy: LLMCallStrategy[TOutput],
    prompts: PromptSource,
    *,
    config: ProcessorConfig | None = None,
    concurrency: int | None = None,
    progress: bool | ProgressCallbackFunc = False,
    artifact_store: ArtifactStore | None = None,
    resume: ResumePolicy = ResumePolicy.NONE,
    **processor_kwargs: Any,
) -> AsyncIterator[WorkItemResult[TOutput, Any]]:
    """Yield terminal results in completion order.

    Ordered streaming is intentionally not offered: a slow early item would
    block later completed results and require a potentially unbounded reorder
    buffer. Use ``process_prompts(..., preserve_order=True)`` when collection is
    acceptable.

    ``concurrency=N`` is shorthand for ``ProcessorConfig(concurrency=N)`` —
    the single knob that coherently sizes workers, provider admission, and
    built-in model connection pools (v0.20.0).
    """
    stream = _process_stream_impl(
        strategy,
        prompts,
        config=config,
        concurrency=concurrency,
        progress=progress,
        artifact_store=artifact_store,
        resume=resume,
        **processor_kwargs,
    )
    try:
        async for result in stream:
            yield result
    finally:
        # Explicitly close the nested generator so an early consumer exit
        # completes processor and reporter cleanup before aclose() returns.
        await stream.aclose()


async def process_prompts(
    strategy: LLMCallStrategy[TOutput],
    prompts: PromptSource,
    *,
    config: ProcessorConfig | None = None,
    concurrency: int | None = None,
    progress: bool | ProgressCallbackFunc = False,
    preserve_order: bool = False,
    artifact_store: ArtifactStore | None = None,
    resume: ResumePolicy = ResumePolicy.NONE,
    **processor_kwargs: Any,
) -> BatchResult[TOutput, Any]:
    """Run ``strategy`` over ``prompts`` and collect every result.

    The one-liner entry point — drains :func:`process_stream` into a
    :class:`BatchResult` (whose ``results`` are in completion order). For
    lazy, bounded-input processing of very large inputs, use
    :func:`process_stream` directly with a positive
    ``config.max_queue_size`` and ``config.max_result_queue_size`` and consume
    results promptly. This collection API still retains every final result in
    its returned :class:`BatchResult`.

    ``concurrency=N`` is shorthand for ``ProcessorConfig(concurrency=N)`` —
    the single knob that coherently sizes workers, provider admission, and
    built-in model connection pools (v0.20.0).

    ``progress=True`` renders a tqdm bar when tqdm is installed
    (``pip install 'llm-minder[progress]'``) and falls back to interval
    logging otherwise; pass a callable ``(completed, total, current_item_id)``
    for a custom reporter. Works for both collected and streamed runs
    (v0.20.0).
    """
    termination: list[BatchTermination] = []
    provider_limits: list[tuple[ProviderLimit, ...]] = []
    started = time.monotonic()
    results = [
        result
        async for result in _process_stream_impl(
            strategy,
            prompts,
            config=config,
            concurrency=concurrency,
            progress=progress,
            artifact_store=artifact_store,
            resume=resume,
            termination_out=termination,
            provider_limits_out=provider_limits,
            **processor_kwargs,
        )
    ]
    seen_ids: set[str] = set()
    for result in results:
        if result.item_id in seen_ids:
            warnings.warn(
                f"Duplicate item ID {result.item_id!r} in process_prompts; "
                "use unique IDs or submission_index to distinguish results.",
                UserWarning,
                stacklevel=2,
            )
            break
        seen_ids.add(result.item_id)
    batch = BatchResult(
        results=results,
        termination=termination[0] if termination else BatchTermination(),
        wall_time_seconds=time.monotonic() - started,
        provider_limits=provider_limits[0] if provider_limits else (),
    )
    return batch.in_input_order() if preserve_order else batch
