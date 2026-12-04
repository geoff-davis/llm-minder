"""RateLimitConfig.honor_server_retry_delay: the server's retry delay as the cooldown (#335).

With the option on, a finite server delay (already clamped to ``[0, max_cooldown_seconds]``)
becomes ``delay + max(0.5, 10%)``, escalated by ``backoff_multiplier`` per consecutive rate
limit and kept within ``[min_cooldown_seconds, max_cooldown_seconds]``. Without a server delay,
or with the option off, the strategy's cooldown (or the fallback) applies as before.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from typing import Any

import pytest

from llm_minder import (
    BaseObserver,
    LLMCallPool,
    ParallelBatchProcessor,
    ProcessingEvent,
    ProcessorConfig,
    RateLimitConfig,
    RetryConfig,
    call_result,
    process_prompts,
)
from llm_minder._internal.event_dispatcher import EventDispatcher
from llm_minder._internal.executor_host import ExecutorHost
from llm_minder._internal.rate_limit_coordinator import RateLimitCoordinator, ServerDelayPolicy
from llm_minder.llm_strategies import LLMCallStrategy
from llm_minder.strategies.errors import ErrorClassifier, ErrorInfo
from llm_minder.strategies.rate_limit import FixedDelayStrategy


class _Events(BaseObserver):
    _abl_fast_observer = True

    def __init__(self) -> None:
        self.started: list[dict[str, Any]] = []
        self.ended: list[dict[str, Any]] = []

    async def on_event(self, event: ProcessingEvent, data: dict) -> None:
        if event is ProcessingEvent.COOLDOWN_STARTED:
            self.started.append(data)
        elif event is ProcessingEvent.COOLDOWN_ENDED:
            self.ended.append(data)


class _Clock:
    """Injected sleep: records each cooldown and finishes it at once."""

    def __init__(self) -> None:
        self.slept: list[float] = []

    async def sleep(self, delay: float) -> None:
        self.slept.append(delay)


class _CountingFixed(FixedDelayStrategy):
    def __init__(self, cooldown: float = 300.0, *, fail: bool = False) -> None:
        super().__init__(cooldown=cooldown)
        self.calls = 0
        self.fail = fail

    async def on_rate_limit(self, worker_id: int, consecutive_limit_count: int) -> float:
        self.calls += 1
        if self.fail:
            raise RuntimeError("policy failed")
        return await super().on_rate_limit(worker_id, consecutive_limit_count)


def _policy(**overrides: Any) -> ServerDelayPolicy | None:
    return ServerDelayPolicy.from_config(
        RateLimitConfig(honor_server_retry_delay=True, **overrides)
    )


def _coordinator(
    strategy: FixedDelayStrategy,
    *,
    policy: ServerDelayPolicy | None,
    max_cooldown: float = 600.0,
    fallback: float = 300.0,
) -> tuple[RateLimitCoordinator, _Clock, _Events]:
    clock, events = _Clock(), _Events()
    coord = RateLimitCoordinator(
        strategy,
        EventDispatcher(observers=[events], middlewares=[]),
        max_cooldown_seconds=max_cooldown,
        fallback_cooldown_seconds=fallback,
        server_delay_policy=policy,
        sleep=clock.sleep,
    )
    return coord, clock, events


async def _rate_limit(coord: RateLimitCoordinator, suggested_wait: float | None) -> None:
    await asyncio.wait_for(
        coord.handle_rate_limit(
            worker_id=0,
            observed_generation=coord.current_generation,
            suggested_wait=suggested_wait,
        ),
        5,
    )


# ── The cooldown rule, one rate limit ────────────────────────────────────


@pytest.mark.parametrize(
    "suggestion,min_cooldown,expected,source",
    [
        (7.0, 1.0, 7.7, "server"),  # shorter than cooldown_seconds: delay + 10%
        (2.0, 1.0, 2.5, "server"),  # margin floor of 0.5 s beats 10%
        (0.1, 5.0, 5.0, "server"),  # min_cooldown_seconds
        (86400.0, 1.0, 600.0, "server"),  # longer than the cap
        (595.0, 1.0, 600.0, "server"),  # the margin cannot push past the cap
        (-5.0, 1.0, 1.0, "server"),  # negative: clamped to 0, then the minimum
        (-5.0, 0.0, 0.5, "server"),  # ... or the margin, with no minimum
        (float("nan"), 1.0, 300.0, "strategy"),  # non-finite: the strategy's value
        (float("inf"), 1.0, 300.0, "strategy"),
        (None, 1.0, 300.0, "strategy"),  # absent
    ],
)
async def test_server_delay_sets_the_cooldown(suggestion, min_cooldown, expected, source):
    strategy = _CountingFixed(300.0)
    coord, clock, events = _coordinator(strategy, policy=_policy(min_cooldown_seconds=min_cooldown))
    try:
        await _rate_limit(coord, suggestion)
    finally:
        await coord.shutdown()
    assert clock.slept == [pytest.approx(expected)]
    assert events.started[0]["duration"] == pytest.approx(expected)
    assert events.started[0]["cooldown_source"] == source
    # The strategy is consulted even when the server delay wins.
    assert strategy.calls == 1


# ── Escalation on consecutive rate limits ────────────────────────────────


async def test_repeated_short_server_delays_escalate_and_a_success_resets():
    policy = _policy(backoff_multiplier=1.5, max_cooldown_seconds=10.0, cooldown_seconds=5.0)
    coord, clock, events = _coordinator(_CountingFixed(5.0), policy=policy, max_cooldown=10.0)
    try:
        for _ in range(7):
            await _rate_limit(coord, 1.0)
        await coord.on_item_success()
        await _rate_limit(coord, 1.0)
    finally:
        await coord.shutdown()
    # 1 s + 0.5 s margin, ×1.5 per consecutive rate limit, capped at 10 s.
    assert clock.slept == pytest.approx([1.5, 2.25, 3.375, 5.0625, 7.59375, 10.0, 10.0, 1.5])
    assert [e["consecutive"] for e in events.started] == [1, 2, 3, 4, 5, 6, 7, 1]
    assert {e["cooldown_source"] for e in events.started} == {"server"}


def test_the_cap_wins_over_the_minimum():
    # RateLimitConfig rejects min > max when the option is on; a coordinator built
    # directly still keeps the cooldown under its cap.
    policy = ServerDelayPolicy(min_cooldown_seconds=5.0, backoff_multiplier=1.5)
    assert policy.cooldown(1.0, 1, 2.0) == 2.0


def test_escalation_does_not_overflow_for_a_long_streak():
    policy = ServerDelayPolicy(min_cooldown_seconds=1.0, backoff_multiplier=2.0)
    assert policy.cooldown(1.0, 10_000, 600.0) == 600.0


# ── The strategy's error fallback ────────────────────────────────────────


async def test_server_delay_wins_over_the_strategy_error_fallback(caplog):
    strategy = _CountingFixed(fail=True)
    coord, clock, events = _coordinator(strategy, policy=_policy(), fallback=300.0)
    with caplog.at_level(logging.WARNING):
        try:
            await _rate_limit(coord, 4.0)
        finally:
            await coord.shutdown()
    assert clock.slept == [pytest.approx(4.5)]
    assert events.started[0]["cooldown_source"] == "server"
    assert "Using the server retry delay" in caplog.text
    assert "Using the configured fallback cooldown" not in caplog.text
    # The strategy failure is still reported when the cooldown ends.
    assert events.ended[0]["error"] == "policy failed"


async def test_strategy_error_without_server_delay_uses_the_fallback(caplog):
    coord, clock, events = _coordinator(_CountingFixed(fail=True), policy=_policy(), fallback=30.0)
    with caplog.at_level(logging.WARNING):
        try:
            await _rate_limit(coord, None)
        finally:
            await coord.shutdown()
    assert clock.slept == [30.0]
    assert events.started[0]["cooldown_source"] == "fallback"
    assert "Using the configured fallback cooldown" in caplog.text


# ── Option off: unchanged, with cooldown_source ──────────────────────────


@pytest.mark.parametrize(
    "fail,suggestion,expected,source",
    [
        (False, None, 20.0, "strategy"),
        (False, 5.0, 20.0, "strategy"),  # below the strategy's value: ignored
        (False, 45.0, 45.0, "strategy"),  # a floor raise keeps the strategy source
        (True, None, 30.0, "fallback"),
        (True, 45.0, 45.0, "fallback"),  # a floor raise keeps the fallback source
    ],
)
async def test_option_off_keeps_the_floor_and_reports_the_source(
    fail, suggestion, expected, source
):
    coord, clock, events = _coordinator(_CountingFixed(20.0, fail=fail), policy=None, fallback=30.0)
    try:
        await _rate_limit(coord, suggestion)
    finally:
        await coord.shutdown()
    assert clock.slept == [expected]
    assert events.started[0]["cooldown_source"] == source


def test_from_config_is_none_when_the_option_is_off():
    assert ServerDelayPolicy.from_config(RateLimitConfig()) is None
    assert ServerDelayPolicy.from_config(
        RateLimitConfig(
            honor_server_retry_delay=True, min_cooldown_seconds=2.0, backoff_multiplier=3.0
        )
    ) == ServerDelayPolicy(min_cooldown_seconds=2.0, backoff_multiplier=3.0)


# ── Every host builds its coordinators with the setting ──────────────────


class _Strategy(LLMCallStrategy[str]):
    def __init__(self, scope: object | None = None) -> None:
        self._scope = scope

    @property
    def quota_scope(self) -> object:
        return self if self._scope is None else self._scope

    async def execute(self, prompt, attempt, timeout, state=None):
        return "ok", {}, None


@pytest.mark.parametrize(
    "host_kind", ["batch_scope", "batch_compat", "executor_scope", "executor_compat"]
)
@pytest.mark.parametrize("honor", [False, True])
async def test_every_host_coordinator_honours_the_setting(host_kind, honor, monkeypatch):
    config = ProcessorConfig(
        rate_limit=RateLimitConfig(
            cooldown_seconds=5, max_cooldown_seconds=10, honor_server_retry_delay=honor
        )
    )
    policy = _CountingFixed(5.0)
    strategy = _Strategy()
    if host_kind.startswith("batch"):
        processor = ParallelBatchProcessor(config=config, rate_limit_strategy=policy)
        coord = (
            processor._admission_registry.resolve(strategy).cooldown
            if host_kind == "batch_scope"
            else processor._compatibility_rate_limit_coord
        )
        close = processor.shutdown
    else:
        host = ExecutorHost(
            config,
            strategy=strategy if host_kind == "executor_scope" else None,
            rate_limit_strategy=policy,
        )
        coord = host._rate_limit_coord
        close = host.aclose
    clock = _Clock()
    coord._sleep = clock.sleep
    try:
        await _rate_limit(coord, 2.0)
    finally:
        await close()
    assert clock.slept == [pytest.approx(2.5 if honor else 5.0)]


async def test_each_quota_scope_applies_the_setting():
    config = ProcessorConfig(
        rate_limit=RateLimitConfig(
            cooldown_seconds=5, max_cooldown_seconds=10, honor_server_retry_delay=True
        )
    )
    processor = ParallelBatchProcessor(config=config)
    first = processor._admission_registry.resolve(_Strategy(scope=object())).cooldown
    second = processor._admission_registry.resolve(_Strategy(scope=object())).cooldown
    assert first is not second
    clocks = []
    try:
        for coord, delay in ((first, 2.0), (second, 3.0)):
            clock = _Clock()
            coord._sleep = clock.sleep
            clocks.append(clock)
            await _rate_limit(coord, delay)
    finally:
        await processor.shutdown()
    assert [c.slept for c in clocks] == [[pytest.approx(2.5)], [pytest.approx(3.5)]]


# ── End to end: batch, LLMCallPool and call() ────────────────────────────


class _RateLimited(Exception):
    pass


class _Classifier(ErrorClassifier):
    def classify(self, exception: Exception) -> ErrorInfo:
        if isinstance(exception, _RateLimited):
            return ErrorInfo(
                is_retryable=True,
                is_rate_limit=True,
                is_timeout=False,
                error_category="rate_limit",
                suggested_wait=2.0,
            )
        return ErrorInfo(
            is_retryable=False, is_rate_limit=False, is_timeout=False, error_category="other"
        )


class _OnceRateLimited(LLMCallStrategy[str]):
    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, prompt, attempt, timeout, state=None):
        self.calls += 1
        if self.calls == 1:
            raise _RateLimited("429")
        return "ok", {}, None


@pytest.mark.parametrize("surface", ["batch", "pool", "call"])
@pytest.mark.parametrize("honor", [False, True])
async def test_surfaces_use_the_server_delay(surface, honor, monkeypatch):
    # Every coordinator the surface builds gets an injected cooldown sleep. Patching
    # asyncio.sleep instead would also record unrelated sleeps.
    clock = _Clock()
    real_init = RateLimitCoordinator.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        self._sleep = clock.sleep

    monkeypatch.setattr(RateLimitCoordinator, "__init__", init)
    config = ProcessorConfig(
        max_workers=1,
        retry=RetryConfig(max_attempts=2, initial_wait=0.001),
        rate_limit=RateLimitConfig(
            cooldown_seconds=300, slow_start_items=0, honor_server_retry_delay=honor
        ),
    )
    strategy = _OnceRateLimited()
    classifier = _Classifier()
    if surface == "batch":
        result = (
            await process_prompts(strategy, ["q"], config=config, error_classifier=classifier)
        ).results[0]
    elif surface == "pool":
        async with LLMCallPool(strategy, config=config, error_classifier=classifier) as pool:
            result = await pool.submit_result("q")
    else:
        result = await call_result(strategy, "q", config=config, error_classifier=classifier)
    assert result.success
    assert strategy.calls == 2
    assert clock.slept == [pytest.approx(2.5 if honor else 300.0)]


# ── Config validation ────────────────────────────────────────────────────


def test_min_above_max_is_rejected_only_with_the_option_on():
    with pytest.raises(ValueError, match="min_cooldown_seconds"):
        RateLimitConfig(
            honor_server_retry_delay=True,
            cooldown_seconds=5,
            max_cooldown_seconds=10,
            min_cooldown_seconds=11,
        )
    # Off: the minimum is ignored, so a small cap stays valid (existing configs).
    RateLimitConfig(cooldown_seconds=0, max_cooldown_seconds=0)
    RateLimitConfig(cooldown_seconds=5, max_cooldown_seconds=10, min_cooldown_seconds=11)


def test_min_equal_to_the_lifted_cap_is_accepted():
    # max_cooldown_seconds is lifted to cooldown_seconds before the check.
    config = RateLimitConfig(
        honor_server_retry_delay=True,
        cooldown_seconds=30,
        max_cooldown_seconds=10,
        min_cooldown_seconds=30,
    )
    assert config.max_cooldown_seconds == 30
    assert dataclasses.replace(config) == config


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), True, "1"])
def test_invalid_min_cooldown_is_rejected(value):
    with pytest.raises(ValueError, match="min_cooldown_seconds"):
        RateLimitConfig(min_cooldown_seconds=value)


@pytest.mark.parametrize("value", [1, "yes", None])
def test_honor_server_retry_delay_must_be_a_bool(value):
    with pytest.raises(ValueError, match="honor_server_retry_delay"):
        RateLimitConfig(honor_server_retry_delay=value)
