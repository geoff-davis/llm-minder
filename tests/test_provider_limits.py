"""Provider-reported rate limits (#334): parsing, recording and exposure.

The fixtures are **documented, not captured**: they follow the published Gemini
``google.rpc.QuotaFailure`` format and the OpenAI and Anthropic rate-limit header
names. Replacing them with captured responses is #407.
"""

from __future__ import annotations

import json
import logging
import math
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from llm_minder import (
    BatchResult,
    LLMCallPool,
    ProcessorConfig,
    ProviderLimit,
    RateLimitConfig,
    RetryConfig,
    process_prompts,
)
from llm_minder._internal.event_dispatcher import EventDispatcher
from llm_minder._internal.rate_limit_coordinator import RateLimitCoordinator
from llm_minder.classifiers import (
    AnthropicErrorClassifier,
    GeminiErrorClassifier,
    OpenAIErrorClassifier,
)
from llm_minder.classifiers.gemini import _daily_quota_exhausted
from llm_minder.llm_strategies import LLMCallStrategy
from llm_minder.strategies import errors as errors_module
from llm_minder.strategies.errors import ErrorClassifier, ErrorInfo
from llm_minder.strategies.rate_limit import FixedDelayStrategy

# --- Gemini ---------------------------------------------------------------

_QUOTA = "type.googleapis.com/google.rpc.QuotaFailure"


def _gemini_429(violations: Any, *, extra: list[dict] | None = None):
    from google.genai.errors import ClientError

    details = [{"@type": _QUOTA, "violations": violations}, *(extra or [])]
    return ClientError(429, {"error": {"code": 429, "message": "quota", "details": details}})


GEMINI_FULL = [
    {
        "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
        "quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
        "quotaDimensions": {"location": "global", "model": "gemini-x"},
        "quotaValue": "15",
    },
    {
        "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_input_token_count",
        "quotaId": "GenerateContentInputTokensPerModelPerMinute-FreeTier",
        "quotaValue": "250000",
    },
    {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "quotaValue": 1500},
]


def test_gemini_full_payload():
    info = GeminiErrorClassifier().classify(_gemini_429(GEMINI_FULL))
    assert info.is_rate_limit
    assert [(p.dimension, p.window, p.limit, p.source) for p in info.provider_limits] == [
        ("requests", "minute", 15.0, "gemini"),
        ("input_tokens", "minute", 250000.0, "gemini"),
        ("requests", "day", 1500.0, "gemini"),
    ]
    assert info.provider_limits[0].quota_id == GEMINI_FULL[0]["quotaId"]
    assert info.provider_limits[0].remaining is None
    assert info.provider_limits[0].reset_seconds is None


def test_gemini_partial_payload_without_value():
    info = GeminiErrorClassifier().classify(
        _gemini_429(
            [
                {"quotaId": "GenerateContentOutputTokensPerModelPerMinute"},
                {"quotaId": "GenerateContentTokensPerModel"},
            ]
        )
    )
    assert [(p.dimension, p.window, p.limit) for p in info.provider_limits] == [
        ("output_tokens", "minute", None),
        ("tokens", None, None),
    ]


@pytest.mark.parametrize(
    "violations",
    [
        [],
        "not a list",
        [{"quotaMetric": "x"}],
        [{"quotaId": 7}],
        [{"quotaId": "SomethingElsePerMinute"}],
        ["not a dict"],
    ],
)
def test_gemini_no_usable_details(violations):
    info = GeminiErrorClassifier().classify(_gemini_429(violations))
    assert info.is_rate_limit
    assert info.provider_limits == ()


def test_gemini_skips_unknown_violations_and_other_details():
    info = GeminiErrorClassifier().classify(
        _gemini_429(
            [{"quotaId": "SomethingElse"}, {"quotaId": "GenerateRequestsPerMinute"}],
            extra=[
                {
                    "@type": "type.googleapis.com/google.rpc.Help",
                    "violations": [{"quotaId": "GenerateRequestsPerDay"}],
                }
            ],
        )
    )
    assert [(p.dimension, p.window) for p in info.provider_limits] == [("requests", "minute")]


def test_gemini_text_only_rate_limit_also_reports():
    from google.genai.errors import APIError

    details = [{"@type": _QUOTA, "violations": [{"quotaId": "GenerateRequestsPerMinute"}]}]
    exc = APIError(
        None, {"error": {"message": "Resource exhausted: quota exceeded", "details": details}}
    )
    info = GeminiErrorClassifier().classify(exc)
    assert info.error_category == "rate_limit"
    assert [p.dimension for p in info.provider_limits] == ["requests"]


def test_gemini_429_without_quota_failure():
    from google.genai.errors import ClientError

    info = GeminiErrorClassifier().classify(ClientError(429, {"error": {"message": "slow"}}))
    assert info.is_rate_limit
    assert info.provider_limits == ()


@pytest.mark.parametrize(
    "value", ["abc", "-5", "nan", "inf", "1e999", True, None, "9" * 5000, "1" * 65]
)
def test_gemini_malformed_value_drops_only_the_value(value):
    info = GeminiErrorClassifier().classify(
        _gemini_429([{"quotaId": "GenerateRequestsPerMinute", "quotaValue": value}])
    )
    assert len(info.provider_limits) == 1
    assert info.provider_limits[0].limit is None
    json.dumps(info.provider_limits[0].to_dict())


def test_gemini_huge_quota_id_is_truncated():
    info = GeminiErrorClassifier().classify(
        _gemini_429([{"quotaId": "GenerateRequestsPerMinute" + "x" * 10_000}])
    )
    assert len(info.provider_limits[0].quota_id or "") == 200


def test_gemini_parser_failure_never_raises(monkeypatch):
    import llm_minder.classifiers.gemini as gemini

    def boom(exception):
        raise RuntimeError("bad details")

    monkeypatch.setattr(gemini, "_rpc_details", boom)
    try:
        limits = gemini._quota_provider_limits(Exception())
    except Exception as exc:
        pytest.fail(f"parser raised {exc!r}")
    assert limits == ()


@pytest.mark.parametrize(
    "violations",
    [GEMINI_FULL, [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}], [], "x"],
)
def test_daily_quota_rule_is_unchanged(violations):
    # Only an all-per-day set of violations means daily exhaustion (not retryable).
    expected = (
        isinstance(violations, list)
        and bool(violations)
        and all("perday" in v["quotaId"].lower() for v in violations)
    )
    assert _daily_quota_exhausted(_gemini_429(violations)) is expected


# --- OpenAI family -------------------------------------------------------


def _openai_429(headers: dict[str, str]):
    import httpx
    from openai import APIStatusError

    request = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    response = httpx.Response(429, request=request, text="slow", headers=headers)
    return APIStatusError("slow", response=response, body={})


def test_openai_headers_full():
    info = OpenAIErrorClassifier().classify(
        _openai_429(
            {
                "x-ratelimit-limit-requests": "500",
                "x-ratelimit-remaining-requests": "0",
                "x-ratelimit-reset-requests": "1m30s",
                "x-ratelimit-limit-tokens": "30000",
                "x-ratelimit-remaining-tokens": "29000",
                "x-ratelimit-reset-tokens": "120ms",
            }
        )
    )
    assert [
        (p.dimension, p.window, p.limit, p.remaining, p.reset_seconds, p.source)
        for p in info.provider_limits
    ] == [
        ("requests", None, 500.0, 0.0, 90.0, "openai"),
        ("tokens", None, 30000.0, 29000.0, pytest.approx(0.12), "openai"),
    ]


def test_openai_headers_partial():
    info = OpenAIErrorClassifier().classify(_openai_429({"x-ratelimit-limit-tokens": "10"}))
    assert [(p.dimension, p.limit, p.remaining) for p in info.provider_limits] == [
        ("tokens", 10.0, None)
    ]


def test_openai_no_headers():
    assert OpenAIErrorClassifier().classify(_openai_429({})).provider_limits == ()


@pytest.mark.parametrize("value", ["abc", "-1", "nan", "inf", "9" * 5000, "1" * 65])
def test_openai_malformed_headers(value):
    info = OpenAIErrorClassifier().classify(
        _openai_429(
            {
                "x-ratelimit-limit-requests": value,
                "x-ratelimit-remaining-requests": value,
                "x-ratelimit-reset-requests": value,
            }
        )
    )
    assert info.provider_limits == ()


@pytest.mark.parametrize(
    ("raw", "seconds"),
    [("6m0s", 360.0), ("1h2m3s", 3723.0), ("1.5s", 1.5), ("20ms", 0.02), ("7", 7.0)],
)
def test_openai_reset_durations(raw, seconds):
    assert errors_module._parse_duration(raw) == pytest.approx(seconds)


# "1s" * 33 is a well-formed duration over the length cap.
@pytest.mark.parametrize("raw", ["6x", "s", "1m 2s", "-3s", "", "1" * 100, "1s" * 33])
def test_openai_bad_reset_durations(raw):
    assert errors_module._parse_duration(raw) is None


def test_header_parser_failure_never_raises():
    class Broken:
        def __bool__(self):
            raise RuntimeError("bad headers")

    exc = Exception()
    exc.response = SimpleNamespace(headers=Broken())  # type: ignore[attr-defined]
    try:
        limits = errors_module._header_provider_limits(exc, "openai")
    except Exception as err:
        pytest.fail(f"parser raised {err!r}")
    assert limits == ()


# --- Anthropic -----------------------------------------------------------

_NOW = datetime(2026, 12, 2, 12, 0, 0, tzinfo=UTC)


def _anthropic_429(headers: dict[str, str]):
    import anthropic
    import httpx

    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    body = {"type": "error", "error": {"type": "rate_limit_error", "message": "m"}}
    response = httpx.Response(429, request=request, json=body, headers=headers)
    return anthropic.RateLimitError("Error code: 429", response=response, body=body)


@pytest.fixture
def frozen_now(monkeypatch):
    monkeypatch.setattr(errors_module, "_now", lambda: _NOW)


def test_anthropic_headers_full(frozen_now):
    reset = (_NOW + timedelta(seconds=30)).isoformat().replace("+00:00", "Z")
    info = AnthropicErrorClassifier().classify(
        _anthropic_429(
            {
                "anthropic-ratelimit-requests-limit": "50",
                "anthropic-ratelimit-requests-remaining": "0",
                "anthropic-ratelimit-requests-reset": reset,
                "anthropic-ratelimit-tokens-limit": "100000",
                "anthropic-ratelimit-input-tokens-limit": "80000",
                "anthropic-ratelimit-input-tokens-remaining": "100",
                "anthropic-ratelimit-output-tokens-limit": "20000",
                "anthropic-ratelimit-output-tokens-reset": (
                    _NOW - timedelta(seconds=5)
                ).isoformat(),
            }
        )
    )
    assert [
        (p.dimension, p.limit, p.remaining, p.reset_seconds, p.source) for p in info.provider_limits
    ] == [
        ("requests", 50.0, 0.0, 30.0, "anthropic"),
        ("tokens", 100000.0, None, None, "anthropic"),
        ("input_tokens", 80000.0, 100.0, None, "anthropic"),
        ("output_tokens", 20000.0, None, 0.0, "anthropic"),
    ]


def test_anthropic_no_headers():
    assert AnthropicErrorClassifier().classify(_anthropic_429({})).provider_limits == ()


@pytest.mark.parametrize(
    "reset",
    [
        "not a date",
        "2026-12-02T12:00:00",
        "9" * 100,
        "2026-13-40T00:00:00Z",
        " " * 50 + "2026-12-02T12:00:30Z",  # valid once stripped, but over the length cap
    ],
)
def test_anthropic_malformed_reset(frozen_now, reset):
    info = AnthropicErrorClassifier().classify(
        _anthropic_429({"anthropic-ratelimit-requests-reset": reset})
    )
    assert info.provider_limits == ()


def test_anthropic_malformed_numbers(frozen_now):
    info = AnthropicErrorClassifier().classify(
        _anthropic_429(
            {"anthropic-ratelimit-tokens-limit": "nan", "anthropic-ratelimit-tokens-remaining": "x"}
        )
    )
    assert info.provider_limits == ()


# --- ProviderLimit and ErrorInfo -------------------------------------------


def _limit(**overrides: Any) -> ProviderLimit:
    fields: dict[str, Any] = {"dimension": "requests", "window": "minute", "source": "gemini"}
    fields.update(overrides)
    return ProviderLimit(**fields)


@pytest.mark.parametrize(
    "overrides",
    [
        {"dimension": "bytes"},
        {"window": "hour"},
        {"limit": -1.0},
        {"limit": math.nan},
        {"remaining": math.inf},
        {"reset_seconds": -0.5},
        {"limit": "5"},
        {"limit": True},
        {"source": ""},
        {"quota_id": ["q"]},
    ],
)
def test_provider_limit_validation(overrides):
    with pytest.raises(ValueError):
        _limit(**overrides)


def test_provider_limit_round_trips_to_json():
    limit = _limit(limit=5, remaining=1, reset_seconds=2, quota_id="q")
    assert limit.limit == 5.0
    assert json.loads(json.dumps(limit.to_dict())) == limit.to_dict()


def test_error_info_positional_construction_unchanged():
    info = ErrorInfo(True, True, False, "rate_limit", 3.0, "hint")
    assert (info.suggested_wait, info.hint, info.provider_limits) == (3.0, "hint", ())
    with pytest.raises(TypeError):
        ErrorInfo(True, True, False, "rate_limit", 3.0, "hint", (_limit(),))  # type: ignore[misc]


def test_error_info_drops_non_limits():
    info = ErrorInfo(True, True, False, "r", provider_limits=(_limit(), "x"))  # type: ignore[arg-type]
    assert info.provider_limits == (_limit(),)


# --- Recording -------------------------------------------------------------


def _coordinator(scope: int | None = None) -> RateLimitCoordinator:
    return RateLimitCoordinator(
        rate_limit_strategy=FixedDelayStrategy(cooldown=0, delay_between_requests=0),
        events=EventDispatcher([], []),
        quota_scope_id=scope,
    )


def test_latest_per_dimension_window_and_source():
    coord = _coordinator()
    coord.record_provider_limits((_limit(limit=10), _limit(window="day", limit=100)))
    coord.record_provider_limits((_limit(limit=12), _limit(source="openai", window=None)))
    coord.record_provider_limits((_limit(source="openai", window=None, limit=3),))
    coord.record_provider_limits((_limit(source="anthropic", limit=7),))
    assert [(p.window, p.source, p.limit) for p in coord.provider_limits] == [
        ("minute", "gemini", 12.0),
        ("day", "gemini", 100.0),
        (None, "openai", 3.0),
        ("minute", "anthropic", 7.0),
    ]


def test_logs_once_per_new_or_changed_limit(caplog):
    coord = _coordinator(scope=4)
    with caplog.at_level(logging.INFO, logger="llm_minder._internal.rate_limit_coordinator"):
        coord.record_provider_limits((_limit(limit=10, remaining=5),))
        coord.record_provider_limits((_limit(limit=10, remaining=1),))
        coord.record_provider_limits((_limit(limit=11),))
    lines = [r.getMessage() for r in caplog.records if "reports a" in r.getMessage()]
    assert lines == [
        "[RATE-LIMIT]Provider gemini reports a requests limit per minute of 10 scope=4.",
        "[RATE-LIMIT]Provider gemini reports a requests limit per minute of 11 scope=4.",
    ]


class _RateLimited(Exception):
    pass


class _Classifier(ErrorClassifier):
    def classify(self, exception: Exception) -> ErrorInfo:
        if isinstance(exception, _RateLimited):
            return ErrorInfo(
                True,
                True,
                False,
                "rate_limit",
                provider_limits=(_limit(limit=float(exception.args[0])),),
            )
        return ErrorInfo(False, False, False, "other")


class _OnceRateLimited(LLMCallStrategy[str]):
    def __init__(self, limit: int = 15, scope: object | None = None) -> None:
        self.calls = 0
        self.limit = limit
        self.scope = scope

    @property
    def concurrency_scope(self) -> object | None:
        return self.scope

    async def execute(self, prompt, attempt, timeout, state=None):
        self.calls += 1
        if self.calls == 1:
            raise _RateLimited(self.limit)
        return "ok", {}, None


def _config() -> ProcessorConfig:
    return ProcessorConfig(
        max_workers=1,
        retry=RetryConfig(max_attempts=2, initial_wait=0.001),
        rate_limit=RateLimitConfig(cooldown_seconds=0, slow_start_items=0),
    )


async def test_process_prompts_reports_limits_on_the_result():
    batch = await process_prompts(
        _OnceRateLimited(), ["q"], config=_config(), error_classifier=_Classifier()
    )
    assert batch.results[0].success
    assert [(p.dimension, p.limit) for p in batch.provider_limits] == [("requests", 15.0)]
    assert batch.in_input_order().provider_limits == batch.provider_limits


async def test_processor_get_stats_and_process_all():
    from llm_minder import LLMWorkItem, ParallelBatchProcessor

    first, second = _OnceRateLimited(15, scope="a"), _OnceRateLimited(30, scope="b")
    async with ParallelBatchProcessor(config=_config(), error_classifier=_Classifier()) as proc:
        await proc.add_work(LLMWorkItem(item_id="a", strategy=first, prompt="q"))
        await proc.add_work(LLMWorkItem(item_id="b", strategy=second, prompt="q"))
        result = await proc.process_all()
        stats = await proc.get_stats()
    entries = stats["provider_limits"]
    json.dumps(entries)
    assert sorted((e["limit"], e["quota_scope_id"]) for e in entries) == [(15.0, 1), (30.0, 2)]
    assert sorted(p.limit or 0 for p in result.provider_limits) == [15.0, 30.0]


async def test_call_pool_reports_limits():
    async with LLMCallPool(
        _OnceRateLimited(), config=_config(), error_classifier=_Classifier()
    ) as pool:
        assert pool.provider_limits() == []
        await pool.submit_result("q")
        entries = pool.provider_limits()
    # Closing the pool keeps what was reported.
    assert pool.provider_limits() == entries
    json.dumps(entries)
    assert [(e["dimension"], e["limit"], e["source"]) for e in entries] == [
        ("requests", 15.0, "gemini")
    ]


def test_batch_result_default_is_empty():
    assert BatchResult([]).provider_limits == ()


async def test_get_stats_without_limits_is_an_empty_list():
    from llm_minder import ParallelBatchProcessor

    async with ParallelBatchProcessor(config=_config()) as proc:
        assert (await proc.get_stats())["provider_limits"] == []


class _ScopeKey:
    pass


class _ScopedStrategy(LLMCallStrategy[str]):
    def __init__(self, scope: _ScopeKey) -> None:
        self.scope = scope

    @property
    def quota_scope(self) -> _ScopeKey:
        return self.scope

    async def execute(self, prompt: str, attempt: int, timeout: float, state: Any = None):
        return "ok", {}, None


@pytest.mark.parametrize("with_limits", [True, False])
async def test_shutdown_releases_scopes_but_keeps_their_limits(with_limits: bool) -> None:
    # Review R1: after a successful shutdown the registry keeps only (ordinal, limits), not the
    # scope, its coordinator or its quota gate.
    import gc
    import weakref

    from llm_minder import ParallelBatchProcessor

    processor = ParallelBatchProcessor[str, None]()
    registry = processor._admission_registry
    scopes = [_ScopeKey(), _ScopeKey()]
    refs = [weakref.ref(scope) for scope in scopes]
    states = [registry.resolve(_ScopedStrategy(scope)) for scope in scopes]
    if with_limits:
        states[1].cooldown.record_provider_limits((_limit(limit=15),))
        states[0].cooldown.record_provider_limits((_limit(source="openai", window=None, limit=9),))
    ordinals = [state.ordinal for state in states]
    del scopes, states
    await processor.shutdown()
    await processor.shutdown()  # idempotent: no duplicate entries
    gc.collect()
    assert [ref() for ref in refs] == [None, None]
    expected = [(9.0, ordinals[0]), (15.0, ordinals[1])] if with_limits else []
    assert [(e["limit"], e["quota_scope_id"]) for e in registry.provider_limit_stats()] == expected
    assert [limit.limit for limit in registry.provider_limits()] == [e[0] for e in expected]
