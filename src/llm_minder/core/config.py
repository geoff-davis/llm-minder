"""Configuration management for batch processor."""

from __future__ import annotations

import inspect
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Literal

from .._internal.input_validation import suggest_keyword_errors

if TYPE_CHECKING:
    from ..attempt_admission import AttemptAdmission
    from ..budget import AttemptUsage
    from ..token_estimation import TokenEstimator

logger = logging.getLogger(__name__)


def _validate_number(value: object, *, name: str, integer: bool = False) -> None:
    """Reject non-numeric/non-finite values before field-specific bounds."""
    if integer:
        from ..token_estimation import _non_negative_integer

        # Existing field-specific messages handle negative integers.
        if not isinstance(value, int) or isinstance(value, bool):
            _non_negative_integer(value, name=name)
    elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number (got {value!r})")


@dataclass(kw_only=True)
class RetryConfig:
    """Configuration for retry behavior.

    ``max_attempts`` bounds retries for *content/transport* failures (validation
    errors, timeouts, connection errors, generic 5xx). **Rate-limit errors are
    exempt from this budget**: a 429 / quota / coordinated-cooldown signal is a
    "wait and try again", not a failed attempt, so it does not consume an
    ``attempt`` — the same logical ``attempt`` number is retried after the
    cooldown. Rate-limit retries are instead bounded separately by
    ``max_rate_limit_retries`` (a backstop against an endpoint that throttles
    forever). This keeps model-escalation strategies (which key behavior off the
    attempt number) from escalating just because the endpoint was busy.

    ``jitter`` randomizes each backoff wait so items that failed together don't
    retry together. ``True`` or ``"equal"`` (the default) waits a random 50-100%
    of the computed backoff. ``"full"`` waits a random 0-100%, which spreads
    retries further at the cost of some retrying almost at once. ``False``
    waits exactly the computed backoff.
    """

    max_attempts: int = 3
    initial_wait: float = 1.0
    max_wait: float = 60.0
    exponential_base: float = 2.0
    jitter: bool | Literal["equal", "full"] = True
    # Max times a single item may be retried after a rate-limit/cooldown without
    # consuming its max_attempts budget. 0 = rate limits immediately count as
    # failures. Exceeding it fails the item with a clear "exceeded N rate-limit
    # retries" error.
    max_rate_limit_retries: int = 20

    def __post_init__(self) -> None:
        """Validate configuration on construction."""
        self.validate()

    def validate(self) -> None:
        """Validate retry configuration."""
        for name in ("max_attempts", "max_rate_limit_retries"):
            _validate_number(getattr(self, name), name=name, integer=True)
        for name in ("initial_wait", "max_wait", "exponential_base"):
            _validate_number(getattr(self, name), name=name)
        if isinstance(self.jitter, str) and self.jitter not in ("equal", "full"):
            raise ValueError(
                f"jitter must be True, False, 'equal' or 'full' (got {self.jitter!r})."
            )
        if self.max_attempts < 1:
            raise ValueError(
                f"max_attempts must be >= 1 (got {self.max_attempts}). "
                f"Set retry.max_attempts to a positive integer."
            )
        if self.max_rate_limit_retries < 0:
            raise ValueError(
                f"max_rate_limit_retries must be >= 0 (got {self.max_rate_limit_retries}). "
                f"Set retry.max_rate_limit_retries to 0 (rate limits fail immediately) "
                f"or a positive integer."
            )
        if self.initial_wait <= 0:
            raise ValueError(
                f"initial_wait must be > 0 (got {self.initial_wait}). "
                f"Set retry.initial_wait to a positive number in seconds."
            )
        if self.max_wait < self.initial_wait:
            raise ValueError(
                f"max_wait must be >= initial_wait (got max_wait={self.max_wait}, initial_wait={self.initial_wait}). "
                f"Set retry.max_wait to be at least as large as retry.initial_wait."
            )
        if self.exponential_base < 1:
            raise ValueError(
                f"exponential_base must be >= 1 (got {self.exponential_base}). "
                f"Set retry.exponential_base to 1.0 or higher (typical values: 2.0-3.0)."
            )


_DEFAULT_MAX_COOLDOWN_SECONDS = 600.0


@dataclass(kw_only=True)
class RateLimitConfig:
    """Configuration for rate limit handling."""

    cooldown_seconds: float = 300.0
    slow_start_items: int = 50
    slow_start_initial_delay: float = 2.0
    slow_start_final_delay: float = 0.1
    backoff_multiplier: float = 1.5  # Increase cooldown on repeated rate limits
    # Cap on the exponentially-backed-off cooldown (cooldown_seconds *
    # backoff_multiplier^n never exceeds this).
    max_cooldown_seconds: float = _DEFAULT_MAX_COOLDOWN_SECONDS
    # Opt-in (#335): when the provider's error carries a retry delay (Retry-After,
    # Gemini RetryInfo), use it as the cooldown instead of only as a floor. The
    # cooldown is the delay plus a margin of max(0.5s, 10%), multiplied by
    # backoff_multiplier for each consecutive rate limit, and kept within
    # [min_cooldown_seconds, max_cooldown_seconds]. Without a server delay the
    # strategy's cooldown applies as usual.
    honor_server_retry_delay: bool = False
    # Lower bound on a cooldown taken from a server delay. Ignored unless
    # honor_server_retry_delay is set; then it must not exceed max_cooldown_seconds.
    min_cooldown_seconds: float = 1.0

    def __post_init__(self) -> None:
        """Validate configuration on construction."""
        for name in ("cooldown_seconds", "max_cooldown_seconds"):
            _validate_number(getattr(self, name), name=name)
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        # The cap applies to the *escalated* cooldown, so it can never sit
        # below the base cooldown — lift it to match rather than rejecting
        # the config. This must be an unconditional, idempotent lift (not an
        # error, and not gated on the cap equaling its default) because
        # dataclasses.replace() re-runs __post_init__ on the *resolved*
        # values of the source config: a previously lifted cap no longer
        # equals the default and is indistinguishable from an explicit one.
        # Warn when the lift overrides a value the user plausibly set.
        if self.max_cooldown_seconds < self.cooldown_seconds:
            if self.max_cooldown_seconds != _DEFAULT_MAX_COOLDOWN_SECONDS:
                logger.warning(
                    f"max_cooldown_seconds ({self.max_cooldown_seconds}) is below "
                    f"cooldown_seconds ({self.cooldown_seconds}); lifting the cap to "
                    f"match. Set max_cooldown_seconds >= cooldown_seconds to silence."
                )
            self.max_cooldown_seconds = self.cooldown_seconds
        self.validate()

    def validate(self) -> None:
        """Validate rate limit configuration."""
        _validate_number(self.slow_start_items, name="slow_start_items", integer=True)
        for name in (
            "cooldown_seconds",
            "slow_start_initial_delay",
            "slow_start_final_delay",
            "backoff_multiplier",
            "max_cooldown_seconds",
        ):
            _validate_number(getattr(self, name), name=name)
        if self.max_cooldown_seconds < 0:
            raise ValueError("max_cooldown_seconds must be >= 0")
        if self.cooldown_seconds < 0:
            raise ValueError(
                f"cooldown_seconds must be >= 0 (got {self.cooldown_seconds}). "
                f"Set rate_limit.cooldown_seconds to a non-negative number."
            )
        if self.slow_start_items < 0:
            raise ValueError(
                f"slow_start_items must be >= 0 (got {self.slow_start_items}). "
                f"Set rate_limit.slow_start_items to 0 to disable or a positive number."
            )
        if self.slow_start_initial_delay < self.slow_start_final_delay:
            raise ValueError(
                f"slow_start_initial_delay must be >= slow_start_final_delay "
                f"(got initial={self.slow_start_initial_delay}, final={self.slow_start_final_delay}). "
                f"The delay should decrease during slow start, not increase."
            )
        if self.backoff_multiplier < 1.0:
            raise ValueError(
                f"backoff_multiplier must be >= 1.0 (got {self.backoff_multiplier}). "
                f"Set rate_limit.backoff_multiplier to 1.0 (no increase) or higher (typical: 1.5-2.0)."
            )
        # No max_cooldown_seconds >= cooldown_seconds check here: __post_init__
        # lifts the cap unconditionally, so the invariant holds by construction.
        if not isinstance(self.honor_server_retry_delay, bool):
            raise ValueError(
                f"honor_server_retry_delay must be a bool (got {self.honor_server_retry_delay!r})"
            )
        _validate_number(self.min_cooldown_seconds, name="min_cooldown_seconds")
        if self.min_cooldown_seconds < 0:
            raise ValueError(f"min_cooldown_seconds must be >= 0 (got {self.min_cooldown_seconds})")
        # Checked after __post_init__'s lift of the cap, and never lifted itself: a
        # minimum above the cap is a contradiction, not a value to adjust. Only with
        # the option on, where the minimum applies; otherwise a config with a small
        # cap (cooldown_seconds=0, max_cooldown_seconds=0) would start failing.
        if self.honor_server_retry_delay and self.min_cooldown_seconds > self.max_cooldown_seconds:
            raise ValueError(
                f"min_cooldown_seconds ({self.min_cooldown_seconds}) must be <= "
                f"max_cooldown_seconds ({self.max_cooldown_seconds})."
            )
        if self.slow_start_final_delay < 0:
            raise ValueError(
                f"slow_start_final_delay must be >= 0 (got {self.slow_start_final_delay})."
            )


@dataclass(kw_only=True)
class StartupRampConfig:
    """Optional concurrency ramp applied when an execution host starts."""

    initial_concurrency: int = 1
    concurrency_step: int = 1
    ramp_interval_seconds: float = 1.0
    max_concurrency: int | None = None
    jitter_seconds: float = 0.0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate startup ramp configuration (run on construction); raises ``ValueError``."""
        for name in ("initial_concurrency", "concurrency_step", "max_concurrency"):
            if getattr(self, name) is not None:
                _validate_number(getattr(self, name), name=name, integer=True)
        for name in ("ramp_interval_seconds", "jitter_seconds"):
            _validate_number(getattr(self, name), name=name)
        if self.initial_concurrency < 1:
            raise ValueError("initial_concurrency must be >= 1")
        if self.concurrency_step < 1:
            raise ValueError("concurrency_step must be >= 1")
        if self.ramp_interval_seconds <= 0:
            raise ValueError("ramp_interval_seconds must be > 0")
        if self.max_concurrency is not None and self.max_concurrency < 1:
            raise ValueError("startup ramp max_concurrency must be >= 1 or None")
        if self.max_concurrency is not None and self.initial_concurrency > self.max_concurrency:
            raise ValueError("initial_concurrency must be <= max_concurrency")
        if self.jitter_seconds < 0:
            raise ValueError("jitter_seconds must be >= 0")


class AbortMode(str, Enum):
    """How a controlled batch abort treats provider calls already running."""

    DRAIN_ACTIVE = "drain_active"
    CANCEL_ACTIVE = "cancel_active"


@dataclass(kw_only=True)
class GuardrailConfig:
    """Optional deadlines, fail-fast policy, and a total token/cost budget.

    ``max_total_tokens`` and ``max_total_cost`` are soft caps on provider usage
    for one processor run. Usage is counted per physical provider attempt,
    including failed attempts and retries, as each attempt finishes; replayed
    results are not counted. Reaching a cap stops the run like a batch deadline:
    no new provider call starts, ``abort_mode`` decides whether calls already
    running drain or are cancelled, and unstarted items finish with
    ``batch_budget_exceeded``. Calls already running when the cap is reached can
    overshoot it; see the guardrails documentation for the bound.

    ``max_total_cost`` requires ``cost_function``, a synchronous callable that
    prices one :class:`~llm_minder.AttemptUsage`. A ``cost_function``
    without ``max_total_cost`` only tracks cost. Budgets apply to processor
    runs; ``call()``, ``call_result()`` and ``LLMCallPool`` reject them.

    ``max_provider_calls`` is a hard cap on physical provider attempts for one
    processor run: first tries, retries and rate-limit retries all count, and
    replayed results don't. It is checked before each call starts, so it can't
    be overshot, even with many workers. Once the cap is used up, the next attempt
    that needs a call is refused, and the run stops as ``budget_exceeded`` the
    same way a token or cost cap does. A run whose items all finish within the cap
    completes normally. Processor runs only, like budgets.

    ``admission`` (provisional) is an :class:`~llm_minder.AttemptAdmission` hook:
    an object whose synchronous ``admit(request)`` is called immediately before
    each provider attempt, after every other gate and the ``max_provider_calls``
    check, and whose ``settle(ticket, usage, success)`` is called exactly once for
    each admitted attempt. Raising :class:`~llm_minder.AdmissionRefused` from
    ``admit`` (or any other exception from ``admit`` or ``settle``) stops the run
    as ``admission_refused``; unfinished items end ``batch_admission_refused``.
    Processor runs only, like budgets.

    ``min_cache_hit_rate`` (provisional) stops the run when a cache group's hit
    rate falls below it. Each provider attempt that returns a result is counted
    under the ``cache_group`` in its metadata; the rate is cached over input
    tokens across the group's last ``cache_hit_window`` attempts that reported
    positive input, and a group isn't checked until that window is full. A trip
    ends the run as ``fail_fast`` with the termination category
    ``cache_hit_rate_below_floor``; unstarted items finish ``batch_aborted``.
    Processor runs only, like budgets. ``LLMCallPool`` uses ``cache_hit_window``
    for the rolling rate in ``cache_stats()``, without a floor.
    """

    total_timeout_per_item: float | None = None
    batch_timeout: float | None = None
    abort_on_error_categories: frozenset[str] = field(default_factory=frozenset)
    abort_mode: AbortMode = AbortMode.DRAIN_ACTIVE
    max_total_tokens: int | None = None
    max_total_cost: float | None = None
    cost_function: Callable[[AttemptUsage], float] | None = None
    max_provider_calls: int | None = None
    min_cache_hit_rate: float | None = None
    cache_hit_window: int = 50
    admission: AttemptAdmission | None = None

    def __post_init__(self) -> None:
        self.abort_mode = AbortMode(self.abort_mode)
        self.validate()

    def validate(self) -> None:
        """Validate guardrail configuration (run on construction).

        Raises ``ValueError``, or ``TypeError`` for a value of the wrong type.
        """
        for name, value in (
            ("total_timeout_per_item", self.total_timeout_per_item),
            ("batch_timeout", self.batch_timeout),
        ):
            if value is None:
                continue
            _validate_number(value, name=name)
            if value <= 0:
                raise ValueError(f"{name} must be finite and > 0 or None (got {value!r})")
        if isinstance(self.abort_on_error_categories, str):
            # A bare string (or one ErrorCategory member, which is a str) would
            # be iterated character by character and matched as a substring.
            raise TypeError(
                "abort_on_error_categories must be a collection of category strings, "
                f"not a single string (got {self.abort_on_error_categories!r}); "
                f"wrap it, e.g. frozenset({{{self.abort_on_error_categories!r}}})"
            )
        if any(
            not isinstance(category, str) or not category
            for category in self.abort_on_error_categories
        ):
            raise ValueError("abort_on_error_categories must contain only non-empty strings")
        if self.max_total_tokens is not None and (
            isinstance(self.max_total_tokens, bool)
            or not isinstance(self.max_total_tokens, int)
            or self.max_total_tokens <= 0
        ):
            raise ValueError(
                f"max_total_tokens must be a positive int or None (got {self.max_total_tokens!r})"
            )
        if self.max_total_cost is not None:
            _validate_number(self.max_total_cost, name="max_total_cost")
            if self.max_total_cost <= 0:
                raise ValueError(
                    f"max_total_cost must be finite and > 0 or None (got {self.max_total_cost!r})"
                )
        if self.max_provider_calls is not None and (
            isinstance(self.max_provider_calls, bool)
            or not isinstance(self.max_provider_calls, int)
            or self.max_provider_calls <= 0
        ):
            raise ValueError(
                "max_provider_calls must be a positive int or None "
                f"(got {self.max_provider_calls!r})"
            )
        if self.admission is not None:
            for method in ("admit", "settle"):
                hook = getattr(self.admission, method, None)
                if not callable(hook):
                    raise ValueError(
                        "admission must be an AttemptAdmission with callable admit() and "
                        f"settle() methods or None (got {self.admission!r}, which has no "
                        f"callable {method}())"
                    )
                if inspect.iscoroutinefunction(hook):
                    raise ValueError(
                        f"admission.{method}() must be synchronous (a plain def, not "
                        "async def): it runs on the event loop with no await between the "
                        "check and the provider call"
                    )
        if self.cost_function is not None and not callable(self.cost_function):
            raise ValueError("cost_function must be callable or None")
        if self.max_total_cost is not None and self.cost_function is None:
            raise ValueError("max_total_cost requires cost_function")
        if self.min_cache_hit_rate is not None:
            _validate_number(self.min_cache_hit_rate, name="min_cache_hit_rate")
            if not 0 <= self.min_cache_hit_rate <= 1:
                raise ValueError(
                    "min_cache_hit_rate must be between 0 and 1 or None "
                    f"(got {self.min_cache_hit_rate!r})"
                )
        if (
            isinstance(self.cache_hit_window, bool)
            or not isinstance(self.cache_hit_window, int)
            or self.cache_hit_window <= 0
        ):
            raise ValueError(
                f"cache_hit_window must be a positive int (got {self.cache_hit_window!r})"
            )

    @property
    def budget_configured(self) -> bool:
        """Whether a token cap, cost cap, or cost tracking is configured."""
        return (
            self.max_total_tokens is not None
            or self.max_total_cost is not None
            or self.cost_function is not None
        )


@dataclass(kw_only=True)
class ProcessorConfig:
    """Complete configuration for batch processor.

    All fields are keyword-only. ``describe_limits(config, strategy)`` shows the
    limits a configuration resolves to and where each value came from.

    Attributes:
        concurrency: One knob that sizes ``max_workers``, ``max_provider_concurrency``
            and the connection pool of built-in OpenAI-compatible models made by
            ``llm()`` or ``from_api_key()`` without ``max_connections``. Explicit
            values for any of those win.
        max_workers: Worker-pool size. Defaults to ``concurrency`` when that is set,
            else 5.
        max_provider_concurrency: Provider or client capacity. Attempts above it
            wait before ``strategy.execute()`` and its ``attempt_timeout``; when the
            strategy advertises ``max_concurrency``, the lower limit applies.
        attempt_timeout: Seconds allowed for each ``execute()`` attempt, not for the
            whole item (default 120). For a whole-item deadline use
            ``GuardrailConfig.total_timeout_per_item``.
        retry: Retry budgets and backoff (``RetryConfig``).
        rate_limit: Cooldown after a rate limit (``RateLimitConfig``).
        max_requests_per_minute: Proactive request quota per quota scope; ``None``
            disables it.
        max_tokens_per_minute: Proactive token quota per quota scope; needs a
            ``token_estimator`` or a strategy that estimates tokens.
        token_estimator: Estimates the tokens a request reserves against
            ``max_tokens_per_minute``.
        quota_burst_seconds: Bucket size for the per-minute quotas, in seconds of
            quota; ``None`` keeps a full minute.
        startup_ramp: Optional cold-start ramp (``StartupRampConfig``); ``None``
            starts at full concurrency.
        guardrails: Item and batch deadlines, token, cost and provider-call caps, and
            fail-fast categories (``GuardrailConfig``).
        max_queue_size: Bound on accepted input waiting for workers; 0 is unbounded.
            With ``add_work()`` before ``process_all()``, a positive bound must cover
            every item added, or ``add_work()`` raises ``ValueError``.
        max_result_queue_size: Bound on finished results waiting for a streaming
            consumer; 0 is unbounded. A positive value makes workers wait for a slow
            consumer.
        post_processor_timeout: How long a worker waits for a post-processor on
            one result (default 90). On timeout the error is logged, the item's
            result is unchanged, and the worker moves on. Cancelling the wait
            can't stop a synchronous post-processor's thread, and
            ``process_all()`` waits for that thread before returning.
        concurrent_post_processing: When ``True``, post-processors run as background
            tasks, at most ``max_workers`` at once, so a slow one doesn't hold up a
            worker. They then no longer run in completion order and may overlap.
            ``process_all()`` still waits for all of them. Default ``False``: inline,
            in completion order.
        progress_interval: Log a progress line every N items.
        progress_callback_timeout: Seconds before a ``progress_callback`` call's
            task is cancelled, with a warning (default 5); ``None`` disables the
            timeout. Workers never wait for progress callbacks, but batch
            completion does: ``process_all()`` waits for every live callback and
            callback thread before it returns, so with ``None`` a slow async
            callback delays completion. Cancelling can't stop a synchronous
            callback already running in a thread.
        progress_refresh_interval_seconds: Minimum time between redraws of the
            bundled ``progress=True`` bar. Custom callbacks still run per item.
        dry_run: Skip provider calls and admission, and return each strategy's
            ``dry_run()`` output instead; for checking a configuration.
    """

    # Worker-pool size. None means "not passed": resolved in __post_init__ to
    # `concurrency` when that knob is set, else the historical default of 5 —
    # always an int afterwards. An explicit value overrides the derived one.
    max_workers: int | None = None
    # Timeout for user-supplied post-processor functions (seconds).
    # Post-processors may do database/IO work; leave generous but bounded.
    # This is the single source of truth — it is threaded into
    # _run_post_processor and governs the wait directly (no hidden inner cap).
    post_processor_timeout: float = 90.0
    # When True, post-processors run as tracked background tasks (bounded by a
    # semaphore of size max_workers) instead of inline, so a slow post-processor
    # doesn't cap worker throughput. Trade-off: post-processors no longer run in
    # item-completion order, and may overlap. process_all() still awaits every
    # outstanding post-processor before returning. Default False (inline, ordered).
    concurrent_post_processing: bool = False

    retry: RetryConfig = field(default_factory=RetryConfig)
    rate_limit: RateLimitConfig = field(default_factory=RateLimitConfig)

    # Proactive rate limiting (prevents hitting rate limits)
    max_requests_per_minute: float | None = None  # None = no proactive limit

    # Progress reporting
    progress_interval: int = 10  # Log every N items
    progress_callback_timeout: float | None = 5.0  # Timeout for progress callback (seconds)

    # Queue management.
    # 0 = unlimited (recommended). A positive bound must be >= the total number
    # of items you add_work() before process_all(): workers only start in
    # process_all() and add_work() is rejected once processing begins, so a
    # bounded queue cannot drain while you are still adding work. add_work()
    # raises ValueError (rather than blocking forever) if the bound is reached.
    max_queue_size: int = 0

    # Dry-run mode (for testing configuration without making API calls)
    dry_run: bool = False

    # Optional explicit provider/client capacity. Attempts above this limit
    # wait before strategy.execute() and its attempt_timeout; when the
    # strategy advertises max_concurrency, the lower limit applies.
    max_provider_concurrency: int | None = None

    # Optional cold-start ramp; None preserves immediate full concurrency.
    startup_ramp: StartupRampConfig | None = None

    # End-to-end item/batch deadlines and opt-in fail-fast behavior; defaults
    # preserve pre-guardrail semantics.
    guardrails: GuardrailConfig = field(default_factory=GuardrailConfig)

    # Timeout applied to EACH execute() attempt (seconds), enforced via
    # asyncio.wait_for() around the strategy call. This is per-attempt, NOT a
    # total budget across retries: with retry.max_attempts=3 a single item can
    # legitimately spend up to ~3 × attempt_timeout in execute() time (plus any
    # backoff waits between attempts). Size it for one slow call, not the whole
    # retry chain; for a whole-item budget use
    # GuardrailConfig.total_timeout_per_item. Renamed from timeout_per_item in
    # v0.20.0 (the old name was removed in 1.0); None means "not passed" and
    # resolves to the 120.0 default in __post_init__, so it is always a float
    # afterwards.
    attempt_timeout: float | None = None

    # Single concurrency knob (issue #97). When set, coherently sizes
    # every alignment-sensitive limit that is not explicitly configured:
    #
    # - max_workers (worker-pool size)
    # - max_provider_concurrency (provider-capacity admission)
    # - the httpx connection pool on built-in OpenAI-compatible models created
    #   via the llm() factory / from_api_key without an explicit
    #   max_connections (resized by the execution surface at batch start)
    #
    # Explicit values for any individual knob override the derived ones; the
    # capacity warning fires only on a real contradiction (an explicit client
    # capacity smaller than the requested concurrency), not on an override.
    concurrency: int | None = None

    # Maximum completed WorkItemResult objects waiting for a streaming
    # consumer. 0 preserves the
    # historical unbounded handoff; a positive value applies backpressure to
    # workers after execution, checkpointing, and terminal bookkeeping.
    max_result_queue_size: int = 0

    # Minimum time between terminal renders for the bundled ``progress=True``
    # reporter. Custom progress callbacks remain per-item and are unaffected.
    progress_refresh_interval_seconds: float = 0.1

    # Per-quota-scope proactive token admission. TPM is disabled unless a
    # positive integer is supplied.
    max_tokens_per_minute: int | None = None
    token_estimator: TokenEstimator | None = None
    # None preserves the historical full-minute token bucket.
    quota_burst_seconds: float | None = None

    def __post_init__(self) -> None:
        """Resolve defaults and derived knobs, then validate."""
        # Which values this method filled in, and why, for describe_limits()
        # (#319). After this point an explicit value and a resolved one look the
        # same; a later assignment that changes a value makes it explicit.
        derived: dict[str, tuple[object, str]] = {}
        if self.attempt_timeout is None:
            self.attempt_timeout = 120.0
        # Derive unset knobs from the single concurrency knob (explicit values
        # win; see the concurrency field comment).
        if self.concurrency is not None:
            if self.max_workers is None:
                self.max_workers = self.concurrency
                derived["max_workers"] = (self.max_workers, "derived from concurrency")
            if self.max_provider_concurrency is None:
                self.max_provider_concurrency = self.concurrency
                derived["max_provider_concurrency"] = (
                    self.max_provider_concurrency,
                    "derived from concurrency",
                )
        if self.max_workers is None:
            self.max_workers = 5
            derived["max_workers"] = (self.max_workers, "default")
        self._derived_limits = derived
        self.validate()

    def validate(self) -> None:
        """Validate complete configuration."""
        for name in (
            "concurrency",
            "max_workers",
            "max_provider_concurrency",
            "progress_interval",
            "max_queue_size",
            "max_result_queue_size",
            "max_tokens_per_minute",
        ):
            value = getattr(self, name)
            if value is not None:
                _validate_number(value, name=name, integer=True)
        for name in (
            "attempt_timeout",
            "post_processor_timeout",
            "progress_callback_timeout",
            "progress_refresh_interval_seconds",
            "quota_burst_seconds",
        ):
            value = getattr(self, name)
            if value is not None:
                _validate_number(value, name=name)
        if self.quota_burst_seconds is not None and self.quota_burst_seconds <= 0:
            raise ValueError("quota_burst_seconds must be finite and > 0 or None")
        if self.concurrency is not None and self.concurrency < 1:
            raise ValueError(
                f"concurrency must be >= 1 or None (got {self.concurrency}). "
                f"Set config.concurrency to a positive integer (typical: 5-50)."
            )
        if self.max_workers is None or self.max_workers < 1:
            raise ValueError(
                f"max_workers must be >= 1 (got {self.max_workers}). "
                f"Set config.max_workers to a positive integer (typical: 5-20)."
            )
        if self.max_provider_concurrency is not None and self.max_provider_concurrency < 1:
            raise ValueError(
                "max_provider_concurrency must be >= 1 or None "
                f"(got {self.max_provider_concurrency})."
            )
        if self.startup_ramp is not None:
            self.startup_ramp.validate()
        self.guardrails.validate()
        if self.attempt_timeout is not None and self.attempt_timeout <= 0:
            raise ValueError(
                f"attempt_timeout must be > 0 (got {self.attempt_timeout}). "
                f"Set config.attempt_timeout to a positive number in seconds (typical: 60-300)."
            )
        if self.post_processor_timeout <= 0:
            raise ValueError(
                f"post_processor_timeout must be > 0 (got {self.post_processor_timeout}). "
                f"Set config.post_processor_timeout to a positive number in seconds (typical: 30-120)."
            )
        if self.progress_interval < 1:
            raise ValueError(
                f"progress_interval must be >= 1 (got {self.progress_interval}). "
                f"Set config.progress_interval to a positive integer."
            )
        if self.progress_callback_timeout is not None and self.progress_callback_timeout <= 0:
            raise ValueError(
                f"progress_callback_timeout must be > 0 (got {self.progress_callback_timeout}). "
                f"Set config.progress_callback_timeout to None to disable or a positive number of seconds."
            )
        if self.max_queue_size < 0:
            raise ValueError(
                f"max_queue_size must be >= 0 (got {self.max_queue_size}). "
                f"Set config.max_queue_size to 0 for unlimited, or a positive number to limit queue size."
            )
        if (
            isinstance(self.max_result_queue_size, bool)
            or not isinstance(self.max_result_queue_size, int)
            or self.max_result_queue_size < 0
        ):
            raise ValueError(
                "max_result_queue_size must be a non-negative integer "
                f"(got {self.max_result_queue_size!r}). Set it to 0 for unlimited, "
                "or a positive integer to bound completed results waiting for a consumer."
            )
        if (
            isinstance(self.progress_refresh_interval_seconds, bool)
            or not isinstance(self.progress_refresh_interval_seconds, (int, float))
            or not math.isfinite(self.progress_refresh_interval_seconds)
            or self.progress_refresh_interval_seconds <= 0
        ):
            raise ValueError(
                "progress_refresh_interval_seconds must be finite and > 0 "
                f"(got {self.progress_refresh_interval_seconds!r})."
            )
        if self.max_requests_per_minute is not None:
            try:
                _validate_number(self.max_requests_per_minute, name="max_requests_per_minute")
                if self.max_requests_per_minute <= 0:
                    raise ValueError
            except ValueError:
                raise ValueError(
                    "max_requests_per_minute must be > 0 or None (and finite when set) "
                    f"(got {self.max_requests_per_minute!r}). Set it to None to disable "
                    "proactive rate limiting, or a positive number (including fractional RPM)."
                ) from None
        if self.max_tokens_per_minute is not None and (
            isinstance(self.max_tokens_per_minute, bool)
            or not isinstance(self.max_tokens_per_minute, int)
            or self.max_tokens_per_minute <= 0
        ):
            raise ValueError(
                "max_tokens_per_minute must be a positive integer or None "
                f"(got {self.max_tokens_per_minute!r}). Set it to None to disable "
                "proactive token admission."
            )
        if self.token_estimator is not None and not callable(self.token_estimator):
            raise TypeError("token_estimator must be callable or None")

        # Validate nested configs first
        self.retry.validate()
        self.rate_limit.validate()

        # Cross-field validations
        if self.max_queue_size > 0 and self.max_queue_size < self.max_workers:
            logger.warning(
                f"max_queue_size ({self.max_queue_size}) is less than max_workers ({self.max_workers}). "
                f"This may cause workers to starve waiting for work. "
                f"Consider setting max_queue_size >= max_workers or 0 for unlimited."
            )

        # Note: attempt_timeout is a PER-ATTEMPT limit enforced around each
        # strategy.execute() call; between-attempt retry waits happen outside
        # it, so no cross-validation between the two is meaningful. (Earlier
        # versions warned when the per-attempt timeout was smaller than
        # cumulative retry waits — that comparison was conceptually wrong and
        # confusing.)

        # ``max_requests_per_minute`` is a throughput limit while
        # ``max_workers`` is a concurrency limit. Comparing them requires an
        # expected request duration, which ProcessorConfig does not have. A
        # deliberately low RPM is therefore valid and quiet; the admission
        # gate will pace workers as configured (issue #147).


# Keyword-checking wrapper: unknown or removed keywords get a suggestion.
ProcessorConfig.__init__ = suggest_keyword_errors(  # type: ignore[method-assign]  # ty: ignore[invalid-assignment]
    ProcessorConfig.__init__
)
