# Batch LLM Examples

This directory contains example scripts demonstrating how to use the `llm-minder` package.

## Running Examples

### Setup

First, install the package:

```bash
# If developing locally
uv pip install -e ..

# If installed from PyPI
uv pip install llm-minder
```

### What each example needs

The [examples index](../docs/examples/index.md) lists every script here: what it shows, the extra it needs, and
whether it needs an API key. These run without one: `example_callable_application.py`,
`example_cooldown_resume.py`, `example_prompt_caching.py`, `example_single_call.py`, `example_call_pool.py`,
`example_context_manager.py`, the `MockAgent` part of `example.py`, and `benchmark_worker_overhead.py`.

### Run Examples

```bash
python example_callable_application.py
```

## What's Included

### Quickstart assets

The [no-key Colab notebook](https://colab.research.google.com/github/geoff-davis/llm-minder/blob/main/notebooks/llm_minder_quickstart.ipynb)
shows coalesced progress, item-local retry feedback, a terminal failure,
`BatchResult.summary()`, and checkpoint replay. The README terminal animation
is rendered from `example_cooldown_resume.py`; see
[`docs/terminal-demo.md`](../docs/terminal-demo.md) for regeneration.

### `example_cooldown_resume.py`

No API key needed. A fake client returns one 429, so all five workers pause for
the cooldown and then ramp back up. The run is cancelled partway, as if the
process were killed; a second run with `ResumePolicy.REUSE_SUCCESSES` replays
the checkpointed items from the JSONL file and calls the client only for the rest.

### `example_callable_application.py`

The flagship embedded-application example is fully local and needs no API key.
It wraps a fake existing async gateway client with `CallableStrategy`, streams a
paginated database-style source through bounded input and completed-result
handoffs, writes results to an async transactional sink, retains billed tokens
from validation failures, keeps retry feedback private per item, checkpoints
before publication, and performs a second run with zero live calls through
compatible replay.

### `example_prompt_caching.py`

Prompt-cache monitoring with a fake caching client and no API key. A processor run
whose "classify" job loses its cache midway stops on the cache hit-rate floor; a call
pool saves its `CacheGroupTracker` and a second pool continues from it; and a tracker
is rebuilt from finished results. See `docs/prompt-caching.md`.

### `example_production_resume.py`

A production-oriented OpenAI run with versioned JSONL checkpoints, compatible
success replay, stable collected-result ordering, item and batch deadlines, and
category-based fail-fast behavior. Run it twice with the same inputs to see
successful results replayed without another provider call.

### `example.py`

Comprehensive examples demonstrating:

1. **Simple Batch Processing** - Basic parallel processing with multiple workers
2. **Context and Post-Processing** - Using context data and post-processing hooks
3. **Error Handling** - Handling timeouts and failures gracefully
4. **Testing with MockAgent** - Testing without making real API calls

Each example is self-contained and includes detailed comments. Only example 4 runs
by default; examples 1-3 are commented out in `main()` because they need a Gemini
API key.

Output from example 1 looks like this:

```text
================================================================================
EXAMPLE 1: Simple Batch Processing (New API)
================================================================================
Processed 5 items:
  Succeeded: 5
  Failed: 0
  Total tokens: 1,234
  ✓ Pride and Prejudice: Pride and Prejudice - Romance
  ✓ 1984: Nineteen Eighty-Four - Dystopian Fiction
  ...
```

### `example_gemini_grounding.py`

Grounded Gemini batches: requests the `google_search` tool via
`generation_config` and reads web citations back through the typed views
(`result.grounding.sources` / `.queries`) — no custom strategy or extractor
needed. Requires `llm-minder[gemini]` and a `GOOGLE_API_KEY`.

### `example_embeddings.py`

Batch embedding generation with OpenAI (`text-embedding-3-small`) and
Gemini (`gemini-embedding-2`) via custom strategies — the framework has no
built-in embedding support, but `LLMCallStrategy` is generic over its
output type, so a strategy can return vectors and still get the worker
pool, rate-limit coordination, and retries. Each work item carries a
JSON-encoded *chunk* of texts (embedding APIs accept many inputs per
request). Runs whichever provider has an SDK + API key available.

### Everything else

Single calls and the shared call pool, the built-in providers, retry and escalation patterns, and the benchmark
with its tooling are described in the [examples index](../docs/examples/index.md).

Each script's module docstring covers its own setup.

## Tips

- Start with `example_callable_application.py`; it needs no extras or API key.
- Size runs with `concurrency=` and `attempt_timeout`; see the
  [Choosing Your Limits guide](../docs/choosing-your-limits.md).
- Check the `BatchResult.summary()` or metrics output to monitor performance.
