# All Examples

Every script in the
[`examples/` directory](https://github.com/geoff-davis/llm-minder/tree/main/examples), what it shows and what it
needs. Each script's module docstring covers its own setup. Install the package (`pip install llm-minder`, plus the
extra named below) and run a script with `python examples/<script>`.

`GEMINI_API_KEY` works in place of `GOOGLE_API_KEY`. Most scripts that need a key print a message and exit when it
isn't set. A test checks that every script in `examples/` is listed here.

## No API key needed

Start with `example_callable_application.py`: it needs no extra and no key.

| Script | What it shows | Extra |
| --- | --- | --- |
| [`example_callable_application.py`][callable] | Wrapping an existing async client with `CallableStrategy`: bounded streaming from a paginated source, a transactional sink, billed tokens kept from validation failures, and a replayed second run | none |
| [`example_cooldown_resume.py`][cooldown] | One 429 pauses every worker for a coordinated cooldown; a cancelled run resumes with `ResumePolicy.REUSE_SUCCESSES` from its JSONL checkpoint | none |
| [`example_prompt_caching.py`][caching] | Prompt-cache monitoring: the cache hit-rate floor, saving and restoring a `CacheGroupTracker`, rebuilding one from results | none |
| [`example_single_call.py`][single] | `call()` and `call_result()`: one request with retries, cooldowns and token accounting, no queue or workers | `pydantic-ai` (uses `MockAgent`) |
| [`example_call_pool.py`][pool] | `LLMCallPool`, created once and shared by concurrent handlers, with one concurrency limit and one coordinated cooldown | `pydantic-ai` (uses `MockAgent`) |
| [`example_context_manager.py`][context] | `ParallelBatchProcessor` as an async context manager, for automatic cleanup | `pydantic-ai` (uses `MockAgent`) |
| [`example.py`][basic] | Batch basics: context and post-processing, error handling, testing with `MockAgent`. Only the `MockAgent` example runs by default; the others need `GOOGLE_API_KEY` | `pydantic-ai` |
| [`benchmark_worker_overhead.py`][overhead] | The worker loop's per-item overhead against a 5 ms fake call (tooling, see the [production checklist](../production-checklist.md)) | none |

## Calls a provider

| Script | What it shows | Extra | API key |
| --- | --- | --- | --- |
| [`example_openai.py`][openai] | `OpenAIModel` and `OpenAIStrategy` on the Responses API | `openai` | `OPENAI_API_KEY` |
| [`example_production_resume.py`][production] | Versioned JSONL checkpoints, replay of successes, item and batch deadlines, category-based fail-fast | `openai` | `OPENAI_API_KEY` |
| [`example_openrouter.py`][openrouter] | A cross-provider batch through `OpenRouterModel`, and Anthropic prompt caching with `cache_control` | `openrouter` | `OPENROUTER_API_KEY` |
| [`example_deepseek.py`][deepseek] | `DeepSeekModel`, including its cache-hit token counts | `deepseek` | `DEEPSEEK_API_KEY` |
| [`example_gemini_direct.py`][gemini-direct] | `GeminiStrategy` with a higher temperature on each retry | `gemini` | `GOOGLE_API_KEY` |
| [`example_gemini_grounding.py`][grounding] | Grounded batches with the `google_search` tool, read back through `result.grounding` | `gemini` | `GOOGLE_API_KEY` |
| [`example_gemini_smart_retry.py`][smart-retry] | On a validation error, telling the model which fields were valid and asking it to fix the rest | `gemini` | `GOOGLE_API_KEY` |
| [`example_smart_model_escalation.py`][smart-escalation] | Escalating to a stronger model only after validation failures; rate limits retry on the same model | `gemini` | `GOOGLE_API_KEY` |
| [`example_model_escalation.py`][escalation] | A simpler three-model escalation chain | `gemini` | `GOOGLE_API_KEY` |
| [`example_llm_strategies.py`][strategies] | The built-in strategies: `PydanticAIStrategy`, and `GeminiStrategy` with `GeminiModel` and `GeminiCachedModel` (context caching) | `gemini`, `pydantic-ai` | `GOOGLE_API_KEY` |
| [`example_embeddings.py`][embeddings] | Batch embeddings through custom strategies, one chunk of texts per work item | `openai` and/or `gemini` | `OPENAI_API_KEY` and/or `GOOGLE_API_KEY` |
| [`example_anthropic.py`][anthropic] | `AnthropicModel` and `AnthropicStrategy` on the Messages API | `anthropic` | `ANTHROPIC_API_KEY` |
| [`example_langchain.py`][langchain] | Custom strategies over LangChain runnables, including a small RAG pipeline | none (see its docstring) | `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` |

## Benchmark

See the [benchmark walkthrough](benchmark-walkthrough.md) and [benchmarks](../benchmarks.md).

| Script | What it shows | Extra | API key |
| --- | --- | --- | --- |
| [`example_batch_benchmark.py`][benchmark] | The GSM8K benchmark: a model bake-off, a wall-time race, and a `--throughput` comparison with hand-written `asyncio.gather` pools | `deepseek`, `gemini`, `openai` | per provider, see the walkthrough |
| [`download_gsm8k.py`][download] | One-time download of the GSM8K test split the benchmark reads (tooling) | none | none |
| [`generate_benchmark_charts.py`][charts] | Turns the benchmark's JSON into the charts on the benchmarks page (tooling) | `docs` dependency group (matplotlib) | none |
| [`peek_outputs.py`][peek] | Full responses from each provider for a few GSM8K problems, to compare verbosity (tooling) | `deepseek` and/or `gemini` | `DEEPSEEK_API_KEY` and/or `GOOGLE_API_KEY` |

[callable]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_callable_application.py
[cooldown]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_cooldown_resume.py
[caching]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_prompt_caching.py
[single]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_single_call.py
[pool]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_call_pool.py
[context]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_context_manager.py
[basic]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example.py
[overhead]: https://github.com/geoff-davis/llm-minder/blob/main/examples/benchmark_worker_overhead.py
[openai]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_openai.py
[production]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_production_resume.py
[openrouter]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_openrouter.py
[deepseek]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_deepseek.py
[gemini-direct]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_gemini_direct.py
[grounding]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_gemini_grounding.py
[smart-retry]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_gemini_smart_retry.py
[smart-escalation]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_smart_model_escalation.py
[escalation]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_model_escalation.py
[strategies]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_llm_strategies.py
[embeddings]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_embeddings.py
[anthropic]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_anthropic.py
[langchain]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_langchain.py
[benchmark]: https://github.com/geoff-davis/llm-minder/blob/main/examples/example_batch_benchmark.py
[download]: https://github.com/geoff-davis/llm-minder/blob/main/examples/download_gsm8k.py
[charts]: https://github.com/geoff-davis/llm-minder/blob/main/examples/generate_benchmark_charts.py
[peek]: https://github.com/geoff-davis/llm-minder/blob/main/examples/peek_outputs.py
