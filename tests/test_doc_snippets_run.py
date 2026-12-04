"""Run the documentation snippets marked ``<!-- doc-snippet: run -->`` (#320).

``tests/test_doc_examples.py`` parses every snippet and checks its imports and hook signatures;
this module executes the marked ones. Each runs in a fresh namespace seeded with stand-ins for
the names the docs leave to the reader (``strategy``, ``prompts``, ``batch``, an
``existing_client`` ...), in a temporary working directory, with ``llm()`` returning a
``FakeStrategy`` and outbound sockets refused. No network access and no API keys are needed.

Top-level ``await`` and ``async for`` are allowed, as in an asyncio REPL. A snippet compiles
under its document's path with its real line numbers, so a failure's traceback points at the
Markdown line that raised.

The seeded names are the reader's own objects only. A marked snippet imports every
``llm_minder`` name it uses, so it still runs when copied on its own. A snippet that needs a
real provider, a file the reader supplies, or names this harness doesn't seed stays unmarked
and is parse-checked only.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import socket
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import llm_minder
from llm_minder import ArtifactIdentity, LLMWorkItem, ProcessorConfig, process_prompts
from llm_minder.testing import FakeStrategy
from tests.test_doc_examples import (
    ALL_SNIPPETS,
    DOC_FILES,
    REPO_ROOT,
    RUN_MARKER,
    Snippet,
    extract_snippets,
)

RUN_SNIPPETS = [s for s in ALL_SNIPPETS if s.run]

TOKENS = {"input_tokens": 12, "output_tokens": 4, "total_tokens": 16}


def _fake_strategy() -> FakeStrategy[str]:
    return FakeStrategy(
        lambda prompt: f"summary of {prompt!r}",
        token_usage=TOKENS,
        identity=ArtifactIdentity(provider="doc-fake", model="fake-model"),
    )


def _fake_llm(*args: Any, **kwargs: Any) -> FakeStrategy[str]:
    """Stands in for ``llm("provider:model", ...)``; ignores the provider."""
    return _fake_strategy()


class _ExistingClient:
    """The application's own SDK client in the ``CallableStrategy`` examples."""

    async def generate(self, prompt: str, *, timeout: float | None = None) -> SimpleNamespace:
        return SimpleNamespace(
            text=f"generated: {prompt}",
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4, total_tokens=16),
            route="primary",
        )


class _Repository:
    """The document store in the streaming examples."""

    def __init__(self) -> None:
        self.saved: list[Any] = []

    async def iter_documents(self, *, page_size: int) -> AsyncIterator[SimpleNamespace]:
        for n in range(3):
            yield SimpleNamespace(id=f"doc-{n}", text=f"text of document {n}")

    async def save_result(self, result: Any) -> None:
        self.saved.append(result)


class _Metrics:
    def __init__(self) -> None:
        self.gauges: dict[str, float] = {}

    def gauge(self, name: str, value: float) -> None:
        self.gauges[name] = value


async def _database_prompt_source() -> AsyncIterator[tuple[str, str]]:
    for n in range(3):
        yield f"row-{n}", f"Summarize row {n}"


async def _namespace() -> dict[str, Any]:
    """The names the docs assume the reader already has."""
    strategy = _fake_strategy()
    identity = ArtifactIdentity(provider="openai", model="gpt-6-luna", prompt_version="doc-v1")
    prompts = ["Summarize document A", "Summarize document B", "Summarize document C"]
    saved: list[Any] = []

    async def save_result(result: Any) -> None:
        saved.append(result)

    return {
        "__name__": "__doc_snippet__",
        "strategy": strategy,
        "identity": identity,
        "prompts": prompts,
        "config": ProcessorConfig(concurrency=4),
        "batch": await process_prompts(strategy, prompts),
        "existing_client": _ExistingClient(),
        "repository": _Repository(),
        "metrics": _Metrics(),
        "database_prompt_source": _database_prompt_source,
        "save_result": save_result,
        "work_item": LLMWorkItem(item_id="item-1", strategy=_fake_strategy(), prompt="hello"),
        "full_dataset": [f"Summarize item {n}" for n in range(20)],
        "current_input_rate": 1.25,
        "current_output_rate": 10.0,
        "current_cache_rate": 0.125,
    }


# Cleared so a snippet that builds a real provider model fails at construction, not with a call.
PROVIDER_KEY_VARIABLES = (
    "OPENAI_API_KEY",
    "OPENAI_ADMIN_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
)


def _refuse_network(*args: Any, **kwargs: Any) -> Any:
    raise OSError("doc snippets must not open network connections")


def run_snippet(snippet: Snippet, monkeypatch: pytest.MonkeyPatch, workdir: Path) -> None:
    monkeypatch.chdir(workdir)
    for variable in PROVIDER_KEY_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(llm_minder, "llm", _fake_llm)
    monkeypatch.setattr(socket, "create_connection", _refuse_network)
    monkeypatch.setattr(socket.socket, "connect", _refuse_network)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse_network)

    namespace = asyncio.run(_namespace())
    # Pad so the first code line keeps its line number in the document.
    source = "\n" * snippet.line + snippet.source
    code = compile(
        source,
        str(snippet.path.relative_to(REPO_ROOT)),
        "exec",
        flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT,
    )
    # A snippet with top-level await evaluates to a coroutine; one that calls asyncio.run()
    # itself runs here, outside any event loop.
    result = eval(code, namespace)
    if inspect.iscoroutine(result):
        asyncio.run(result)


# Each snippet finishes in milliseconds; a hang fails under the snippet's own label.
@pytest.mark.timeout(10)
@pytest.mark.parametrize("snippet", RUN_SNIPPETS, ids=lambda s: s.label)
def test_doc_snippet_runs(
    snippet: Snippet, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_snippet(snippet, monkeypatch, tmp_path)


def run_marker_mismatches(path: Path) -> list[str]:
    """Run markers that do not sit directly above a collected run snippet, and the reverse."""
    lines = path.read_text(encoding="utf-8").splitlines()
    markers = {n + 1 for n, line in enumerate(lines) if line.strip() == RUN_MARKER}
    collected = {s.line - 1 for s in extract_snippets(path) if s.run}
    return [f"{path.relative_to(REPO_ROOT)}:{n}" for n in sorted(markers ^ collected)]


def test_every_run_marker_maps_to_a_collected_snippet() -> None:
    """A marker the extractor does not collect would silently run nothing."""
    mismatched = [label for path in DOC_FILES for label in run_marker_mismatches(path)]
    assert not mismatched, f"{RUN_MARKER} must sit directly above a ```python fence: {mismatched}"


def test_starting_documents_are_marked() -> None:
    """The issue's starting set: every snippet in these documents runs."""
    for name in ("README.md", "docs/getting-started.md", "docs/testing.md"):
        snippets = extract_snippets(REPO_ROOT / name)
        unmarked = [s.label for s in snippets if not s.run]
        assert snippets and not unmarked, f"unmarked snippets in {name}: {unmarked}"


def test_failure_points_at_the_document_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text(
        f"Intro\n\n{RUN_MARKER}\n```python\nfrom llm_minder import process_prompts\n"
        "batch = await process_prompts(strategy, prompts)\n"
        "assert batch.no_such_attribute\n```\n",
        encoding="utf-8",
    )
    (snippet,) = extract_snippets(doc)
    assert snippet.run and snippet.line == 4
    monkeypatch.setattr("tests.test_doc_snippets_run.REPO_ROOT", tmp_path)
    with pytest.raises(AttributeError) as excinfo:
        run_snippet(snippet, monkeypatch, tmp_path)
    frame = excinfo.traceback[-1]
    assert (Path(str(frame.path)).name, frame.lineno + 1) == ("doc.md", 7)


def test_snippets_cannot_open_connections(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    snippet = Snippet(
        tmp_path / "net.md", 1, "import socket\nsocket.create_connection(('example.com', 80))"
    )
    monkeypatch.setattr("tests.test_doc_snippets_run.REPO_ROOT", tmp_path)
    with pytest.raises(OSError, match="must not open network connections"):
        run_snippet(snippet, monkeypatch, tmp_path)


def test_indented_marked_fence_is_collected_and_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A fence inside a list item (README's SQLite example) is collected, dedented and run."""
    doc = tmp_path / "doc.md"
    doc.write_text(
        f"- A list item:\n\n  {RUN_MARKER}\n  ```python\n  from llm_minder import process_prompts\n\n"
        "  if True:\n      raise LookupError('ran')\n  ```\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("tests.test_doc_snippets_run.REPO_ROOT", tmp_path)
    assert run_marker_mismatches(doc) == []
    (snippet,) = extract_snippets(doc)
    assert snippet.run and snippet.line == 4
    assert snippet.source.startswith("from llm_minder import process_prompts")
    with pytest.raises(LookupError) as excinfo:
        run_snippet(snippet, monkeypatch, tmp_path)
    assert excinfo.traceback[-1].lineno + 1 == 8


def test_marker_without_a_collected_fence_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text(f"{RUN_MARKER}\n\n```python\npass\n```\n", encoding="utf-8")
    monkeypatch.setattr("tests.test_doc_snippets_run.REPO_ROOT", tmp_path)
    assert run_marker_mismatches(doc) == ["doc.md:1"]
