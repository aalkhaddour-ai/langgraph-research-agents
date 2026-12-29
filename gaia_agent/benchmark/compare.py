"""Compare both investigation agents with native reasoning off and on (low).

Run `python -m gaia_agent.benchmark.compare --limit 1` for one question or
omit the limit for the full course set. Prefer a fresh local OpenAI key when
available. Use --process-key to skip the project loader entirely. Each
inference is checkpointed locally before the next one starts. Reusing the
same output resumes completed attempts, including errors. No submissions.
Use --report to inspect a checkpoint offline without reading credentials.
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic
from typing import Literal

import requests
from openai import AuthenticationError, OpenAIError
from pydantic import SecretStr

from .. import config
from ..agents.factory import create_agent
from ..agents.settings import AgentConfig
from ..models import model_errors
from ..tools.failures import ToolUnavailable
from ..tracing.llm_io import _public
from . import course

VARIANTS = [(agent, native) for agent in ("llm", "code") for native in (False, True)]
TOKENS = ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens")


def _safe(text: str, key: SecretStr | None = None) -> str:
    """Sanitize the few free-text fields in the report, including credential echoes."""
    if key:
        text = text.replace(key.get_secret_value(), "[redacted]")
    for setting in ("OPENAI_API_KEY", "BRAVE_SEARCH_API_KEY", "TAVILY_SEARCH_API_KEY", "HF_TOKEN"):
        secret = os.getenv(setting)
        if secret:
            text = text.replace(secret, "[redacted]")
    return _public(text)


def _outage(exc: Exception) -> dict:
    """Keep the failed capability and reason, never raw provider diagnostics."""
    if isinstance(exc, ToolUnavailable):
        return dict(status="tool_unavailable", failed_tool=exc.tool, tool_error_code=exc.code,
                    tool_attempts=exc.attempts)
    return {}


def _run(task, agent: str, native: bool, model: str, credential: SecretStr | None = None,
         provider: str = "openai", *, settings: AgentConfig) -> dict:
    """Dispose of downloads and derived files after each attempt, including failures."""
    start = monotonic()
    answer, error, outage = "", "", {}
    with TemporaryDirectory(prefix="gaia-compare-") as cache, config.create_client(key=credential) as client:
        solver = create_agent(agent, client, native_reasoning=native, search_provider=provider,
                              settings=settings, default_model=settings.model.default, cache_dir=cache)
        try:
            answer = _safe(solver(task).answer, credential)
        except AuthenticationError:
            raise
        except (OpenAIError, OSError, ValueError, RuntimeError) as exc:
            # Exception messages can contain signed URLs, request data or credentials.
            error = type(exc).__name__
            outage = _outage(exc)
    run = solver.last_run or {}
    entries = run["memory"].entries if run else []
    executions = run.get("executions", [])
    tools = Counter(row.tool for row in entries)
    if executions:
        tools["execute_python"] += len(executions)
    failures = Counter(row.error["code"] for row in entries if row.error)
    failures.update(row["error"]["code"] for row in executions if row.get("error"))
    usage = {k: sum(row.get(k, 0) for row in solver.usage) for k in TOKENS}
    review = "verified" if run.get("verified") else "best_effort"
    if run.get("submission_status") in ("unresolved", "unreviewed"):
        review = run["submission_status"]
    if error:
        review = "unavailable" if outage else "error"
    return dict(
        task_id=task.task_id, agent=agent, model=model, native_reasoning=native,
        answer=answer, error=error, review=review, **outage,
        calls=run.get("calls", len(solver.usage)), max_calls=run.get("max_calls", settings.budget.max_calls),
        settings=run.get("settings", settings.effective()),
        calls_by_role=run.get("calls_by_role", {}),
        latency_seconds=round(monotonic() - start, 3),
        tools=tools, tool_errors=failures, search_events=solver.search_events,
        tool_retries=solver.tool_retries,
        model_errors=model_errors(solver.usage),
        search_provider=provider,
        **usage, reference=None, exact_match=None,
    )


def _load(path: Path) -> dict:
    """Require a dedicated JSONL file keyed by task, model, agent and reasoning."""
    if path.suffix != ".jsonl" or path.is_symlink():
        raise ValueError("Choose a regular .jsonl file for comparison results.")
    saved = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = row["task_id"], row["model"], row["agent"], row["native_reasoning"]
            if key in saved:
                raise ValueError("Duplicate comparison row.")
            saved[key] = row
    return saved


def _save(path: Path, saved: dict) -> None:
    """Atomically replace the small report so interruption leaves a valid checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as report:
        for row in saved.values():
            report.write(json.dumps(row, ensure_ascii=False) + "\n")
    Path(report.name).replace(path)


def _show(label, cells) -> None:
    """Keep the four variants in the same order in every output line."""
    print(f"{label:<10}" + "".join(f"{cell:>11}" for cell in cells), flush=True)


def _headings(profiles):
    """Keep archived low-effort comparisons readable alongside configured runs."""
    return [("LLM" if agent == "llm" else "Code") + " " +
            (profiles.get((agent, native), {}).get("model", {}).get("reasoning_effort", "low")
             if native else "off") for agent, native in VARIANTS]


def report(path: Path) -> None:
    """Summarize attempts by model without fetching missing references or writing.

    An interrupted group still counts toward work and usage. Only rows with
    an actual score contribute to the exact-match denominator.
    """
    saved = _load(path)
    if not saved:
        print("No saved attempts in this checkpoint.")
        return
    for model in sorted({key[1] for key in saved}):
        counts = {variant: Counter() for variant in VARIANTS}
        for (_, name, agent, native), row in saved.items():
            if name != model:
                continue
            tally = counts[agent, native]
            outage = row["error"] == "ToolUnavailable"
            tally.update(attempts=1, errors=int(bool(row["error"]) and not outage), calls=row["calls"],
                         outages=int(outage),
                         scored=int(row["exact_match"] is not None), hits=int(row["exact_match"] is True),
                         tools=sum(row["tools"].values()), blocked=row["tool_errors"].get("duplicate", 0))
            tally.update({key: row.get(key, 0) for key in TOKENS})
        print("Model", _public(model))
        profiles = {(k[2], k[3]): row.get("settings", {}) for k, row in saved.items() if k[1] == model}
        _show("Metric", _headings(profiles))
        _show("Exact", [f"{c['hits']}/{c['scored']}" if c["scored"] else "n/a" for c in counts.values()])
        for key in ("attempts", "errors", "outages", "calls", "tools", "blocked", *TOKENS):
            _show(key.removesuffix("_tokens").title(), [c[key] for c in counts.values()])


def compare(tasks: list[course.Task], path: Path, *, credential: SecretStr | None | Literal["auto"] = "auto",
            search_provider: str | None = None, shared_settings=None, agent_settings=None) -> None:
    """Score complete groups. Tool outages are unscored, ordinary errors are misses."""
    # Direct Python callers get the same single credential per batch as the CLI.
    # Explicit None keeps the SDK's own configuration for a custom endpoint.
    if credential == "auto":
        credential = config.batch_key()
    saved, model = _load(path), _safe(config.model_name(), credential)
    # Keep historical cohorts pinned unless a new search mode is requested.
    provider = config.search_provider(search_provider or os.getenv("GAIA_SEARCH_PROVIDER") or "openai")
    # Validate the whole group before paying for the first variant. The group
    # model names the experiment. Each row also saves its resolved role models.
    if set(agent_settings or {}) - {agent for agent, _ in VARIANTS}:
        raise ValueError("Unknown agent override in comparison.")
    explicit_provider = {"search_provider": provider} if search_provider is not None else {}
    settings = {
        (agent, native): AgentConfig.resolve(
            {"default_model": model, "search_provider": provider}, shared_settings,
            (agent_settings or {}).get(agent), native_reasoning=native, **explicit_provider)
        for agent, native in VARIANTS
    }
    profiles = {variant: value.effective() for variant, value in settings.items()}
    for (_, saved_model, agent, native), row in saved.items():
        current = settings[agent, native]
        if row.get("search_provider", "openai") != current.search.provider:
            raise ValueError("Use one supported search provider per variant in a comparison file.")
        if saved_model != model:
            continue
        if row.get("settings"):
            if row["settings"] != profiles[agent, native]:
                raise ValueError("Changed experiment settings require a new comparison checkpoint.")
        elif shared_settings or agent_settings or current.execution.answer_mode != "review":
            raise ValueError("Historical checkpoint has no settings. Use a new comparison file.")
    matches, scored = Counter(), Counter()
    _show("Question", _headings(profiles))

    for number, task in enumerate(tasks, 1):
        group = []
        for agent, native in VARIANTS:
            key = task.task_id, model, agent, native
            if key not in saved:
                current = settings[agent, native]
                effort = current.model.reasoning_effort if native else "off"
                print(f"[{number}/{len(tasks)}] {agent} {effort}", file=sys.stderr, flush=True)
                saved[key] = _run(task, agent, native, model, credential, current.search.provider,
                                  settings=current)
                _save(path, saved)
            group.append(saved[key])

        # All four predictions are frozen before the community label is requested.
        reference = next((row["reference"] for row in group if row["reference"]), None)
        if not reference and any(row["error"] != "ToolUnavailable" for row in group):
            try:
                reference = _safe(course.get_reference_answer(task) or "", credential) or None
            except (requests.RequestException, ValueError):
                reference = None
        cells = []
        for index, row in enumerate(group):
            if row["error"] == "ToolUnavailable":
                cells.append("outage")
                continue
            row["reference"] = reference
            match = None
            if reference:
                scored[index] += 1
                match = not row["error"] and row["answer"].strip().lower() == reference.strip().lower()
            row["exact_match"] = match
            matches[index] += int(bool(match))
            cells.append("error" if row["error"] else {True: "yes", False: "no", None: "n/a"}[match])
        _save(path, saved)
        _show(number, cells)
    _show("Exact", [f"{matches[i]}/{scored[i]}" if scored[i] else "n/a" for i in range(len(VARIANTS))])


def main(argv=None) -> None:
    """Use the same question order, model selection and matching rule as the notebook."""
    parser = argparse.ArgumentParser(description=__doc__)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int, help="Compare the first N questions.")
    subset.add_argument("--task-id", help="Compare one task ID.")
    subset.add_argument("--report", action="store_true", help="Summarize the saved checkpoint offline.")
    parser.add_argument("--output", type=Path, default=config.RESULTS_DIR / "comparison-v2.jsonl")
    parser.add_argument("--search-provider", choices=config.SEARCH_PROVIDERS,
                        help="Use a separate checkpoint for each search mode. Default openai.")
    parser.add_argument("--reasoning-effort", help="Effort for both enabled variants. Default low.")
    parser.add_argument("--answer-mode", choices=("final", "direct", "review"), help="Default final.")
    parser.add_argument("--profile", help="Shared resource profile. Default low.")
    parser.add_argument("--max-search-requests", type=int, help="External search ceiling per attempt.")
    keys = parser.add_mutually_exclusive_group()
    keys.add_argument("--project-key", dest="source", action="store_const", const="project",
                      help="Require a local project key for the standard OpenAI endpoint.")
    keys.add_argument("--process-key", dest="source", action="store_const", const="process",
                      help="Use only the exported key. Skip project settings.")
    args = parser.parse_args(argv)
    if args.report:
        if args.source:
            parser.error("--report is offline. Omit credential options.")
        try:
            return report(args.output)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            sys.exit(f"Cannot read comparison checkpoint ({type(exc).__name__}). Check the JSONL file.")
    try:
        credential = config.batch_key(args.source or "auto")
    except ValueError as exc:
        parser.error(str(exc))
    source_token = config.search_key_source.set(args.source or "auto")
    try:
        tasks = course.get_questions()
        if args.limit is not None:
            if not 1 <= args.limit <= len(tasks):
                parser.error(f"--limit must be between 1 and {len(tasks)}.")
            tasks = tasks[:args.limit]
        if args.task_id is not None:
            tasks = [task for task in tasks if task.task_id == args.task_id]
            if not tasks:
                parser.error("Unknown task ID.")
        settings = {key: value for key, value in vars(args).items() if value is not None
                    and key in {"profile", "reasoning_effort", "max_search_requests", "answer_mode"}}
        compare(tasks, args.output, credential=credential, search_provider=args.search_provider,
                shared_settings=settings)
    except AuthenticationError:
        source = args.source or "selected"
        sys.exit(f"OpenAI authentication failed. Check the {source} key and permissions.")
    except (OSError, ValueError, KeyError, TypeError, OpenAIError) as exc:
        sys.exit(f"Comparison could not continue ({type(exc).__name__}). Check course access and the JSONL file.")
    finally:
        config.search_key_source.reset(source_token)


if __name__ == "__main__":
    main()
