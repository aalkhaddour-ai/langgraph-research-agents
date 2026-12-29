"""Run one GAIA question and display a local comparison without submitting a score."""

from functools import partial
from time import monotonic

import requests

from .. import config
from ..agents.factory import agent_name, create_agent
from ..memory import EvidenceStore
from ..tracing.llm_io import LLMLog
from ..tracing.roles import request_role
from . import course
from .evaluation import Result, evaluate
from .notebook_media import media_loaders


def run_question(
    index: int,
    *,
    native_reasoning: bool = False,
    prefer_project_key: bool = True,
    show_trace: bool = True,
    show_llm_io: bool = False,
    trials: dict | None = None,
    agent: str | None = None,
    search_provider: str | None = None,
    max_calls: int | None = None,
    profile: str = "low",
    reasoning_effort: str = "low",
    max_search_requests: int | None = None,
    force_best_answer: bool = True,
    answer_mode: str | None = None,
    models: dict[str, str] | None = None,
    local_attachment: tuple[str, bytes] | None = None,
    reuse_media: bool = False,
) -> tuple[Result, str | None, LLMLog]:
    """Answer one zero-based question and return the result, reference and model log.

    Pass the same trials dictionary on successive runs to compare reasoning settings
    for each question, agent, model, provider and answer mode. The history
    never enters the model prompt.
    Choose 'basic' (default), 'llm' or 'code'.
    The LLM and Code agents default to final selection. Set answer_mode="review" for independent answer review.
    Both 'llm' and 'code' expose their completed state in log.investigation.
    Read result.metadata for the selected answer's confidence, gaps and stop reason.
    Pass (original filename, bytes) for an authorized local copy of the current
    attachment. Each invocation gets fresh evidence, even for a repeated index.
    For repeatable notebook runs, reuse_media saves only original media from URLs
    in the question. It never restores analysis or results from a previous run.
    Prefer the project key to refresh local OpenAI credentials on each cell run.
    Auto uses supported publisher indexes for scoped queries and OpenAI with
    optional Brave backup for general search. You can also pin a single provider.
    """
    name = agent_name(agent)
    key = config.load_config(prefer_project_key=prefer_project_key)
    provider = config.search_provider(search_provider)
    tasks = course.get_questions()
    if not 0 <= index < len(tasks):
        raise ValueError(f"Choose an INDEX from 0 to {len(tasks) - 1}.")
    task = tasks[index]
    print("Question →", task.question)
    print("Agent →", name)
    if show_trace:
        print("Search mode →", provider)
    if task.file_name and show_trace:
        print("Attachment →", task.file_name)
    print("Native reasoning →", f"on ({reasoning_effort})" if native_reasoning else "off")

    log = LLMLog(enabled=show_llm_io)
    with config.create_client(http_client=log.http_client(), key=key) as client:
        solver = create_agent(
            name, client, native_reasoning=native_reasoning, trace=show_trace, models=models,
            max_calls=max_calls, force_best_answer=force_best_answer,
            search_provider=provider, profile=profile, reasoning_effort=reasoning_effort,
            max_search_requests=max_search_requests, answer_mode=answer_mode,
        )
        store = None
        file_id = None
        media_receipts = []
        if reuse_media and name != "basic":
            loaders = media_loaders(task, config.RESULTS_DIR / "notebook-media", receipts=media_receipts)
            store = EvidenceStore(loaders=loaders)
        if local_attachment is not None:
            filename, data = local_attachment
            if name == "basic" or not task.file_name or filename != task.file_name:
                raise ValueError("Use llm or code and the selected question's original attachment name.")
            if not isinstance(data, bytes) or not data:
                raise ValueError("Supply the nonempty attachment bytes.")
            store = store or EvidenceStore()
            file_id = store.put(filename, data).id
            print("Using local attachment →", filename)
        solve = partial(solver, store=store, file_id=file_id) if store is not None else solver
        started = monotonic()
        result = next(evaluate([task], solve))
        elapsed = monotonic() - started
        log.search_events = solver.search_events
        if show_trace:
            for event in log.search_events:
                print(f"Search → {event['provider']} · HTTP {event['status'] or 'unknown'} · "
                      f"{event['outcome']} · {event['kept']} links")
        if name != "basic":
            log.investigation = solver.last_run
            if log.investigation is not None and media_receipts:
                log.investigation["media_inputs"] = media_receipts
            log.usage = solver.usage
            if show_trace:
                # Count the whole visual request, including its text and any retries.
                for row in log.usage:
                    if row.get("retry_wait_seconds"):
                        print(f"Retry → {request_role(row)} · HTTP {row['http_status']} · "
                              f"waited {row['retry_wait_seconds']:.2f}s")
                visual = [row for row in log.usage if row.get("images")]
                if visual:
                    readers = ", ".join(dict.fromkeys(row["model"] for row in visual))
                    print(f"Vision → {readers} · {len(visual)} calls · "
                          f"{sum(row['input_tokens'] for row in visual):,} input tokens · "
                          f"{sum(row['output_tokens'] for row in visual):,} output tokens")
            if solver.last_run:
                if show_trace and solver.last_run.get("calls_by_role"):
                    run = solver.last_run
                    roles = run.get("calls_by_model_role", run["calls_by_role"])
                    counts = " · ".join(f"{role} {count}" for role, count in roles.items())
                    ceiling = run["max_calls"] if run["max_calls"] is not None else "persistent"
                    print(f"Model calls → {run['calls']}/{ceiling} · {counts}")
                    limits = run.get("settings", {}).get("budget", {})
                    if timeout := limits.get("timeout"):
                        reserve = min(limits["reserve_cap"], timeout * limits["reserve_fraction"])
                        print(f"Time → {elapsed:.1f}/{timeout:g} seconds · up to {reserve:g} seconds "
                              "reserved for finalization")
                    else:
                        print(f"Time → {elapsed:.1f} seconds")
                meta = result.metadata
                status = "verified" if meta.get("verified", solver.last_run["verified"]) else "best effort"
                if meta.get("status") in ("unreviewed", "unresolved"):
                    status = meta["status"]
                confidence = f" · {meta['confidence']} confidence" if meta.get("confidence") else ""
                print(f"Review → {status} · {solver.last_run['calls']} model calls{confidence}")
                displayed = set()
                for label, key in (("Evidence gap", "gaps"), ("Stopped", "stopped")):
                    detail = " ".join(meta.get(key, "").split())
                    if detail and detail not in displayed:
                        displayed.add(detail)
                        print(f"{label} →", detail if len(detail) <= 180 else detail[:179] + "…")
    if result.tool_unavailable:
        print("Attempt stopped →", result.error)
    elif not result.error and not result.answer and result.metadata.get("status") == "unresolved":
        print("No answer → unresolved")
    else:
        print("Agent error →" if result.error else "Agent answer →", result.error or result.answer)

    # Look up the reference only after inference. Keep the answer if the lookup fails.
    try:
        expected = course.get_reference_answer(task)
    except (requests.RequestException, ValueError):
        expected = None
    print("Ground truth (community reference) →", expected or "Unavailable")
    match = "Unavailable"
    if not result.error and expected is not None:
        match = "Yes" if result.answer.strip().lower() == expected.strip().lower() else "No"
    print("Exact match →", match)
    for url in result.sources:
        print("Agent source →", url)

    if trials is not None and not result.error:
        mode = solver.answer_mode if name != "basic" else None
        answers = trials.setdefault((task.task_id, solver.model_name, name, provider, mode), {})
        answers[native_reasoning] = result.answer
        if len(answers) == 2:
            print(f"Latest answers ({solver.model_name}) → Off: {answers[False]} | On: {answers[True]}")
    return result, expected, log
