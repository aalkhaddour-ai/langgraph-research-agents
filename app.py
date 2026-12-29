"""Gradio entry point for local development and Hugging Face Spaces."""

import os
from urllib.parse import quote

import gradio as gr
import requests

from gaia_agent import config
from gaia_agent.agents.factory import REGISTRY, agent_name, create_agent
from gaia_agent.benchmark import course
from gaia_agent.benchmark.evaluation import Result, evaluate, save_results, score

SPACE_ID = os.getenv("SPACE_ID", "")
OWNER = os.getenv("HF_USERNAME") or SPACE_ID.partition("/")[0]


def check_access(profile: gr.OAuthProfile | None) -> None:
    """On a public Space, reserve paid runs and submissions for the owner."""
    if SPACE_ID and (profile is None or profile.username != OWNER):
        raise gr.Error("Sign in as the configured Space owner to run this agent.")


def review_row(result: Result) -> list[str]:
    """Build a table row with numbered source links for checking the answer."""
    links = [
        f"[{i}]({quote(url, safe=':/?=&%#')})"
        for i, url in enumerate(result.sources, 1)
        if url.startswith(("https://", "http://"))
    ]
    return [result.question, result.answer or f"Error: {result.error}", " · ".join(links)]


def run(
    full_set: bool, profile: gr.OAuthProfile | None,
    native_reasoning: bool = False, agent: str | None = None,
):
    """Stream progress to Gradio and keep a completed batch ready for review."""
    check_access(profile)
    try:
        name = agent_name(agent)
        if SPACE_ID and not REGISTRY[name].hosted:
            raise gr.Error("The code agent is available only in local runs.")
        key = config.batch_key("process" if SPACE_ID else "auto", load_settings=True)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc

    # Each yield updates the status, table, saved batch and submit button in order.
    # Clear the previous batch immediately so it cannot be submitted by mistake.
    yield "Loading questions…", [], [], gr.Button(interactive=False)
    try:
        tasks = course.get_questions()
        if not full_set:
            tasks = tasks[:1]
        rows, results = [], []
        with config.create_client(key=key) as client:
            solver = create_agent(name, client=client, native_reasoning=native_reasoning)
            for result in evaluate(tasks, solver):
                rows.append(review_row(result))
                results.append(result)
                yield f"Processed {len(rows)} of {len(tasks)}", rows, [], gr.skip()
    except (requests.RequestException, ValueError) as exc:
        raise gr.Error(str(exc)) from exc

    answered = sum(not r.error for r in results)
    interrupted = sum(r.tool_unavailable for r in results)
    status = f"Answered {answered} of {len(tasks)}. Nothing submitted."
    if interrupted:
        status += f" A tool outage interrupted {interrupted} of {len(tasks)}. Rerun before submitting."
    elif answered < len(tasks):
        status += " Failed tasks will be skipped and earn zero."
    if not SPACE_ID:
        status += f" Saved to {save_results(results)}."
    ready = bool(SPACE_ID) and full_set and answered > 0 and not interrupted
    yield status, rows, results if ready else [], gr.Button(interactive=ready)


def submit(results: list[Result], profile: gr.OAuthProfile | None):
    """Score the reviewed batch, then clear it to prevent duplicate submissions."""
    check_access(profile)
    if not SPACE_ID or not profile or not results:
        raise gr.Error("Sign in on your Space and run the full set before submitting.")
    try:
        report = score(results, profile.username, SPACE_ID)
    except (requests.RequestException, ValueError) as exc:
        raise gr.Error(str(exc)) from exc
    status = f"Score: {report['score']}%  {report.get('message', '')}"
    return status, [], gr.Button(interactive=False)


def build_demo() -> gr.Blocks:
    """Create the interface only when launching the app, keeping imports lightweight."""
    with gr.Blocks(title="GAIA · Agents Course") as demo:
        gr.Markdown("# GAIA evaluation\nHugging Face Agents Course · Unit 4")
        if SPACE_ID:
            gr.LoginButton()
        gr.Markdown(
            "Try the first question or run the full set. Model calls and search can incur charges. "
            "Review the answers before submitting to the public course leaderboard."
        )
        # State belongs to this browser session and retains the task IDs for scoring.
        batch = gr.State([])
        with gr.Row():
            full = gr.Checkbox(label="Run the full set", value=False)
            reasoning = gr.Checkbox(label="Native reasoning", value=False)
            choices = [name for name, builder in REGISTRY.items() if not SPACE_ID or builder.hosted]
            agent = gr.Radio(choices=list(choices), label="Agent", value="basic")
            start = gr.Button("Run agent", variant="primary")
            send = gr.Button("Submit to leaderboard", interactive=False, visible=bool(SPACE_ID))
        status = gr.Textbox(label="Status", interactive=False)
        table = gr.Dataframe(
            headers=["Question", "Answer or error", "Sources"],
            datatype=["str", "str", "markdown"],
            column_widths=["60%", "28%", "12%"],
            interactive=False,
            wrap=True,
        )
        if not SPACE_ID:
            gr.Markdown("Local runs save to `results/`. Use the command line to submit a saved run.")
        # Gradio injects the profile after the first checkbox argument.
        start.click(run, inputs=[full, reasoning, agent], outputs=[status, table, batch, send])
        send.click(submit, inputs=batch, outputs=[status, batch, send])
    return demo


if __name__ == "__main__":
    build_demo().launch(blocked_paths=[str(config.ENV_FILE)])
