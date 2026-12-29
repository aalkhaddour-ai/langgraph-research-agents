"""Run individual GAIA tasks locally or submit a reviewed batch for scoring."""

import argparse
import json
import os
import sys
from pathlib import Path

from gaia_agent import AgentConfig, config
from gaia_agent.budget import PROFILES
from gaia_agent.agents.answer_selection import ANSWER_MODES
from gaia_agent.agents.factory import AGENT_NAMES, create_agent
from gaia_agent.benchmark import course
from gaia_agent.benchmark.evaluation import Result, evaluate, save_results, score


def main() -> None:
    """Preview by default, solve selected questions, or submit a saved run."""
    parser = argparse.ArgumentParser(description="Preview the Unit 4 questions by default.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--limit", type=int, help="Solve the first N questions.")
    mode.add_argument("--task-id", help="Solve one question by ID.")
    mode.add_argument("--all", action="store_true", help="Solve all questions.")
    mode.add_argument("--submit", type=Path, help="Submit a saved JSON run to the leaderboard.")
    parser.add_argument(
        "--search-provider", choices=config.SEARCH_PROVIDERS,
        help="Set the provider for this run. Auto uses OpenAI first and Brave as an optional backup.",
    )
    parser.add_argument(
        "--native-reasoning", action="store_true",
        help="Enable the model's native reasoning when solving questions.",
    )
    parser.add_argument(
        "--agent", choices=AGENT_NAMES, default="basic",
        help="Select the solver for this run (default basic).",
    )
    parser.add_argument("--profile", choices=PROFILES, default="low")
    parser.add_argument("--reasoning-effort", help="Reasoning effort when native reasoning is enabled.")
    parser.add_argument("--max-calls", type=int, help="Override the profile's per-question model limit.")
    parser.add_argument("--max-search-requests", type=int, help="External discovery requests per question.")
    parser.add_argument("--timeout", type=float, help="Elapsed seconds per question.")
    parser.add_argument("--answer-mode", choices=ANSWER_MODES,
                        help="Default final. Requiring verification with --no-best-effort selects review.")
    parser.add_argument(
        "--no-best-effort", action="store_true",
        help="Skip the best-effort answer when an investigation runs out of budget.",
    )
    parser.add_argument(
        "--username", default=os.getenv("HF_USERNAME"),
        help="Your Hugging Face username (default HF_USERNAME).",
    )
    parser.add_argument(
        "--space-id", default=os.getenv("HF_SPACE_ID"),
        help="Your public Space, e.g. owner/gaia-agent (default HF_SPACE_ID).",
    )
    args = parser.parse_args()
    options = dict(profile=args.profile, force_best_answer=not args.no_best_effort,
                   native_reasoning=args.native_reasoning)
    if args.answer_mode:
        options["answer_mode"] = args.answer_mode
    for name in ("max_calls", "max_search_requests", "timeout", "reasoning_effort", "search_provider"):
        if (value := getattr(args, name)) is not None:
            options[name] = value
    try:
        options["answer_mode"] = AgentConfig.resolve(**options).execution.answer_mode
    except ValueError as exc:
        parser.error(str(exc))

    if args.submit:
        # Reviewing and submitting an existing run requires no new model calls.
        if not args.username or not args.space_id:
            config.load_config()
            args.username = args.username or os.getenv("HF_USERNAME")
            args.space_id = args.space_id or os.getenv("HF_SPACE_ID")
        if not args.username or not args.space_id:
            parser.error("Provide --username and --space-id or set HF_USERNAME and HF_SPACE_ID.")
        rows = json.loads(args.submit.read_text(encoding="utf-8"))
        results = [Result(**row) for row in rows]
        print(json.dumps(score(results, args.username, args.space_id), indent=2))
        return

    tasks = course.get_questions()
    if args.limit is not None:
        if not 1 <= args.limit <= len(tasks):
            parser.error(f"--limit must be between 1 and {len(tasks)}")
        tasks = tasks[:args.limit]
    elif args.task_id is not None:
        tasks = [t for t in tasks if t.task_id == args.task_id]
        if not tasks:
            parser.error("Unknown task ID.")
    elif not args.all:
        for task in tasks:
            print(task.task_id, task.file_name or "-", task.question, sep="\t")
        return

    try:
        key = config.batch_key(load_settings=True)
    except ValueError as exc:
        parser.error(str(exc))
    path = None
    results = []
    with config.create_client(key=key) as client:
        agent = create_agent(args.agent, client=client, **options)
        for result in evaluate(tasks, agent):
            results.append(result)
            # Keep completed answers on disk even if the run is interrupted.
            path = save_results(results, path)
            if len(results) == 1:
                print(f"Saving results to {path}", flush=True)
            print(f"\nQuestion {len(results)} · {result.task_id}\n{result.question}")
            print("Error →" if result.error else "Answer →", result.error or result.answer, flush=True)
    if any(row.error for row in results):
        sys.exit("One or more tasks failed. See the saved results.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, OSError) as exc:
        sys.exit(str(exc))
