"""Run GAIA tasks, save each run locally and submit reviewed answers for scoring."""

import json
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import requests
from openai import AuthenticationError, OpenAIError

from .. import config
from ..tools.failures import ToolUnavailable
from . import course
from .integrity import SourceViolation, check_search

if TYPE_CHECKING:
    from ..agents.contracts import Prediction


@dataclass(frozen=True)
class Result:
    """One row for review, containing either an answer with sources or an error."""

    task_id: str
    question: str
    answer: str = ""
    sources: tuple[str, ...] = ()
    error: str = ""
    metadata: dict = field(default_factory=dict, compare=False)  # Saved locally, never submitted.

    @property
    def tool_unavailable(self) -> bool:
        """A service outage leaves the question unscored, even after reloading a run."""
        return self.metadata.get("status") == "tool_unavailable"


def evaluate(tasks: list[course.Task], agent: Callable[[course.Task], "Prediction"]) -> Iterator[Result]:
    """Yield each result so the CLI and Gradio can show progress as the agent runs."""
    for task in tasks:
        try:
            prediction = agent(task)
        except AuthenticationError:
            # A bad API key affects the whole run. Other failures can be task-specific.
            raise ValueError("Check OPENAI_API_KEY and its permissions.") from None
        except ToolUnavailable as exc:
            # Retain only the safe failure summary. An outage supplies no prediction.
            yield Result(task.task_id, task.question, error=str(exc), metadata=dict(
                status="tool_unavailable", tool=exc.tool, code=exc.code, attempts=exc.attempts,
            ))
        except (OpenAIError, requests.RequestException) as exc:
            # API errors can include credentials or request data.
            yield Result(task.task_id, task.question, error=type(exc).__name__)
        except ValueError as exc:
            yield Result(task.task_id, task.question, error=str(exc))
        else:
            yield Result(task.task_id, task.question, prediction.answer, prediction.sources,
                         metadata=prediction.metadata.copy())


def save_results(results: list[Result], path: Path | None = None) -> Path:
    """Write all results as JSON. Reuse the returned path to update the same run."""
    if path is None:
        path = config.RESULTS_DIR / datetime.now().strftime("run-%Y%m%d-%H%M%S-%f.json")
        path.parent.mkdir(exist_ok=True)
    rows = [asdict(result) for result in results]
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def score(results: list[Result], username: str, space_id: str) -> dict:
    """Keep outages off the leaderboard, where skipped questions would earn zero."""
    if any(row.tool_unavailable for row in results):
        raise ValueError("Rerun the questions interrupted by a tool outage before submitting.")
    # Runs saved by an earlier version may predate the checks in the agents.
    for row in results:
        if not row.error:
            try:
                check_search(row.answer, row.sources)
            except SourceViolation:
                raise ValueError(
                    f"Disallowed benchmark source in saved task {row.task_id}. Rerun before scoring."
                ) from None
    # Compare both IDs and row counts because a set hides duplicates.
    expected = {task.task_id for task in course.get_questions()}
    if {r.task_id for r in results} != expected or len(results) != len(expected):
        raise ValueError("Scoring requires a full run with each course question listed once.")
    answers = {r.task_id: r.answer for r in results if not r.error}
    return course.submit_answers(username, space_id, answers)
