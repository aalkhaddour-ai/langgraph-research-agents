"""Client for the Hugging Face Agents Course Unit 4 GAIA subset."""

import json
import os
import re
from dataclasses import dataclass

import requests

API_URL = "https://agents-course-unit4-scoring.hf.space"
DATASET_URL = "https://huggingface.co/datasets/gaia-benchmark/GAIA"
VALIDATION_URL = f"{DATASET_URL}/resolve/main/2023/validation"
# Pinned community copy of the course subset. Only the notebook review uses it.
REFERENCE_URL = (
    "https://huggingface.co/spaces/bstraehle/gaia/raw/"
    "aa6cfa9b8d5e200aeff9c4d83425fe47c9ca7f24/data/gaia_validation_20.jsonl"
)


@dataclass(frozen=True)
class Task:
    """One GAIA question. An empty file_name means there is no attachment."""

    task_id: str
    question: str
    file_name: str = ""


def _check_id(task_id: str) -> None:
    """Keep task IDs safe to use as a single URL path segment."""
    if not isinstance(task_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", task_id):
        raise ValueError("Invalid task ID.")


def get_questions() -> list[Task]:
    """Fetch the course questions, preserving their order and attachment names."""
    response = requests.get(f"{API_URL}/questions", timeout=30)
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a non-empty list of questions.")

    tasks = []
    # Answers are keyed by ID, so a duplicate would overwrite an earlier answer.
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected each question to be an object.")
        task_id = row.get("task_id")
        _check_id(task_id)
        if task_id in seen:
            raise ValueError(f"Duplicate task ID: {task_id}")
        question = row.get("question")
        file_name = row.get("file_name")
        if file_name is None:
            file_name = ""
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Missing question for task {task_id}.")
        if not isinstance(file_name, str):
            raise ValueError(f"Invalid file name for task {task_id}.")
        tasks.append(Task(task_id, question, file_name.strip()))
        seen.add(task_id)
    return tasks


def get_reference_answer(task: Task) -> str | None:
    """Look up a finished task for local review. Never add labels to the agent's input."""
    response = requests.get(REFERENCE_URL, timeout=15)
    response.raise_for_status()
    # The reference file has a different order. Check both the ID and the wording.
    for line in response.text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("task_id") != task.task_id:
            continue
        if row.get("Question", "").strip() == task.question.strip():
            answer = row.get("Final answer")
            if answer is not None:
                return str(answer).strip() or None
    return None


def get_file(task: Task) -> bytes:
    """Download attachment bytes. A 404 triggers a lookup in GAIA's validation set."""
    _check_id(task.task_id)
    response = requests.get(f"{API_URL}/files/{task.task_id}", timeout=60)
    if response.status_code == 404:
        response = _validation_file(task.file_name)
    response.raise_for_status()
    if not response.content:
        raise ValueError(f"Empty attachment for task {task.task_id}.")
    return response.content


def _validation_file(file_name: str) -> requests.Response:
    """Only the gated Hub fallback gets the token. Never print signed links or diagnostics."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]+\.[a-zA-Z0-9]+", file_name):
        raise ValueError("Invalid GAIA file name.")
    missing = "Course attachment missing (404)."
    access = (
        f"Confirm access at {DATASET_URL} and set HF_TOKEN from the same account "
        "with read permission for this gated dataset."
    )
    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        raise ValueError(f"{missing} {access}")
    try:
        response = requests.get(
            f"{VALIDATION_URL}/{file_name}",
            headers={"Authorization": f"Bearer {token}"},
            timeout=60,
        )
    except requests.RequestException:
        raise ValueError(f"{missing} Could not reach Hugging Face file storage. Retry later.") from None
    status = response.status_code
    if status in (401, 403):
        if isinstance(response.url, str) and not response.url.startswith("https://huggingface.co/"):
            raise ValueError(
                f"{missing} File storage denied the redirected download ({status}). "
                "Retry and check network access to Hugging Face file storage."
            )
        raise ValueError(f"{missing} Hugging Face denied GAIA access ({status}). {access}")
    if not response.ok:
        raise ValueError(f"{missing} GAIA validation download failed ({status}).")
    return response


def submit_answers(username: str, space_id: str, answers: dict[str, str]) -> dict:
    """Submit for scoring. This updates the public course leaderboard."""
    if not username or not username.strip():
        raise ValueError("A Hugging Face username is required.")
    if not space_id or not re.fullmatch(r"[\w-]+/\w[\w.-]*", space_id):
        raise ValueError("Expected a Hugging Face Space ID like owner/space-name.")
    if not answers:
        raise ValueError("No answers to submit.")

    # The course expects a list of ID/answer pairs and a link to the Space's source.
    entries = []
    for task_id, answer in answers.items():
        _check_id(task_id)
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Empty answer for task {task_id}.")
        entries.append({"task_id": task_id, "submitted_answer": answer.strip()})

    payload = {
        "username": username.strip(),
        "agent_code": f"https://huggingface.co/spaces/{space_id}/tree/main",
        "answers": entries,
    }
    response = requests.post(f"{API_URL}/submit", json=payload, timeout=60)
    response.raise_for_status()
    result = response.json()
    score = result.get("score") if isinstance(result, dict) else None
    # Zero is a valid percentage. Reject booleans even though bool subclasses int.
    if type(score) not in (int, float) or not 0 <= score <= 100:
        raise ValueError("The scoring API returned an invalid score.")
    return result


def prepare_task_inputs(task: Task, store, *, file_id=None, attachments=None, temp_parent=None):
    """Adapt GAIA filenames to authorized inputs before entering an investigation."""
    from pathlib import PurePosixPath

    from ..memory import EvidenceStore, LoadResult, prepare_inputs

    if task.file_name and file_id is None and attachments is None:
        store = store or EvidenceStore(temp_parent=temp_parent)
        # Match the same catalog shorthand as prepare_inputs and let it report ambiguity.
        if not any(task.file_name in (item.name, PurePosixPath(item.name).name)
                   for item in store.list_artifacts()):
            file_id = store.acquire(f"gaia://{task.task_id}/{task.file_name}",
                                    lambda: LoadResult(data=get_file(task)), name=task.file_name).id
    return prepare_inputs(store, file_id=file_id, attachments=attachments, filename=task.file_name,
                          temp_parent=temp_parent)
