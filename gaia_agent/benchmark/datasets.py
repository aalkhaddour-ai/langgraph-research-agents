"""Read local question inputs. Only the explicit reference and scoring APIs open labels."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterator


ROOT = Path(__file__).resolve().parents[2] / "datasets"
LEVEL = Path("gaia/2023/validation/level1")


def checksum(path: Path) -> str:
    """Stream larger attachments or saved traces without loading them into the agent."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def records(path: Path) -> Iterator[dict]:
    """Every nonempty line is one private JSON record."""
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def child(root: Path, relative: str) -> Path:
    """Only allow normal files below root. Never follow a link outside the dataset."""
    path = Path(relative)
    if not relative or path.is_absolute() or ".." in path.parts or "\\" in relative:
        raise ValueError("Invalid dataset member")
    here = root
    for part in path.parts:
        here = here / part
        if here.is_symlink() or part == ".env":
            raise ValueError("Unsafe dataset member")
    return here


@dataclass(frozen=True)
class Question:
    """Agent-facing input. References and prior predictions are deliberately absent."""

    task_id: str
    question: str
    attachments: tuple[Path, ...]


class Dataset:
    """Index by position within a split. Join predictions and references by ID only."""

    def __init__(self, path: Path):
        self.path = path
        self._questions = []
        ids = set()
        for row in records(path / "questions.jsonl"):
            task_id, prompt = row["task_id"], row["question"]
            if not task_id or task_id in ids or not prompt.strip() or set(row) - {"task_id", "question", "file_name"}:
                raise ValueError("Invalid question record")
            ids.add(task_id)
            name = row.get("file_name")
            files = (child(path / "attachments", name),) if name else ()
            if files and not files[0].is_file():
                raise FileNotFoundError(files[0])
            self._questions.append(Question(task_id, prompt, files))
        if not ids:
            raise ValueError("No questions in this split")

    def __getitem__(self, index: int) -> Question:
        return self._questions[index]

    def __len__(self):
        return len(self._questions)

    def reference(self, task_id: str) -> str:
        """Explicit scoring boundary. Do not call this from an agent or tool."""
        labels = list(records(self.path / "references.jsonl"))
        lookup = {r["task_id"]: r["answer"] for r in labels}
        if len(lookup) != len(labels) or set(lookup) != {q.task_id for q in self}:
            raise ValueError("Missing or repeated reference")
        return lookup[task_id]


def load_dataset(name="gaia", *, split="course", root=None):
    """Use a private collection, an explicitly restored copy, or the bundled demo."""
    if name == "synthetic":
        return Dataset(ROOT / "synthetic")
    if name != "gaia" or split not in {"course", "development", "holdout"}:
        raise ValueError("Choose gaia with course, development or holdout, or synthetic")
    return Dataset(Path(root or ROOT / "private") / LEVEL / split)


def predictions(*, root=None, split=None, run=None, agent=None):
    """Yield saved outcomes with relative paths to the complete records and traces."""
    for row in records(Path(root or ROOT / "private") / "experiments/index.jsonl"):
        if all(value is None or row.get(key) == value
               for key, value in (("split", split), ("run", run), ("agent", agent))):
            yield row


def verify(root):
    """Check all declared files, including attachments and sanitized trace records."""
    root = Path(root)
    names = set()
    for line in (root / "checksums.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if name in names or checksum(child(root, name)) != expected:
            raise ValueError(f"Dataset integrity check failed for {name}")
        names.add(name)
    if not names or names != {p.relative_to(root).as_posix() for p in root.rglob("*")
                              if p.is_file()} - {"checksums.sha256"}:
        raise ValueError("Unexpected or missing dataset files")
    return len(names)
