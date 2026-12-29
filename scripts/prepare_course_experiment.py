"""Start a named Luna vs Mini experiment from the local course manifest.

This command is offline. It copies only original task inputs and pins their
hashes, the model choices and the code revision before starting any workers.
Run from the repository root. See docs/traced-experiments.md for the next steps.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_gaia import PROJECT, agent_digest, digest, fingerprint, write
from scripts.run_trials import read_inputs

MODELS = {"luna": "gpt-5.6-luna", "mini": "gpt-5.4-mini"}


def prepare(root, source, revision):
    """Create both trial roots together, without copying any previous prediction."""
    if root.exists() or root.is_symlink() or not re.fullmatch(r"[a-zA-Z0-9._-]{1,120}", root.name):
        raise ValueError("Choose a fresh, simple experiment name.")
    questions, hashes = read_inputs(source)
    if len(questions) != 20 or (source / "split.json").exists() or not (source / "speech").is_dir():
        raise ValueError("Expected the original 20-question course manifest and installed speech helper.")
    meta = dict(name=root.name, commit=revision, started_at=datetime.now(timezone.utc).isoformat(),
                cohort="GAIA · Original 20 course questions", models=MODELS,
                agents=["llm", "code"], reasoning={"off": "none", "on": "low"},
                split=dict(selected_sha256=fingerprint(q["task_id"] for q in questions),
                           agent_sha256=agent_digest()), search="auto", clean_workspace_per_attempt=True)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp)
        write(stage / "experiment.json", meta)
        files = [stage / "experiment.json", *sorted((PROJECT / "gaia_agent").rglob("*.py"))]
        files += [PROJECT / "scripts" / f"{stem}.py" for stem in ("run_trials", "trial_trace", "score_trials")]
        for slug in MODELS:
            folder = stage / slug
            (folder / "inputs").mkdir(parents=True)
            for name in hashes:
                shutil.copyfile(source / "inputs" / name, folder / "inputs" / name)
            write(folder / "input-checksums.json", hashes)
            files.append(folder / "input-checksums.json")
            (folder / "speech").symlink_to((source / "speech").resolve(), target_is_directory=True)
            read_inputs(folder)  # Verify the copied bytes against the original hashes.
        (stage / "source.sha256").write_text("".join(
            f"{digest(path.read_bytes())}  {os.path.relpath(path, stage)}\n" for path in files))
        stage.rename(root)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Path, default=PROJECT / "results/head-to-head")
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    try:
        prepare(args.root, args.source, revision)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Prepared {args.root} at {revision[:8]}. No model calls made.")
