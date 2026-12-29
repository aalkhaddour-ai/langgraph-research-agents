# Check a clean release

## Review locally

Start from an empty checkout with Python 3.11 or later. Run the following in a virtual environment. The review dependencies include the notebooks and the evaluation utilities.

```bash
python -m pip install -r requirements-review.txt
python -m unittest discover -s tests
python scripts/profile_workflow.py
python -m scripts.tutorial
```

Open `results/tutorial.html` to read the lessons with source previews from the current commit. This local file is ignored by Git. The profiler uses scripted responses and measures request size. Live model accuracy, latency and pricing require a separate experiment.

Install Graphviz to redraw the [workflow diagrams](architecture/README.md), GnuPG for archive tests and FFmpeg for the media exercises. The [monthly audit](../examples/02_monthly_audit.ipynb) needs [Docker and the pinned image](python-workspace.md#set-up-local-docker). The [incident example](../examples/01_incident.ipynb) works without those system tools.

## Before sharing

1. Run the notebooks in a separate checkout if you want to keep your local results. Clear outputs, cell execution counts and widget state in any notebook you plan to commit.
2. Keep the example configuration blank where credentials are expected. Ignore local overrides, captures, downloaded files, run logs and archives. Review the paths and the actual staged changes with `git diff --cached --stat` and `git diff --cached`.
3. Review the complete history you intend to publish for secrets and restricted data. Deleting a file from the latest commit leaves earlier copies in history. If a credential was exposed, revoke it.
4. Share synthetic fixtures and aggregate metrics. Keep [GAIA](https://huggingface.co/datasets/gaia-benchmark/GAIA) questions, attachments, answers and traces in storage permitted by the dataset terms. See the [dataset guide](../datasets/README.md).

## Export the runtime

From a clean commit, `python -m scripts.submission source --out releases/runtime.zip` builds an allowlisted source archive locally. The directory is ignored. The exporter refuses an existing output file. Inspect the resulting archive before sharing it. This command does not submit answers, run the agent or publish a Space.

A public course submission needs a code link matching the version that produced the answers. See the [course instructions](https://huggingface.co/learn/agents-course/unit4/hands-on). Historical run labels in this edition document past experiments. They do not refer to commits available in this repository.

## Local archives

The optional [archive utility](../scripts/private_archive.py) is for moving an existing evaluation library between authorized machines. It expects locally prepared files and GnuPG. Keep the key separately from the archive and outside the checkout. The repository includes neither. Never use private archives as public release artifacts.
