# Inspect the original 20 GAIA course questions

Each named run compares Luna and GPT-5.4 mini with the LLM and Code agents,
each with native reasoning off and low. The eight configurations share 20
course questions and five attachments. These are familiar regression cases.
The separate development and holdout sets stay out of this comparison.

## Read a saved experiment

Open `results/<name>/index.html` in a recent browser. The matrix uses notebook
indices 00–19. Select a cell to compare all eight answers and open one timeline.
Use **Input** for the prompt, **Schema** for the requested structure, **Result**
for the reply and **Usage** for tokens and estimated cost. **Raw JSON** shows
the redacted exchange. **Attempt** includes plans, reviews, program executions,
frame observations and validation when present. Try the filters for differences
between models, approved misses or tool failures. The issue menu counts affected
attempts. Select an issue to highlight matching cells. Open one to jump to the
first matching event, even when a later retry succeeded. In new traces,
**Web research** shows [query planning, ranks, page reads and gaps](web-research.md).

One Langfuse session groups the run. Each question and configuration has its
own trace, with a root agent, tool operations and model generations. Click
**Open in Langfuse** on an exported attempt. A public reasoning summary may be
empty. The trace shows observable decisions and returned data only.

## Reproduce on the configured workstation

Use the [matched trial setup](matched-trials.md) with the original inputs and
speech helper under `results/head-to-head/`. Run from the project root in the
activated environment with a clean agent checkout. Pick a fresh name each time.
Preparation is offline. The two runner commands use paid services.

```bash
umask 077
run="results/gaia-course-20-$(git rev-parse --short HEAD)-$(date -u +%Y%m%dT%H%M%SZ)"
python scripts/prepare_course_experiment.py "$run"
(cd "$run" && sha256sum --quiet -c source.sha256)
options=(--project-key --search-provider auto --trace-methods --trace-frames --trace-io)
python scripts/run_trials.py "$run/luna" gpt --gpt-model gpt-5.6-luna "${options[@]}"
python scripts/run_trials.py "$run/mini" gpt --gpt-model gpt-5.4-mini "${options[@]}"
(cd "$run" && sha256sum --quiet -c source.sha256)
python scripts/score_course_experiment.py "$run"
python scripts/trace_report.py "$run"
```

The runners can use separate terminals. Resume an interrupted runner with
the same arguments after checking the hashes. Completed attempts, including
errors, stay fixed. Rebuild the viewer at any time for a partial snapshot.
The scorer seals all predictions and traces before fetching a shared copy
of the pinned course references. It checks IDs and question text. Rescoring
reuses that copy. No answers are submitted.

Compare hits out of 20 first. The scorer also reports accuracy excluding
tool outages. Exact match ignores capitalization and surrounding whitespace.
Approval is the agent's own assessment. Live retrieval, model sampling and
provider prompt caching can vary. The estimates cover recorded model usage,
including vision. They exclude third-party search, local compute and hosting.

## Optional Langfuse upload

Set `LANGFUSE_BASE_URL`, `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` for one
project. Omit `--project-key` to use only exported Langfuse settings. Workers
never need Langfuse credentials. Keep all files inside the private ignored
results directory. The offline viewer also contains references after scoring.

```bash
python scripts/langfuse_trials.py "$run" --project-key --check
python scripts/langfuse_trials.py "$run" --project-key --limit 1
# Allow a few seconds for ingestion, then read back the first trace.
python scripts/langfuse_trials.py "$run" --project-key --verify
# After local scoring, upload remaining traces and exact-match flags.
python scripts/langfuse_trials.py "$run" --project-key --with-scores
python scripts/langfuse_trials.py "$run" --project-key --verify
python scripts/trace_report.py "$run"
```

Only the explicit upload sends data. It includes questions, source excerpts,
prompts, model replies, tool inputs and outputs, generated code and usage.
Capture omits HTTP headers, raw media, encrypted reasoning and private
reasoning content. Redaction cannot guarantee removal of sensitive material
inside arbitrary text. Inspect the local traces before exporting a new dataset.
The exporter never loads reference answers. A tool outage receives no score.

During a run, omit `--with-scores` to sync completed attempts. Use one uploader
at a time. Stable trace and score IDs and local receipts let the uploader
resume without repeating inference. It uses [Langfuse OpenTelemetry ingestion](https://langfuse.com/integrations/native/opentelemetry)
and the [public API](https://langfuse.com/docs/api-and-data-platform/features/public-api).
