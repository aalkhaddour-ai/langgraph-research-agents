# GAIA evaluation and split policy

See the [first frozen Luna results](experiments/README.md#first-transfer-test) and the
[final evaluation](review-log.md#021--course-regression-and-one-time-holdout).

The 20 course questions are a regression set. The next 20 have already
informed changes to the agents. Treat them as development data. The remaining
13 were used once on revision `7a0803f`. They can no longer measure unseen
performance for a later version. Use the existing reports for inspection.

## Final evaluation protocol

The `course` command copies the original input manifest and attachments from
the course experiment. It checks the ordered ID digest and the source file
hashes. It records the existing reference digest without copying answers.
Run both agents on every item at the same reasoning setting. The runner
uses a fresh process and workspace for each attempt.

Use `seal` with the original experiment directory as `--previous` after
the course attempts complete. The separate `final` command checks that seal
and the frozen agent digest before reading the reserved inputs. It uses
the complement of the original development sample, in the order committed
in [the split protocol](gaia-level1-split.json). The course directory records
the reserved trial location. Resume interrupted work in that directory.

For the reserved set, `seal` first checks the agent, input files, complete
predictions and cache cleanup. Only then can it read the corresponding
reference column. The scorer sees the locked predictions and references.
Report the cohorts separately. Keep misses, errors and outages visible.

If you have a sealed trial directory, run `python scripts/trace_report.py` with
its path to inspect the results offline. Private trial directories are excluded
from this repository. The report can contain questions, references, requests
and tool results.

## Reproduce the Level 1 split

The [split protocol](gaia-level1-split.json) fixes the dataset revision and
question IDs. You can recreate the split with the current agents. The original
agent build and private inputs are outside this repository, so a new run tests
the code in your checkout.

Use the [matched trial guide](matched-trials.md) to prepare Docker, FFmpeg,
local speech and providers. The example assumes you have an authorized course
manifest at `results/head-to-head/inputs/questions.json`, a speech helper and
access to [GAIA](https://huggingface.co/datasets/gaia-benchmark/GAIA).
Choose a new trial directory for each recording.

```sh
python -m pip install -r requirements-evaluation.txt
trial=results/development-$(git rev-parse --short HEAD)
python scripts/prepare_gaia.py prepare "$trial" \
  --regression results/head-to-head/inputs/questions.json
ln -s ../head-to-head/speech "$trial/speech"
```

The next commands run a **paid live comparison**, seal the predictions and
score them locally. Keep the same trial directory and code throughout.

```sh
python scripts/run_trials.py "$trial" gpt --gpt-model gpt-5.6-luna \
  --search-provider auto --trace-methods
python scripts/prepare_gaia.py seal "$trial" --backend gpt
python scripts/score_trials.py "$trial" --backend gpt --references "$trial/references.jsonl"
```

Preparation reads the pinned 2023 validation level in memory. All rows
share a Parquet file. It ranks the IDs outside the regression set by
SHA-256 of `gaia-eval-v1:<task_id>`, then takes the first 20. Only those
questions and their original attachments are exported. The reserved 13
are represented by their count and a digest of the ordered IDs in
`split.json`. Levels 2 and 3 are separate files. The split uses no answers,
content filters, difficulty estimates within the level or manual substitutions.

The [fixed protocol](gaia-level1-split.json) records only counts and hashes.
Preparation checks the selected and reserved IDs against it before projecting
question text. For further comparisons copy the unchanged `inputs/`,
`split.json` and `input-checksums.json` into a fresh trial root using the same
agent revision. Do not copy previous attempts, derived evidence or references.
If interrupted, rerun the same launch command to finish pending attempts.
Each prediction uses a separate process and temporary workspace. Search pacing
and original inputs persist. Provider cache reads remain in the usage totals.

Sealing checks the agent source digest, input hashes, identities and cleanup
for all four settings. It writes `predictions.sha256` before reading the answer
column for the selected rows. The scorer checks both the prediction seal
and `references.sha256` before joining
references. Keep the entire trial private under the ignored `results/` directory.
The scripts do not submit or publish anything.

## Repeat the development set at one reasoning setting

Use a previous sealed run with its original input and reference locks. This
path does not contact the dataset host. It checks the original inputs, copies
only the selected questions and attachments, then pins the new agent code.
Sealing requires both agents to finish at the chosen setting before reading
the previous references. Set `previous` to your sealed development run. The
example uses low effort and Tavily and incurs live provider charges.

```sh
previous="$trial"  # The sealed development run from the preceding example
trial=results/dev-low-$(git rev-parse --short HEAD)
python scripts/prepare_gaia.py repeat "$trial" --previous "$previous" --mode on
git rev-parse HEAD > "$trial/revision"
ln -s ../head-to-head/speech "$trial/speech"
python scripts/run_trials.py "$trial" gpt --mode on --gpt-model gpt-5.6-luna \
  --search-provider tavily --project-key --trace-methods --trace-io
python scripts/prepare_gaia.py seal "$trial" --previous "$previous" --backend gpt
python scripts/score_trials.py "$trial" --backend gpt --references "$trial/references.jsonl"
python scripts/trace_report.py "$trial" --previous "$previous"
```

Open `index.html` in the trial directory to compare the same agent and
reasoning mode across revisions. The totals cover the current run. Check
the search settings alongside the revisions. A provider change can affect
retrieval, accuracy and call volume. Keep the report private because it
includes prompts, source excerpts, generated programs and reference answers.

After scoring, an optional `reference-disputes.json` in the private trial
directory can map task IDs to short explanations. Rebuild the trace report
to display and filter these notes. Only the viewer reads this file. The
disputed references still count in all scores and approval metrics.

## Other manifests

For another benchmark, create `<root>/inputs/questions.json` as a nonempty
array of objects with unique string `task_id`, string `question` and optional
`file_name` pointing to an original attachment in the same folder. No other
fields are accepted. Run the same launcher with any manifest size. Omit
`--limit` to run every item or use `--index` with a zero-based index.

For these ordinary manifests skip GAIA preparation and sealing. Supply the
scorer with `--references` pointing to a private JSONL file outside `inputs/`
and `attempts/`, with exactly one `task_id`, `question`, `answer` record per task.
Omit that option only for the course reference. Select `--backend gpt` or
`--backend qwen` for one model family. The default compares both.

Inspect `report.md`, `summary.csv` and `details.csv`. Exact match ignores case
and outer whitespace. Report first attempts over all tasks alongside scored
accuracy, which excludes unavailable tools. Count ordinary errors as misses.
Use `combined_tokens` for text and vision together. Use `priced_usd` for
model costs with reported usage. Local compute and search fees are excluded.
