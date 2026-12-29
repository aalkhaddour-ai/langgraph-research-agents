# Luna and Mini on the original course questions

Run `gaia-course-20-a5ecd1b-luna-mini-01` used the agents at `a5ecd1b` and
the tracing tools at `86d8e8e`. The [explorer](traced-experiments.md) adds
issue filtering at `0ed7a8e`. No agent source or prompt changed during the run.

All 160 attempts finished in 28 minutes 51 seconds with a fresh workspace
and local cache cleanup per prediction. Each configuration used the same
20 familiar course questions, five original attachments and live retrieval
with Brave fallback. This measures regression performance on a development
set. The reserved holdout stayed untouched.

## First attempts

| Model | Agent | Reasoning | Exact | Tokens | Est. USD | Mean seconds |
|---|---|---|---:|---:|---:|---:|
| GPT-5.6 Luna | LLM | Off | 12/20 | 1,043,594 | 0.2583 | 36.0 |
| GPT-5.6 Luna | LLM | Low | 11/20 | 1,098,135 | 0.3733 | 85.0 |
| GPT-5.6 Luna | Code | Off | 12/20 | 1,033,150 | 0.2537 | 39.2 |
| GPT-5.6 Luna | Code | Low | 13/20 | 1,045,283 | 0.3212 | 68.9 |
| GPT-5.4 mini | LLM | Off | 10/20 | 809,863 | 0.6467 | 34.6 |
| GPT-5.4 mini | LLM | Low | **17/20** | 975,363 | 1.0449 | 59.7 |
| GPT-5.4 mini | Code | Off | 10/20 | 665,070 | 0.5366 | 28.6 |
| GPT-5.4 mini | Code | Low | 14/20 | 819,964 | 1.1044 | 68.3 |

Mini matched 20/40 with reasoning off and 31/40 on low. Across the 40
paired cases, 14 flipped to correct and three flipped to incorrect. Luna
matched 24/40 in both settings, with six changes in each direction. These
are single runs with live retrieval. Only 20 unique questions were tested.

Strict scoring ignores case and outer whitespace. All answers counted,
including best efforts. References were fetched after sealing the predictions
and traces. The agents approved 70 answers, of which 10 failed strict scoring.
Both model totals include vision. Cache and reasoning tokens are subsets.

Luna used 4,220,162 tokens and an estimated $1.2065. Mini used 3,270,260
tokens and an estimated $3.3326. Recorded model spend was $4.5391 across
7,490,422 tokens. One failed OpenAI request returned no usage before a
successful retry. Search, hosting and local compute are excluded. A stopped
run on a different set cost approximately $0.90 extra and is excluded here.

## Inspect a run

The table reports aggregate measurements. To build a local dashboard using your own authorized inputs, see the [trace guide](traced-experiments.md). Keep the predictions and detailed records private.
