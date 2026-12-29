# Earlier GAIA experiments

The [frozen Luna evaluation](unseen-eac0cb8.md) covers 20 previously unused
questions and keeps 13 in reserve. The [earlier baseline and Qwen diagnostics](baseline-59e980d.md)
cover the first run after removing question-specific solvers.

All scores below predate the removal of question-specific logic. The 20 course
questions were used for development. Treat them as a regression set.

## Why the scores differed

- The early Qwen3-4B LLM run with reasoning off matched 20/20 using curated
  documents, previous transcripts, frame inventories and task-specific joins.
- The [matched comparison](matched-trials.md) below used fresh stores and common
  live search, vision and speech tools. Its best GPT result was 12/20.
- A later GPT-5.4-mini LLM run with low reasoning matched 20/20 after repeated
  tuning on these questions. Specialized readers, routing rules and answer
  corrections were active. The reviewer supported 17 answers. Three matched
  as best efforts. Neither of the two perfect GPT runs used general web search.

The scores reflect different pipelines and available evidence. They do not
establish how a model performs on new questions, or isolate the effect of
reasoning effort. No course scores were submitted.

## Historical comparison with fresh stores

| Backend | Agent | Reasoning | Exact | Main input | Main output | Errors | API USD |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen3-4B Q4_K_M | LLM | Off | 11/20 | 291,823 | 34,142 | 1 | 0 |
| Qwen3-4B Q4_K_M | LLM | On | 6/20 | 578,376 | 83,854 | 0 | 0 |
| Qwen3-4B Q4_K_M | Code | Off | 9/20 | 223,724 | 27,786 | 2 | 0 |
| Qwen3-4B Q4_K_M | Code | On | 10/20 | 158,918 | 41,116 | 0 | 0 |
| GPT-5.4-mini | LLM | Off | 12/20 | 325,123 | 16,553 | 0 | 0.318331 |
| GPT-5.4-mini | LLM | Low | 11/20 | 187,524 | 55,938 | 5 | 0.392364† |
| GPT-5.4-mini | Code | Off | 9/20 | 345,884 | 23,424 | 0 | 0.324818 |
| GPT-5.4-mini | Code | Low | 11/20 | 144,209 | 55,181 | 0 | 0.344807 |

Main input and output are tokens reported for the controller. Local model costs
exclude hardware and power. Two Qwen calls timed out before reporting usage.
Local vision added 118,686 input and 77,005 output tokens across the comparison.

† Four connection failures and one HTTP 503 counted as misses. API costs are
estimates from reported usage.

## Next evaluation

Freeze the code and prompts before selecting a held-out set. Start every attempt
with an empty store and the original attachments. Save the first prediction
before loading references. Report errors, exact matches and reviewer support
separately. Keep reruns in a separate report. See the [experiment guide](experiments.md).
