# Luna on 20 new GAIA Level 1 questions

The best configuration was **Code with low reasoning at 9/20**. Across four
configurations, the frozen agents matched 30/80 first attempts (37.5%).
The same agent revision matched 47/80 (58.75%) on the course regression set.
These are four runs on 20 distinct questions per set. The difference is
consistent with poorer transfer, but the mix of tasks, live sources and
references also differs.

| Agent | Effort | Course | New | Errors | Median seconds | Text + vision tokens | Model USD |
|---|---|---:|---:|---:|---:|---:|---:|
| LLM | Off | 10/20 | 7/20 | 1 | 42.1 | 949,949 | 0.251108 |
| LLM | Low | 13/20 | 8/20 | 0 | 87.8 | 874,163 | 0.321457 |
| Code | Off | 11/20 | 6/20 | 3 | 41.4 | 918,501 | 0.264664¹ |
| Code | Low | 13/20 | 9/20 | 1 | 98.2 | 968,471 | 0.348937 |

¹ One program review returned HTTP 400 without usage. Reported totals were
3,711,084 tokens and $1.186166, including vision and provider cache charges.
Local compute and search fees are excluded. All 80 local cache checks passed.

Low reasoning gained three matches and lost two for LLM. It gained four and
lost one for Code. Together that is 17/40 with low reasoning against 13/40
with reasoning off. Median time rose from 42 to 91 seconds and reported model
cost rose about 30%. A single pass cannot separate effort from run variability.

## What failed

- All four settings matched three questions. None matched nine. Five of those
  nine involved web research, three required an attachment and one was a
  reasoning problem. The task categories alone cannot establish the causes.
- The five attachment questions produced 4/20 matches. The others produced
  26/60. The [document reader](../gaia_agent/tools/documents.py) accepts
  PDF and text directly. Office documents need another route. Its spreadsheet
  extraction preserves values but loses cell colors. Both workbooks required
  colors. Python remained available to the agents.
- Four attempts ended without a concrete final choice. Three involved the
  same document. The fifth error was the HTTP 400. All counted as misses.
  No attempt ended in the runner's tool-outage category. Individual retrieval
  failures still occurred. On the 17 questions answered by every setting,
  the four scores in table order were 6, 7, 6 and 8.
- Of 16 answers approved by the reviewer, 12 matched. Of 73 answers that
  passed format validation, 28 matched. Both answers flagged for formatting
  matched. Output formatting alone cannot explain the gap.

## What was held back

The [fixed split](gaia-level1-split.json) excluded all 20 course IDs from the
53 Level 1 validation tasks. A deterministic ID ranking selected 20 of the
remaining 33 before inspecting task text. Those 20 now join development.
The other **13 remain reserved**. The Level 1 file stores columns together,
so the reader decoded shared columns in memory. The split used the reserved
IDs only for partitioning and hashing. No reserved examples were exported,
inspected individually, sent to an agent or scored. Levels 2 and 3 stayed
unopened. Unseen refers to this project's evaluation history. The model's
training data is unknown.

## Run conditions

- Agent tag `gaia-frozen-eac0cb8` covers the agents, prompts and tools.
  The [evaluation scripts](unseen-evaluation.md) are in `c72bf6c`.
  Each attempt used GPT-5.6 Luna for text and vision, public search with
  Brave fallback, a fresh workspace, 20 model calls at most, 50 actions,
  a nominal 300 seconds and 12,000 characters of context.
- The scorer joined official validation answers only after all 80 predictions
  were sealed. Local exact match ignores case and outer whitespace. No retry
  replaced any result and no submission was made. Raw records remain private.
- The course column uses earlier Luna first attempts with community labels,
  including two outages in the denominator. The [earlier 11/20
  baseline](baseline-59e980d.md) used GPT-5.4-mini, local vision and a
  different revision on the course questions.

## Separate checks on synthetic inputs

The GAIA traces recorded no specialized grid programs or per-frame
measurements. Traces can be incomplete on errors. To exercise both features,
each agent also tried six synthetic tasks with Luna low. A disposable
control run used ordinary solver compilation and direct frame labels.
Both conditions retained Python and review. These results are separate
from the GAIA scores.

| Condition | Exact | Model calls | Tokens | Model USD |
|---|---:|---:|---:|---:|
| Frozen | 12/12 | 154 | 478,682 | 0.174456 |
| Control | 12/12 | 138 | 351,686 | 0.113780 |

- Only the route map triggered specialized grid programs. Both agents used
  their entire 20-call budgets. Review rejected all six proposed programs
  before execution. Both final answers were correct. The Latin square and
  simple table lookup triggered no specialized grid programs.
- On the silent video, the last frame calculation matched all four target
  counts with the frozen agents and three of four with direct labeling. In
  the fourth control run the reviewer flagged a contradiction and the final
  answer recovered. The duration checks used only metadata.
- The video runs sampled different timestamps and shared one short clip.
  Final accuracy tied at a higher cost for the frozen agents. This small
  check cannot establish a general advantage for either feature. A stronger
  follow-up would compare identical frame sets and require evidence of a
  successful program execution before crediting a solver.
