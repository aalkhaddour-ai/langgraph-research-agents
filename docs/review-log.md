# What changed after evaluation

These aggregate experiments predate this repository. Historical revision labels identify the tested builds in the study. They are not local Git references. The example notebooks contain the arithmetic needed to recompute the summary metrics. Individual questions, labels and traces stay outside this repository.

## Comparing three answer modes

The 720-attempt study combined three models, both agents, two reasoning settings and three answer modes on the same 20 course questions. The denominators below count scored attempts. Provider outages reduced some cells below 80. The [case study](case-study/engineering.md#10-read-the-experiments-in-order) explains what that means for comparison.

| Answer path | Nano | Mini | Luna |
|---|---:|---:|---:|
| A · Review and revision | 38/79 | 51/78 | 53/80 |
| B · Direct formatting | 30/80 | 48/77 | 47/80 |
| C · One tool-free final call | 36/79 | 49/79 | 51/80 |

## 021 · Course regression and one-time holdout

Both agents used GPT-5.6 Luna, low reasoning, answer review and Tavily.
Revision `7a0803f` includes the relative score margin, exact rounding,
preflight checks for redefined helpers and source checks for input disputes.
The agents remained frozen across all 66 attempts. Each attempt used a
fresh process and cleared its local cache. No development questions were
rerun. The course predictions were sealed before opening the remaining
13 questions. Their predictions were sealed before scoring. The holdout
is now spent.

| Set | Agent | Exact / attempted | Reviewed | Approved | Wrong approved | Correct unapproved | Calls | Tokens | Known USD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Course | LLM | 14/20 | 18 | 12 | 3 | 5 | 231 | 885,554 | 0.284483 |
| Course | Code | 19/20 | 20 | 13 | 0 | 6 | 254 | 925,674 | 0.311666 |
| Holdout | LLM | 9/13 | 9 | 4 | 0 | 5 | 202 | 597,452 | 0.208871 |
| Holdout | Code | 10/13 | 12 | 6 | 1 | 5 | 213 | 663,522 | 0.227045 |

Course accuracy was 33/40 including one LLM webpage retrieval outage,
or 33/39 on scored attempts. Holdout accuracy was 19/26 with no outages.
Both agents matched eight held-out answers. Code alone matched two,
LLM alone matched one and both missed two. The one-question lead gives
little evidence for choosing between agents. Reviewers approved nine
correct holdout answers and missed ten more.

The 900 model calls cost an estimated $1.0321 for recorded usage. Four
calls lacked receipts. This excludes local compute and 264 search provider
requests.

### Offline follow-up from the course regression

Both ranked decisions matched the reference but failed review. In
`0968e1e` the checker accepts one unambiguous wrapper and structured
descriptions of the score scale. All five completed course score reports
passed the numeric check on replay. The model still needs to judge the
setup, so the approvals remain unmeasured.

All three course calculator attempts were approved, two correctly. One
approved sum omitted two amounts. The calculator also rejected a complete
expression because it counted operator markers twice. In `19f1256` the
budget counts expression nodes, and the evaluator independently extracts
the inputs for plain sums over retrieved data. With a separately extracted
inventory, offline replay accepted the complete sum and caught the omission.
The model may still misread a source or choose the wrong scale.

## 022 · Default answer selection

**Decision** — Both agents default to [Final](matched-trials.md#measuring-the-effect-of-answer-verification).
The director can keep or correct the first eligible proposal in one tool-free
call. The independent answer evaluator remains available in Review mode.
Mandatory verification selects Review when the caller omits the mode.
Program audits, required sources and format validation still apply.

**Evidence** — In the Luna low development comparison with public search,
Final matched 19 of the 36 question and agent combinations scored in all
three modes. Review matched 14 and Direct matched 11. Five retrieval outages
affected four combinations. These 20 development questions were used during
iteration. The comparison does not establish performance on unseen tasks.

## 023 · Notebook inputs and incomplete inspections

The [GAIA notebook](../notebooks/01_gaia.ipynb) uses a 900-second window and a 50-request limit. Matched trials retain 300 seconds and 50 requests. Both agents report incomplete inspections, including the number of selected samples read and the limiting resource when known. A partial reading cannot satisfy a requirement to inspect the whole source.

The notebook can opt into `REUSE_MEDIA`. The [loader](../gaia_agent/benchmark/notebook_media.py) checks authorization and the recorded media for the same task, source, requested track and loader version. It retains the original acquisition time. The agent starts with fresh working memory and its own evidence store. The setting does not replay frames, observations, predictions or responses. The checked-in notebook leaves it off.
