# Experiment record

Start with the [engineering case study](../case-study/engineering.md) for a step-by-step account. The [evaluation summary](../review-log.md) explains the main decisions. The short revision labels identify builds in the original study. This repository starts with a fresh history. Readers can use the aggregate tables below and run the [synthetic examples](../../examples/README.md) offline.

| Stage | What to compare | Record |
|---|---|---|
| Early trials | Curated inputs, fresh tools and score inflation | [Fresh stores](#early-trials) · [matched trial setup](../matched-trials.md) |
| Removal of targeted solvers | Tool selection and review errors | [General baseline](#general-baseline) |
| First transfer test | Same build on familiar and new tasks | [Transfer comparison](#first-transfer-test) |
| Course tracing | 160 matched attempts | [Luna and Mini](#luna-and-mini-on-the-course-set) · [trace guide](../traced-experiments.md) |
| Decision strategy | 720 attempts across three modes | [Review log](../review-log.md) · [experiment commands](../experiments.md) |
| Development | `eac0cb8` → `2a87085` → `13b71e8` | [Before and after](../case-study/engineering.md#did-improvements-transfer) |
| Frozen course and holdout comparison | `7a0803f`, Luna low, review, Tavily | [Course and holdout results](../review-log.md#021--course-regression-and-one-time-holdout) · [cohort protocol](../unseen-evaluation.md) |
| Post-freeze diagnostics | Ranked-wrapper and independent-sum checks | [Offline follow-up](../review-log.md#offline-follow-up-from-the-course-regression) |
| Answer mode default | Compare Final, Review and Direct on development inputs | [Mode comparison](../review-log.md#022--default-answer-selection) |
| Notebook repeatability | Source availability, time limits and optional reuse of original media | [Notebook findings](../review-log.md#023--notebook-inputs-and-incomplete-inspections) |
| Controlled workflow checks | Original scripted decisions and the extra decision after a tool succeeds | [Protocol](../../evaluations/PROTOCOL.md) · [Decision handoff](../../evaluations/HANDOFF.md) |
| Evidence visibility | Compare adaptive and fixed context allowances on identical evidence | [Context study](../../evaluations/CONTEXT.md) |

## What a comparison means

An attempt is one model, agent, reasoning setting and answer mode on one question. The [53 Level 1 validation questions](../unseen-evaluation.md) comprise 20 course regressions, 20 development questions and 13 former holdout questions. The first transfer test used the development questions before they informed changes. The final 13 were scored once. All three groups have now been used. The official GAIA test set was outside this study.

The main metric counts outages as misses. Scored-only results exclude outages where indicated. Review coverage counts attempts reaching evaluation. Approval records the workflow’s final verification flag. A match can be unverified, and a verified answer can miss the reference.

Model cost uses known usage receipts. Live source availability, rate limits, search settings, tool visibility and call budgets can differ between revisions. The [workflow profiler](../../scripts/profile_workflow.py) compares request sizes and call counts on a fixed set of mocked interactions. It cannot measure accuracy, live latency or provider charges.

## Early trials

An early Qwen run matched 20/20 with curated evidence. A tuned Mini run reached 20/20 with specialized readers and routing. In a separate comparison with fresh stores and common tools, the best GPT score was 12/20. The [case study](../case-study/engineering.md#3-learn-from-the-first-apparently-perfect-result) explains why these scores cannot isolate model quality.

<details>
<summary>Fresh stores and shared tools across eight configurations</summary>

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

The token columns cover the controller. Local vision added 118,686 input and 77,005 output tokens across the comparison. Two Qwen calls timed out before reporting usage. Estimated API cost excludes hardware and power.

† Four connection failures and one HTTP 503 counted as misses.

</details>

## General baseline

After build `59e980d` removed question-specific solvers and routing rules, both GPT-5.4-mini agents with low reasoning matched **11/20** on the familiar course set. The LLM workflow verified eight of its 11 matches. The Code workflow verified two of its 11. Exact scoring counted best-effort matches for both agents.

<details>
<summary>First attempts and tool diagnostics for the general baseline</summary>

| Model | Agent | Reasoning | Exact | Errors | Input tokens | Output tokens | API USD |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen3-4B | LLM | Off | 2/20 | 0 | 348,467 | 37,207 | 0 |
| Qwen3-4B | LLM | On | 2/20 | 1 | 495,677 | 82,092 | 0 |
| Qwen3-4B | Code | Off | 2/20 | 0 | 251,848 | 30,799 | 0 |
| Qwen3-4B | Code | On | 3/20 | 1 | 334,390 | 68,907 | 0 |
| GPT-5.4-mini | LLM | Off | 6/20 | 1 | 491,120 | 19,088 | 0.406716 |
| GPT-5.4-mini | LLM | Low | 11/20 | 1 | 298,023 | 67,199 | 0.500943 |
| GPT-5.4-mini | Code | Off | 6/20 | 1 | 361,947 | 21,876 | 0.304584 |
| GPT-5.4-mini | Code | Low | 11/20 | 0 | 150,720 | 62,994 | 0.387268 |

Each attempt started in a fresh process with the original attachments. The limit was 20 model calls, 50 actions and a nominal 300 seconds. Qwen3-4B Q4_K_M used a 160-token reasoning budget when enabled. GPT used low effort. Public search, local Qwen3-VL-2B and Whisper base.en were shared. Retrieval and rate limits varied. The scorer joined community references after prediction, ignoring case and outer whitespace. Two Qwen errors and three GPT service errors counted as misses.

The table covers main-model usage, including 217,856 cached GPT input tokens. Shared vision added 118,464 input and 138,531 output tokens. Estimated API cost was USD 1.599511. Three failed requests lacked receipts. Local compute is excluded.

| Observation across four variants | Qwen | GPT |
|---|---:|---:|
| First tool searched an empty evidence store | 31/80 | 0/80 |
| Attempt included a duplicate tool request | 42/80 | 17/80 |
| External research attempts that got search links | 38/40 | 34/40 |
| External research attempts that tried a web or Wikipedia reader | 6/40 | 16/40 |
| Correct among answers marked verified | 1/16 | 16/20 |
| Code agent program attempts that failed | 33/33 | 9/17 |

The research subset contained ten questions. Qwen obtained links without opening a page in 33 of 38 attempts with links. In eight separate synthetic lookups, the page reader identified the requested value in all eight when called directly. These checks helped distinguish tool selection from reading quality.

</details>

## First transfer test

Using Luna build `eac0cb8` across four configurations, the agents matched **47/80** course attempts and **30/80** attempts on 20 newly introduced questions. Those 20 later became the development set. The comparison used community references for the course and official validation references for development. Task mix and live retrieval also varied.

<details>
<summary>Luna results for the course and development sets</summary>

| Agent | Effort | Course | New | Errors | Median seconds | Text + vision tokens | Model USD |
|---|---|---:|---:|---:|---:|---:|---:|
| LLM | Off | 10/20 | 7/20 | 1 | 42.1 | 949,949 | 0.251108 |
| LLM | Low | 13/20 | 8/20 | 0 | 87.8 | 874,163 | 0.321457 |
| Code | Off | 11/20 | 6/20 | 3 | 41.4 | 918,501 | 0.264664¹ |
| Code | Low | 13/20 | 9/20 | 1 | 98.2 | 968,471 | 0.348937 |

The errors, timing, tokens and cost columns describe the new questions. Each attempt used a fresh workspace, public search with Brave fallback and Luna for text and vision. The original limits were 20 model calls, 50 actions, 300 seconds and 12,000 characters of context. Predictions were sealed before scoring. The course denominator includes two outages.

¹ One program review returned HTTP 400 without usage. Reported totals include vision and cache charges. Search fees and local compute are excluded.

The reviewer approved 16 answers on the development questions. Twelve of those matched. Four attempts ended without a concrete choice and one failed during review. All five counted as misses.

</details>

## Luna and Mini on the course set

Eight configurations of build `a5ecd1b` used the same 20 familiar questions and five attachments, with fresh workspaces and live retrieval with Brave fallback. Mini matched 20/40 with reasoning off and 31/40 with low effort. Luna matched 24/40 in both settings. Six Luna answers improved and six regressed. Identical totals can conceal instability.

<details>
<summary>All 160 traced attempts by model, agent and reasoning setting</summary>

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

Scoring ignored case and outer whitespace and included best efforts. Of 70 approved answers, ten missed the reference. The estimated model cost was USD 4.5391 across 7,490,422 reported tokens, including vision. One failed request lacked usage before a successful retry. Search, hosting and local compute are excluded. The [trace guide](../traced-experiments.md) explains how to inspect a local run.

</details>
