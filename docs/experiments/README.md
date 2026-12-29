# Experiment record

Start with the [engineering case study](../case-study/engineering.md) for a step-by-step account. The [evaluation summary](../review-log.md) explains the main decisions. Historical revision labels refer to the original experiments. This standalone edition includes aggregate reports and [synthetic examples](../../datasets/README.md). Live runs can incur charges.

| Stage | What to compare | Record |
|---|---|---|
| Early trials | Curated inputs, fresh tools and score inflation | [Progress](../progress.md) · [matched trials](../matched-trials.md) |
| Removal of targeted solvers | General behavior after `59e980d` | [Baseline and local-model diagnosis](../baseline-59e980d.md) |
| First transfer test | Same revision on familiar and new tasks | [Frozen Luna comparison](../unseen-eac0cb8.md) |
| Course tracing | 160 matched attempts | [Luna and Mini](../course-a5ecd1b.md) · [trace fields](../traced-experiments.md) |
| Decision strategy | 720 attempts across three modes | [Review log](../review-log.md) · [experiment commands](../experiments.md) |
| Development | `eac0cb8` → `2a87085` → `13b71e8` | [Before and after](../case-study/engineering.md) |
| Frozen course and holdout comparison | `7a0803f`, Luna low, review, Tavily | [Section 021](../review-log.md) · [cohort protocol](../unseen-evaluation.md) |
| Post-freeze diagnostics | Ranked-wrapper and independent-sum checks | [Offline follow-up](../review-log.md#offline-follow-up-from-the-course-regression) |
| Answer mode default | Compare Final, Review and Direct on development inputs | [Section 022](../review-log.md#022--default-answer-selection) |
| Notebook repeatability | Source availability, time limits and optional reuse of original media | [Section 023](../review-log.md#023--notebook-inputs-and-incomplete-inspections) |
| Controlled workflow checks | Original scripted decisions and the extra decision after a tool succeeds | [Protocol](../../evaluations/PROTOCOL.md) · [Decision handoff](../../evaluations/HANDOFF.md) |
| Evidence visibility | Compare adaptive and fixed context allowances on identical evidence | [Context study](../../evaluations/CONTEXT.md) |

## What a comparison means

An attempt is one model, agent, reasoning setting and answer mode on one question. The first transfer set became development data. The final 13-item holdout was scored once and is no longer unseen. Earlier notes about reserving those tasks describe the state at the time. The official GAIA test set has not been evaluated here.

The main metric includes outages in its denominator. A separate scored-only measure can exclude outages if clearly labeled. Review coverage counts attempts reaching evaluation. Approval is the workflow's final verification flag. Report false approvals and correct answers without approval alongside the exact score. The latter includes cases that never reached review.

Model cost uses known usage receipts. Live source availability, rate limits, search settings, tool visibility and call budgets can differ between revisions. The [workflow profiler](../../scripts/profile_workflow.py) compares request sizes and call counts on a fixed set of mocked interactions. It cannot measure accuracy, live latency or provider charges.
