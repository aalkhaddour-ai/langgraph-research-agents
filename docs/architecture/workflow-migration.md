# Workflow migration

## Baseline at `a38010c`

Both agents accepted a question and an optional file ID and returned a prediction. The default profile allowed 50 calls and 300 seconds. The full baseline passed 855 tests. Graphs for this snapshot remain available from Git at `a38010c:docs/diagrams/`. Each measurement below applies to the fixtures and code of its own revision.

| Agent | Scenarios | Mock requests | Context bytes | Instruction bytes | Total bytes |
|---|---:|---:|---:|---:|---:|
| LLM | 8 | 57 | 41,504 | 329,923 | 648,117 |
| Code | 8 | 39 | 17,065 | 207,861 | 409,254 |

## Earlier migration profile

These historical migration measurements used the same local mock transport and revised fixtures. Each row covers eight scenarios.

| Agent | Mock requests | Context bytes | Instruction bytes | Total bytes |
|---|---:|---:|---:|---:|
| LLM | 57 | 56,298 | 330,785 | 822,521 |
| Code | 37 | 27,793 | 183,862 | 334,749 |

The LLM sends more bytes per request. Its action schema now lists valid argument combinations for each role, including assignment scope. Readers that accept identical arguments share a variant after permission filtering. The role contexts also include explicit source requirements, progress and remaining resources. These byte totals include the serialized schemas. They do not measure billed tokens.

Two Code scenarios changed behavior. A failed operation can now trigger repair before a repeat. An unaffordable program is refused before dispatch to protect review capacity. The lower request count includes those different paths. Treat this as a regression profile, without inferring an accuracy or speed improvement.

## Profile at `c610039`

Run `python scripts/profile_workflow.py` from the repository root to measure the checked-out code. The profiler ran eight scripted scenarios per agent on this revision.

| Agent | Mock requests | Context bytes | Instruction bytes | Total bytes |
|---|---:|---:|---:|---:|
| LLM | 57 | 60,042 | 445,820 | 1,221,539 |
| Code | 45 | 39,044 | 314,523 | 689,879 |

The request totals include the schema and other request fields. The fixtures and the number of decisions can change across revisions. Use [matched live trials](../matched-trials.md) to compare accuracy and billed usage.

## Updating local callers

Import `LLMAgent`, `CodeAgent` or `create_agent` from `gaia_agent`. Use `create_agent("llm")` or `--agent llm` for the model-led workflow. The [source map](README.md#find-the-same-responsibility-in-both-agents) links each class to its graph and controller.

- Set `answer_mode` to `"review"`, `"direct"` or `"final"`. Both `evaluate.py` and `scripts/run_trials.py` take `--answer-mode`. The default for ordinary runs is Final. The staged test release pins Review.
- Replace `verify_answer=True` with `answer_mode="review"` and `verify_answer=False` with `answer_mode="direct"`. The recorded verification flag in archived trials remains readable.
- Choose a [budget profile](../experiments.md#run-settings) or set `max_calls` and `timeout`. Configure evidence tokens using `ContextConfig`. The obsolete `max_iterations` and `context_chars` arguments have been removed.
- Use current request roles in both model settings and context budgets. Older traces keep their original receipts. At the API message level, `assistant` still identifies the speaker. The Basic agent also has a genuine [assistant node](../../gaia_agent/agents/basic/assistant.py).

| Earlier role in a recording | Role for new requests |
|---|---|
| `assistant` | `director` for the next action, `final_decision` for the final choice |
| `final_selection` | `final_decision` |
| `investigator` | `delegated_researcher` |
| `compiler` | `code_writer` |
| `evaluator` | `answer_evaluator` |

## Where to check the behavior

| Responsibility | Shared boundary | Offline coverage |
|---|---|---|
| Input access and lineage | [Input roles](../../gaia_agent/memory/inputs.py) and [authorized storage](../../gaia_agent/memory/store.py) | [Access](../../tests/test_authorized_inputs.py) and [loaders](../../tests/test_source_loaders.py) |
| Role-specific context | [Working memory](../../gaia_agent/memory/working_memory.py) and [context selection](../../gaia_agent/memory/context.py) | [Recording](../../tests/test_execution_recorder.py) and [scoped execution](../../tests/test_scoped_execution.py) |
| Planning and revision | [Response contract](../../gaia_agent/agents/planning/contracts.py) and [task obligations](../../gaia_agent/agents/planning/requirements.py) | [Replanning](../../tests/test_planning_revisions.py) and [instructions found after a plan](../../tests/test_late_instructions.py) |
| Budget and retries | [Run budget](../../gaia_agent/budget.py) and [retry scope](../../gaia_agent/tools/retrieval.py) | [Profiles](../../tests/test_workflow_settings.py), [provider failures](../../tests/test_model_recovery.py) and [search](../../tests/test_search_budget.py) |
| Decisions and submission | [Director](../../gaia_agent/agents/director.py), [review snapshot](../../gaia_agent/agents/review/snapshots.py) and [formatter](../../gaia_agent/agents/formatting.py) | [Both graphs](../../tests/test_director_workflows.py), [independent review](../../tests/test_review_snapshots.py) and [answer modes](../../tests/test_output_paths.py) |

Read the [profile values, minimum budgets and graph safeguards](../experiments.md#run-settings) with the tests. In Review mode a correct reference match alone cannot establish that the agent inspected a required source. An explicit search instruction requires cited source evidence linked to discovery. Inspect the event that produced the finding, its supporting artifact and the evaluator's view.

## Migration map

| Earlier planner fields | Consumers to check | New owner |
|---|---|---|
| understanding, objective, deliverable, subgoals | Context, planner, controllers, reviewer | Goal, constraints, subgoals and output contract |
| answer_type, count_label, output_format, sort_order | Formatting, selection, evaluation | Output contract and count requirement |
| selection_rule, selection_inputs, selection_unit | Inventory, computation, classification, review | Task constraints, sourced inventory, completeness checks |
| verification, method, derivation, calculator | Program writer, both controllers, evaluator | Task requirements, execution record and independent checks |
| approach, defer_solver, first_lookup | Planning policy and both directors | Dependency readiness and capability choice |
| page, evidence_need, frame_task | Readers, source policy, evaluator | Source constraints, media capabilities and coverage |
| difficulty, actions | Both controllers | Progress and remaining budget |

The existing tests for LLM routing, Code execution and output paths cover successful decisions, revision, review, tool outages and fallbacks. Fixtures that count iterations, require a full transcript, inspect legacy schema fields or assert old graph labels were migrated along with their consumers. Historical model roles remain meaningful for earlier traces.
