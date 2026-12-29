# LLMAgent

Use `LLMAgent` to see how a model chooses what to investigate after each observation.
In the [GAIA notebook](../notebooks/01_gaia.ipynb), set `AGENT = "llm"`, choose a
zero-based `INDEX`, then follow the [live run instructions](../notebooks/README.md#run-a-live-question) to enable `RUN_GAIA`. Live calls can incur charges.
To try the first question from the project root, run

```sh
python evaluate.py --agent llm --limit 1
```

## Follow one investigation

1. The [planner](../gaia_agent/agents/planning/planner.py) records the goal, constraints, requested output and subgoals. If a necessary instruction lives in an attachment it can first request a focused inspection.
2. The [director](../gaia_agent/agents/llm/controller.py) selects the next authorized operation. It can replan or delegate focused research with multiple source references. Delegates share the parent’s authorized store, memory and budget.
3. An operation produces a workflow event and can yield observations. Its [report](../gaia_agent/agents/delegation.py) tells the director what was requested, what succeeded and what the result covers. Even a whole-question calculation returns for a decision. A subtotal can satisfy a subgoal. The director checks what remains before requesting another operation or proposing an answer.
4. The default Final mode gives the director one tool-free selection call. In Review mode the answer evaluator sees the current requirements, one proposal and relevant evidence. The director keeps previous attempts for recovery. After selection the answer assembler packages the result. Both graphs end at the same [formatter](../gaia_agent/agents/formatting.py).

## Output validation

When the director proposes an answer, it gives the supporting observation IDs and the [conclusion](../gaia_agent/tools/contracts.py) before the answer itself. It checks what follows from the reported details, including any disagreement with the reader's interpretation. Final selection gives the cited observations priority within the context budget. A [grounded comparison](architecture/glossary.md#what-can-a-correction-change) can correct an inference in the same tool-free call.

For the unchanged answer, `metadata["investigation_confidence"]` reports the proposer's estimate. In Review mode the answer evaluator supplies a separate `confidence` value. Replacing the answer drops the original estimate. See the [paired workflow tests](../tests/test_investigation_conclusion.py).

Both agents distinguish a completed decision from an [interrupted selection](../tests/test_final_recovery.py). An incomplete response can receive one larger output allowance within the remaining budget unless a token cap was configured. Each dispatch is charged. On interruption, only a director conclusion that explicitly assessed sufficiency and has current supporting evidence or a matching audited result may survive as unverified `best_effort`. Metadata records the failure. No usable support means an empty answer. Refusals, explicit gaps, mandatory verification and terminal outages keep their own outcomes.

The initial plan specifies the requested representation. Replanning preserves it unless a recorded correction is grounded in the original request, a caller-designated instruction or an unsupported restriction that must be removed. Both agents preview that representation before evaluation, including for
Python results. A failed format check blocks approval and returns a concrete
gap to the normal correction loop. The evaluator still judges meaning and
evidence independently. The formatter cannot grant approval.

One name can contain multiple words. Use `word` for explicit one-word
requirements and `literal` when punctuation is meaningful. Plain text can
lose a surrounding quote or sentence stop around a single alphabetic word.
The calculation unit and the instruction to print it are separate. A decimal
with two places and a declared unit of `GBP` and symbol `£` renders
`£1,234.5` as `1234.50` when no printed unit is requested. The formatter
never converts currencies, rounds away significant digits, selects a name
from prose or drops list members. Those decisions need evidence or reasoning.
An ordered list keeps duplicates. A literal preserves punctuation and zeros.

The director checks the selected answer against the output contract. A failed
explicit constraint can trigger a repair. If it remains unsatisfied, the agent
can return an empty answer with status `unresolved` and a format issue.
An inferred formatting preference can be relaxed. Counts still require a
nonnegative integer. The answer assembler and formatter make no model calls.
Inspect `agent.last_run["output_validation"]` for the mechanical check and
`result.metadata["verified"]` for evidence approval. Neither predicts an
exact match against the reference.

## How both agents plan

A single initial model response is either `context_required` (missing information, reason and likely sources) or `plan_ready`. A completed plan contains `understanding`, `output_contract` and `subgoals`. The planner can leave subgoals empty. Each target has a stable ID, prerequisites named by ID and success criteria. The parser rejects cycles and unknown dependencies.

The director checks permissions and remaining budget before acquiring missing context. Committing a plan records the revision. The controller schedules eligible tasks and the researcher or code writer chooses a method. Review obligations come from the task. Replanning is useful when assumptions change, and an unchanged request for missing context needs new evidence before it can repeat.

## How both agents review an answer

The planner suggests targets. [Web research](web-research.md) defines its own
checks for missing information. The evaluator sees the question, attachment
metadata, one candidate, observations and any relevant computation. It derives
the necessary facts independently of earlier verdicts. The approved output, evidence revisions and relevant inputs must still match at submission.

Each assessment has `fact_checks` with a claim, its basis and references.
A given quotes the question. A familiar stable fact can use
`common_knowledge` with no citations. Requested sources and file contents
still need direct inspection. An observed fact cites evidence IDs or the
current Python result (`facts`). Python checks that the references exist.
The evaluator judges whether they support the claim. A missing requirement
or unresolved contradiction prevents approval. Optional corroboration belongs
in `concerns`. Confidence is a qualitative assessment.

For a list or count over identified items, the independent reviewer checks
one decision per occurrence, including exclusions. For a count over text
in a supplied file the researcher can request all slides, pages, rows or
lines. Large or incomplete inventories cannot be approved. The reviewer
sees the original inventory without the program's judgments. Python
compares the decisions and sums the flags for a count.

The same reviewer call returns a bare `derived_answer` from the checked facts.
Python applies the planned format and compares it with the proposed value.
A mismatch, empty result or echo of the task blocks approval, even when the
support summary mentions the right answer. A correction needs its own review.
The reviewer sees the current candidate, so this is a consistency check,
not a second blind prediction.

For example, a question may supply that exactly one record satisfies its filters.
A record matching all filters can then identify the answer. A second credible
match creates a conflict. If the task asks how many records qualify, proving
coverage is part of the task. An incomplete excerpt cannot establish the count.

## Inspect the evidence

Set `SHOW_TRACE = True` for plans, actions and reviews. Use `SHOW_LLM_IO = True`
to inspect model requests and replies. Keep traces private as they can include
source content. After a successful run, try this in a notebook cell.

```python
run = llm_log.investigation
print(result.answer, result.metadata)
for plan in run["plans"]:
    print(plan["understanding"]["goal"], plan.get("subgoals", []))
print(run["attempts"])                   # Candidates and assessments
print(run["calls_by_role"])              # Includes retries and the final decision when used
print(run["memory"].context.findings("director"))
print(run["memory"].unresolved_issues())
if run["reviews"]:
    print(run["reviews"][-1])            # Input to the last review
```

File IDs identify catalog entries. A content digest identifies the bytes, which several entries can share. Working memory links findings and operations to events. Use `get_observations` to select only observations. Use `run["memory"].excerpt("e1", 0)` to read more of a long finding.
For computations, the director can inspect its [local Docker workspace](python-workspace.md),
install dependencies and run snippets that share files across steps.
For a planned formal solution it delegates
to the [shared code writer and program reviewer](code-agent.md#solver-discovery).
The director retains control over evidence requests and final evaluation.
A successful calculation gets an observation ID linking the program, its
input IDs and the returned facts. Delegated programs support offline replay.
Both agents can delegate [measurements across video frames](code-agent.md#video-measurements)
to a coding agent. You can inspect the resulting table and replay the calculation.

## Recovery and progress

The [graph](../gaia_agent/agents/llm/graph.py) returns to the director after each operation or evaluation. A transient failure can lead to bounded retries. A different tool or query is a new strategy. A blocked operation supplies feedback for reassessment. An arbitrary number of stalls cannot certify an answer.

Finite profiles protect requests and time needed to finish. See [budget settings](experiments.md#run-settings). `force_best_answer=False` requires independent verification. It selects Review automatically if the mode is omitted. Explicitly combining it with Direct or Final raises a configuration error. Even when best effort is allowed, an inaccessible mandatory source blocks an unsupported fallback. Inspect `result.metadata` for verification, gaps and the stop reason.
