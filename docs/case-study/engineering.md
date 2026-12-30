# How two LangGraph agents learned to check their work

**The engineering question** was whether an agent that writes and executes a program can solve research tasks more reliably than an agent that chooses an action after each observation. Both can call the same tools. Their main difference is who controls the order of the work.

The most useful finding was a failure. A program correctly summed every number it received, yet answered for one row of a larger file. To catch that mistake, the system had to separate access to the file, inspection of its structure, selection of the relevant rows, calculation and verification. A successful Python exit alone could never establish that the agent had answered the question.

![System overview](../diagrams/system.svg)

The [frozen course and holdout comparison](../review-log.md#021--course-regression-and-one-time-holdout) used **Luna with low reasoning and answer review**, frozen at `7a0803f`. Code matched 19 of 20 familiar questions and 10 of 13 previously reserved questions. LLM matched 14 and 9 respectively. The second comparison amounts to a one-question lead. These are local results with different reference sources. The current default is [Final](../review-log.md#022--default-answer-selection). The scores here describe the frozen Review configuration. No official benchmark result is claimed.

Short revision labels identify the original experiments. The [experiment record](../experiments/README.md) preserves the measurements, and the [graph gallery](../architecture/README.md#five-historical-builders) includes the earlier diagrams. This checkout has its own Git history.

## 1. Start with one action at a time

The [basic agent](../../gaia_agent/agents/basic/graph.py) preserves the teaching version. The model receives a question, asks for a tool or answers, and reads any tool result on its next turn. LangGraph stores messages and routes control. The graph below comes from the current builder. The original course exercise predates the first recoverable Git snapshot.

![Basic assistant with a tool loop](../diagrams/basic.svg)

A first improvement separated fetching from reading. A URL may be reachable yet contain no support for a proposed answer. The page subgraph passes retrieved content and a focused query to a reader. The reader returns observations. The main conversation does not need the entire document.

![Download a page and find a fact](../diagrams/page.svg)

**What broke.** A model could reuse a search snippet as an answer, confuse an inaccessible source with missing information, or keep issuing near-identical calls. Debugging required the actual request, response and tool event, plus which reference supported the answer. A route log alone could not distinguish these cases.

**How to read the figures.** The agent, page and web graphs come from compiled LangGraph builders. Dashed lines represent conditional branches. The other small diagrams explain logic inside nodes. They do not imply an extra model call at each box. The [graph index](../architecture/README.md) distinguishes those two kinds of figure and links to the original Mermaid sources.

## 2. Compare two ways of controlling the same tools

By the earliest recoverable commit, `e1f0e19`, both architectures were present. These snapshots reproduce the edges from the historical builders, compiled with inert callables. They show control flow, without regenerating any answers.

![Earliest recorded LLM graph](../diagrams/llm-e1f0e19.svg)

![Earliest recorded Code graph](../diagrams/code-e1f0e19.svg)

In Review mode, the [LLM graph](../../gaia_agent/agents/llm/graph.py) gives the director the routing decision. It can ask for more evidence, delegate a focused investigation, request Python, replan, or send a proposed answer for review. The answer evaluator returns an assessment to the director, which decides what to do next.

![Current LLM review graph](../diagrams/llm-review.svg)

In the [Code graph](../../gaia_agent/agents/code/graph.py), the director uses Python to choose the next route. Each specialist updates part of the state, then control returns to a Python routing function. A plan records the objective and what is missing. A researcher chooses an action. The code writer produces a function. The Python runner executes it in a sandbox. Two different reviews can now check the computation and then the proposed answer.

![Current Code review graph](../diagrams/code-review.svg)

The LLM agent can also use Python. Its `code_delegate` enters the Code graph at `code_writer`, sharing the parent’s observations and computation request. The parent owns the final decision. The corresponding experiment tests orchestration as well as model behavior.

![Delegation into the computation loop](../diagrams/delegate.svg)

## 3. Learn from the first apparently perfect result

An early Qwen run matched all 20 course references with curated inputs, including previous observations and task-specific joins. In another experiment the best GPT result with fresh stores and common tools was 12/20. Subsequent tuned Mini runs reached 20/20 on the familiar set, with specialized readers and answer corrections. In one, 17 were supported and three were best efforts. Those experiments changed the evidence and the application as well as the model.

At `59e980d` the project removed the question-specific solvers and routing rules. The [general baseline](../experiments/README.md#general-baseline) recorded 11/20 for each Mini low-reasoning agent. The drop made a shortcut visible. It also created a useful engineering baseline. A reusable fix must still work when the inputs, labels, domain and correct answer change.

| Stage | What was available | Local matches | What it establishes |
|---|---|---:|---|
| Curated Qwen | Reused evidence and targeted joins | 20/20 | The supplied material was sufficient |
| Early matched trials | Fresh stores, common tools | Best GPT 12/20 | Tool use mattered |
| Tuned Mini | Specialized readers and routing | 20/20 | Familiar cases could be solved |
| General Mini low | Targeted paths removed | 11/20 each | Baseline after cleanup |

These are separate experiments. The table cannot isolate a single change. See the [early trials](../experiments/README.md#early-trials) for conditions and the [scoring notes](../experiments/README.md#what-a-comparison-means) for comparison limits.

## 4. Specify what a plan must accomplish

![Planning from metadata and updating with observations](../diagrams/planning.svg)

A planner once wrote a proposed value into the deliverable. A downstream component repeated it without independently solving the problem. A different plan specified a filtering rule without covering the full set of items. Both failures came from ambiguity about what had to be done.

The [planner](../../gaia_agent/agents/planning/planner.py) works from the question, attachment metadata, registered tool descriptions and relevant state. Its [contracts](../../gaia_agent/agents/planning/contracts.py) describe a missing context request or a plan with the task, output contract and subgoals. The director routes the next action. A deliverable specifies what belongs in the answer. It should leave unknown values unresolved. An initial lookup can precede a computation. A new observation can change the plan.

Three distinctions matter during review.

- A fact supplied in the task can be used as a premise. A claim extracted from a source needs a traceable observation.
- An attachment ID establishes availability. Only inspecting the file can establish its contents and coverage.
- An optional cross-check is a suggestion. A computation needed to support the answer must produce an observable result. A tool name in a plan is insufficient.

The application omits irrelevant tool fields where the selected action permits it. A small plan and bounded history reduce repeated text. They can also hide useful context. During diagnosis, compare the actual request to the evidence store before assuming the model ignored a fact.

## 5. Acquire evidence without leaking answers

![Run-local files and provenance](../diagrams/evidence.svg)

Each matched attempt gets its own evidence store. A source may be reused within one question. The next question or configuration starts with fresh local state. Interactive notebook runs can [reuse the original recording](../review-log.md#023--notebook-inputs-and-incomplete-inspections) to hold the input steady while repeating the analysis. `3b6d3a8` moved isolation out of prompt text. A random run identifier in a prompt cannot prevent an application from reusing a downloaded file. Provider-side token caching is a separate accounting field.

The store holds bytes and provenance. The working history records references, observations, failures and limitations. A reader can inspect selected material without copying an entire document into every model call. A caller may [delegate the assignment to a document](../architecture/glossary.md#who-can-define-the-task). Other documents supply evidence. Neither path grants extra permissions. A relevant source can still provide strong factual evidence.

![Web research graph from the actual builder](../diagrams/web.svg)

**Before.** One broad search could emphasize a topic while missing the relationship being asked about. Some results pointed straight to benchmark logs.

**After.** The web graph interprets the information gap, issues a bounded group of queries, ranks candidate sources against that gap, reads several relevant pages and checks coverage before a second round. The model supplies the search intent. The provider retrieves results. Code limits requests and filters potential answer leakage. A 50 MB download limit is separate from the text budget for a reader. A high-ranked snippet is still only a lead.

![Recovering from service and program failures](../diagrams/recovery.svg)

A failed download can warrant a bounded retry. Repeating a successful lookup without a new objective usually wastes calls. Persistent service errors must remain visible in evaluation. The course comparison counts one retrieval outage in the attempted denominator. Removing it changes the result from 33/40 to 33/39.

## 6. Follow a file all the way through the Code agent

The tracked example asks for the number of parcels received. The CSV has four depots, two numeric columns, a zero and a repeated value. That makes it possible to spot a wrong column, a first-row shortcut or a mistaken deduplication.

![Workspace setup and execution](../diagrams/environment.svg)

**The earlier failure.** An automatic workbook preview exposed the header and first row before the planner decided how to inspect the file. Some programs then calculated with the preview. In an earlier comparison, nine of 18 Code attempts skipped the spreadsheet reader and each returned the first-row total. Of the nine that used it, four executed Python that produced the correct total. Another relied on arithmetic performed by the reader. These are diagnostics from one question, not estimates of general performance.

**The change.** Spreadsheet inspection became an explicit action. The spreadsheet reader returns data and structure. It no longer receives the question as an invitation to answer it. A generated program can open the original attachment in its workspace, inspect headers and dimensions, and compute across the intended scope. The controller separately records which files were available.

The [executor](../../gaia_agent/agents/code/execution.py) builds `inputs.json` and maps evidence IDs to sandbox filenames. The following teaching example uses the real driver interface and the fictional dataset. It is not a snippet of a benchmark solution.

```python
def solve(inputs):
    """Sum the received column across all rows in the supplied delivery file.

    Args:
        inputs: Per-attempt file map, attachment metadata and observations.
    Returns:
        A structured answer with the attachment ID and a row-count audit.
    """
    import csv

    ref = inputs["attachment"]["id"]
    with open(inputs["files"][ref], encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    amounts = [int(row["Received"]) for row in rows]
    return answer(sum(amounts), evidence=[ref], facts={"rows": len(rows)})
```

The result is 11 from four rows. The two threes must both contribute. Checking the total against a second sum over the same truncated row list would still miss an omitted depot. An independent source read is what checks coverage.

![Independent sum inventory and arithmetic replay](../diagrams/sum.svg)

In a recorded regression a correct expression was too long for a miscounted expression budget. Another expression ran successfully while omitting two terms. `19f1256` counts expression nodes correctly and compares a source-derived inventory of terms with the submitted sum, preserving duplicates. A replay caught the omission. A new live accuracy measurement is still needed.

## 7. Make failure and repair explicit

The code writer is a model call that produces Python. The runner executes `solve(inputs)` inside the sandbox and validates its response. A Python return value and the eventual benchmark answer have different formats.

| Program output | Meaning | Next responsibility |
|---|---|---|
| `answer(value, evidence, facts)` | A computation result with inspectable support | Audit the execution, then decide whether the result covers the task |
| `need(action, source, text)` | An observation is missing | Controller acquires it or hands back to the parent |
| `revise(problem, facts)` | An invalid assumption or recoverable failure | Code writer revises within budget |
| Bare string or no return | The driver contract failed | Diagnose the return path |

![Earlier graph with the pre-execution review](../diagrams/code-2a87085.svg)

An earlier program reviewer could reject code for missing an optional extra check, or misread a correctly transcribed value. Three consecutive rejections could exhaust an attempt without a single execution. Rewriting the program also hid repeated failures when retry detection included the entire code string.

![Current execution and audit order](../diagrams/audit.svg)

At `13b71e8` execution moved ahead of the model audit. Interface checks and sandbox limits still apply first. Redefining the driver helpers inside `solve` is a preflight error. An offline, restricted workspace runs valid code. The program audit can challenge a hardcoded answer or an input contradicted by a source. A disagreement over interpretation belongs with the answer reviewer. Repeated underlying failures should trigger escalation even when the code changes.

In the paired development runs, six attempts stopped at repeated pre-execution rejection before this change and zero did afterward. Answer review coverage rose from 26/40 to 32/40. Several other changes landed in the same interval. These observations support the diagnosis without proving how much each change contributed.

For a supplied script, distinguish a request to describe its behavior from a request for its result. Only the latter can justify direct execution of the attached input through the restricted path. Arbitrary web content has no such permission. A complete static argument can also establish the result, including when a run times out. See [workspace constraints](../python-workspace.md).

## 8. Choose a method that fits the evidence

At `f1547c1` capability discovery made the environment part of planning. The model can ask which libraries or executables are available. Discovery alone cannot establish that the agent used one.

![Recorded capability-era graph](../diagrams/code-f1547c1.svg)

### Arithmetic and classification

A solver is excessive for a subtraction between two sourced numbers. The calculator evaluates bounded expressions with exact decimal inputs. Exact ties round away from zero by default. Scale is a separate concern. A value expressed in thousands needs a division as well as any requested rounding. A deterministic calculator cannot correct a model that selected the wrong operands.

![Selection by complete inventory and blind audit](../diagrams/classification.svg)

For selection and counting, the agent needs a decision for each member of the input set. A program can apply a rule consistently and still encode the wrong definition. A second reading can assess the items without seeing the program's judgments. Agreement can support a classification. A disagreement should focus the next check on the disputed item. A model-generated table alone is circular evidence.

In an earlier list diagnostic, seven correct answers received just one approval. A later small test saw six approvals among eight correct answers. Those probes used different cases. The value of the change is that disagreement is now inspectable. It does not show that consensus guarantees truth.

### Reading a state from an image

![Image to solver with independent state check](../diagrams/image.svg)

Some visual questions have two independent failure points. The reader might transpose the board or confuse similar pieces. A program might then encode different positions from those recorded by the reader. A tool call can contain multiple model passes, including crops and checks of disputed positions. The application compares a readback from the solver's native state with the recorded input. This can catch flipped coordinates even when the program runs cleanly. The check cannot recover an error shared by both readings.

![Ranked comparison and support](../diagrams/ranked.svg)

For a ranked decision, a stable winner at multiple work limits with a clear lead can provide strong support. The checker uses a positive winning score and a runner-up at most half as large on the applicable scale. Multiplying both scores by 100 should preserve that decision. Two close alternatives remain weak. These checks belong to suitable ranked searches. Ordinary facts need no runner-up. A strong empirical result still falls short of a formal proof.

A previous run recognized the need for a solver, inspected an image and proposed a move without ever executing the planned search. The remedy was to keep required work pending and look for the actual result. In a trace, compare the plan, native state, execution result and review in that order. Distinguish an installed engine from a returned score.

### Reading a changing scene

![Sampling, identification, aggregation and targeted recovery](../diagrams/video.svg)

The media pipeline separates retrieval from visual analysis. Metadata can resolve some questions. Others require the actual frames or audio. A local scan can use time coverage, encoding keyframes and visual changes. An encoding anchor helps a decoder reconstruct frames. It does not guarantee a distinct scene or a useful viewpoint.

In an earlier diagnostic, roughly 3,000 frames became 180 samples. Batches of up to 16 images produced individual time-indexed observations. Separate detailed views helped resolve uncertain labels. The agent then used generated code to aggregate within each instant. A maximum across frames is different from the number of types visible anywhere in the video.

Two runs could receive identical overview frames and choose different close-ups because the selection algorithm read model-produced descriptions. Deterministic aggregation faithfully repeated a mistaken identification. To debug that case, hold the image inputs fixed, inspect intermediate labels before counting, and check whether stronger evidence can reopen exclusions. Sparse observations bound what was seen. They cannot by themselves certify an exhaustive maximum.

The [current reader](../code-agent.md#video-measurements) schedules all selected samples. It preserves their timestamps, image IDs and descriptions. Neighboring frames provide temporal context. The director decides whether another tool request is warranted. A complete inspection of the selected samples can still miss a brief event between them.

## 9. Separate support, decision and presentation

![Review and downstream checks](../diagrams/verification.svg)

The [evaluator](../../gaia_agent/agents/review/evaluator.py) receives the question, a candidate, the requested format and relevant evidence. It assesses that candidate without seeing earlier verdicts. The controller can retain those earlier verdicts to recognize repeated work. Local checks can reject unsupported citations or a mismatch with the requested output. A confidence label alone does not determine acceptance.

One failure loop kept revisiting a correct monetary total because a reviewer wanted a currency sign while the output formatter removed it. A better comparison uses the same normalization on both values and asks whether the question specifically requests a displayed sign. A denomination does not automatically require a symbol. Count answers can also be serialized as integers without a redundant decimal. These presentation choices affect exact-text scoring.

![Output formatting and validation](../diagrams/format.svg)

The shared formatter is visible in the historical `ce60747` graph. Earlier failures mixed missing evidence with presentation mistakes. Investigating a source again is expensive when only a representation needs repair.

![Shared formatter in the recorded Code graph](../diagrams/code-ce60747.svg)

The experiment varied the final decision while retaining program checks. These are three alternative paths through [answer_selection.py](../../gaia_agent/agents/answer_selection.py).

![Three decisions using the same final formatter](../diagrams/decisions.svg)

- **Review** gives a separate evaluator the candidate and supporting observations. The main agent can repair issues or finish.
- **Direct** selects the first eligible proposal for assembly and formatting. Program audit still applies to generated solutions.
- **Final call** gives one tool-free model call the proposal and available context. This can correct an answer or replace a correct proposal with a worse one. Earlier traces showed that an unexplained replacement was particularly hard to diagnose.

![Direct submission in the LLM graph](../diagrams/llm-direct.svg)

![Final call in the Code graph](../diagrams/code-final.svg)

A resource limit can also lead to a best-effort decision. The formatted answer and verification status are separate. A missing evidence check must stay visible even when the agent supplies a useful answer. A terminal tool outage is tracked separately.

## 10. Read the experiments in order

![Frozen evaluation and reference boundary](../diagrams/evaluation.svg)

A logged attempt is a single question under one configuration. Multiple configurations on the same input are correlated. Local exact match here compares stripped, case-normalized outputs against the designated reference. The community course labels, GAIA validation references and an official leaderboard score have different meanings. Model spend uses known receipts. Search, local compute and missing receipts can add cost.

### Did review help?

The [720-attempt study](../review-log.md#comparing-three-answer-modes) evaluated three models, two agents, two reasoning settings and three decision modes on the original 20 questions. This slice keeps low reasoning fixed. Each cell is a count out of 20.

| Model and agent | Review | Direct | Final call |
|---|---:|---:|---:|
| Nano LLM | 12 | 9 | 12 |
| Nano Code | 9 | 13 | 10 |
| Mini LLM | 16 | 12 | 13 |
| Mini Code | 13 | 13 | 14 |
| Luna LLM | 12 | 10 | 13 |
| Luna Code | 14 | 12 | 13 |

Review helped Mini LLM here. Nano Code did better without answer review. Luna Code with review gave a useful cost-conscious development setting. The project narrowed routine comparisons to Luna and Mini with low reasoning and kept both agents. This was a budget decision. The table gives no reason to assume every model benefits from an extra reviewer.

### Did improvements transfer?

At `eac0cb8`, four Luna configurations matched 47/80 course attempts and 30/80 attempts on newly introduced questions. Each side comprised 20 unique tasks. The gap exposed the danger of choosing fixes entirely from familiar failures. That second set became development data once its errors informed changes.

| Development revision, Luna low | LLM | Code | Combined | Calls | Known USD | Wrong approved | Correct unapproved |
|---|---:|---:|---:|---:|---:|---:|---:|
| `eac0cb8` | 8 | 9 | 17/40 | 529 | 0.6704 | 2 | 9 |
| `2a87085` | 10 | 10 | 20/40 | 742 | 0.9867 | 5 | 14 |
| `13b71e8` | 12 | 10 | 22/40 | 613 | 0.7948 | 4 | 11 |

The middle revision improved accuracy while increasing calls and wrong approvals. The last comparison gained two matches and used 129 fewer calls, about 17% fewer. Solver plans fell from 24 to 13 across the last two sets of 40. An arithmetic shortcut and execution before audit were among several changes. Retrieval and budgets varied across the broader series. The numbers are observations from successive revisions, without controlled attribution to a single change.

One development label depends on a disputed interpretation of a constraint. It remains in the score. Adjusting a prompt to force that label would compromise the comparison.

### What stayed unseen?

The last 13 questions were reserved until both agents were frozen. Course predictions were sealed before the reserved run. Reserved predictions were sealed before scoring. The holdout has now been consumed. The case study and trace viewer are for retrospective inspection.

| Frozen `7a0803f` | Exact / attempts | Reached review | Approved | Wrong approved | Correct unapproved | Calls | Known USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Course LLM | 14/20 | 18 | 12 | 3 | 5 | 231 | 0.2845 |
| Course Code | 19/20 | 20 | 13 | 0 | 6 | 254 | 0.3117 |
| Reserved LLM | 9/13 | 9 | 4 | 0 | 5 | 202 | 0.2089 |
| Reserved Code | 10/13 | 12 | 6 | 1 | 5 | 213 | 0.2270 |

Both agents matched eight reserved inputs. Code alone matched two, LLM alone matched one and both missed two. Review approved nine of the 19 correct attempts and one incorrect attempt. That is 90% precision among the ten approvals and 47% recall among correct attempts. It is a small sample. The operational lesson is to inspect both wrong approvals and correct answers that never received approval.

The 66 frozen attempts consumed 900 model calls. Known usage cost about $1.0321. Four calls lacked receipts and 264 search requests are excluded. The Code course candidate preserves the entire preselected run, including its miss. Mixing successful variants per question would invalidate this comparison.

## 11. What remains unresolved

1. **Coverage.** A complete-looking observation can omit rows, events or terms. Replaying a calculation checks only the values it received. Preserve the source inventory and test a deliberate omission.
2. **Interpretation.** A model and reviewer may share the same misunderstanding. Change the data or reverse the selection criterion and inspect the disputed decisions.
3. **Perception.** Two runs can diverge before any Python executes. Compare identical images, state readbacks and labels before comparing answer strings.
4. **Infrastructure.** A missing document and an unavailable provider require different actions. Record the provider, retry reason and terminal status. Account for the request budget separately from tokens.
5. **Evaluation.** The reserved sample is small and spent. Future claims require a new protocol and fresh data. Replaying existing traces is appropriate for regression testing.

After the freeze, `0968e1e` accepted previously unambiguous ranked score wrappers in five offline replays. `19f1256` added the independent inventory check for sums. The later module split preserved the graph interfaces. None of those changes receive credit in the frozen scores.

Try the [offline architecture notebook](../../notebooks/04_architecture.ipynb) and compare the two workflows. Track which evidence was available when the director made its decision. The [experiment record](../experiments/README.md) explains the historical comparisons.
