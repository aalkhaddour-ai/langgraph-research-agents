# CodeAgent

Use `CodeAgent` when you want to inspect and replay a calculation. Set up
[local Docker](python-workspace.md), then open the [GAIA notebook](../notebooks/01_gaia.ipynb).
Set `AGENT = "code"`, choose a zero-based `INDEX`, then follow the [live run instructions](../notebooks/README.md#run-a-live-question) to enable `RUN_GAIA`.
Live calls can incur charges. To try the first question from the project root, run

```sh
python evaluate.py --agent code --limit 1
```

## From question to answer

The [planner](../gaia_agent/agents/planning/planner.py) can request missing instructions before defining [subgoals](llm-agent.md#how-both-agents-plan). The [director](../gaia_agent/agents/code/controller.py) routes work among research, execution, review and submission. A `researcher` can identify a missing input, request an authorized operation or propose a candidate. The `code_writer` creates source. A syntax and interface check runs before `python_runner` executes the function in Docker. A delegated computation returns its result or unresolved input request to the parent director.

After a tool result or a successful whole-question audit the director requests a fresh judgment from the researcher. It can request a focused check, revise the approach or propose an answer. Its [conclusion](llm-agent.md#output-validation) carries justification, observation IDs, sufficiency, remaining uncertainties and confidence for one proposal. When the proposal matches the audited result, the director preserves the execution, bound inputs and facts. A required program result cannot be replaced with a different value. In a delegated run the parent director makes this judgment, so the two agents do not both spend a request on it.

Both agents can send a short arithmetic expression to the local calculator.
It evaluates decimal operands exactly, supports explicit rounding and keeps
the expression for review. When a task requires a source, the agents first
obtain an observation. A reviewer can cite an arithmetic result after the host
recomputes the expression. Its operands still need their own support. For a
list, the agents can use arithmetic as an intermediate step.

For a plain sum of retrieved amounts, the reviewer extracts the inputs
from the sources without seeing the proposed expression. Python compares
the two collections by exact value and frequency. A zero or a repeated
amount still counts. The two readers can still share an extraction error.
Flat sums of up to 64 unsigned amounts fit the expression budget when
they also fit in 512 characters. Use Python over the original data for
larger inputs or when deriving subtotals.

The calculator's `round(value, places)` rounds exact ties away from zero.
Use `round_even(value, places)` when the task explicitly asks for ties
to even. Negative places round to powers of ten. To report a value in
groups, divide by the group size before rounding if the inputs are in
individual units. For example, 150 items are 1.5 hundreds, while rounding
150 to the nearest hundred gives 200 items. Interpreting which unit the
question requests remains the model's responsibility.

For general computations the code writer writes `solve(inputs)` and lists
required packages. Python checks the entry point and return contract,
including accidental redefinitions of `answer`, `need` and `revise`
inside `solve`. Valid programs run in the offline sandbox. Failures go directly
to the code writer. The program reviewer audits an execution that returned an answer.
Each execution starts a fresh interpreter. Files and installed packages
normally persist for the rest of the question. The workspace has no network
access. The host handles approved package and evidence requests.

## Solver discovery

Method choice belongs to the ready computation. Capability discovery can request an appropriate executable, package or module. A valid import and an installed command are separate properties. The workspace probes the requested capabilities before execution. The code writer sees actual paths and failures. The task requirements establish what must be verified even if the selected method changes.

When a required solver is present, the
offline interpreter checks Python subprocess launch events for its path.
A skipped launch returns a revision request. The check records only the
selected path. It cannot prove successful execution or correct use of the
output. Those remain separate questions for the evaluator.

For diagrams the reader transcribes the state before computation. On a
regular grid filling the image, it records the displayed axes and reads
every position, up to 100 cells. For centered icons on plain backgrounds,
the reader separates foreground from corner labels. It checks for repeating
backgrounds using solid tiles. Pixel-identical icons share a reading.
A fresh call reads the whole cells in reverse order without seeing the
first labels. A third view of disputed icons offers the competing names
in alphabetical order with the option to abstain. Two readings must agree
on each icon before the observation is usable.

For a single grid of centered symbols, the code writer sees the label sets
without the positions. The host supplies the positions at runtime.

1. Generated `build_state(cells)` maps each printed (column, row) pair
   and symbol to the solver's native state.
2. A separate call writes `read_state(state)` using just the public type
   name and label sets. In Docker it reads the populated object. An exact
   match with the observed cells is required before search can start.
3. Generated `solve_state(state)` receives that same object. It returns
   the formatted answer and a dictionary with `result` and `checks`.
   The runner also accepts this dictionary serialized as JSON. Missing
   results and empty checks trigger revision. The interpreter reports
   the failing line and, for common attribute errors, the built-in type
   that caused the error.

These checks can catch transcription and mapping mistakes. Repeated visual
errors, misread axes and incorrect assumptions can still affect the result.

The program reviewer gets the actual result, inputs and generated code.
It can reject a hardcoded answer or a specific input substitution.
The host checks that the original value occurs in the question or cited
observation and the conflicting literal occurs in the program. Matching
the values to the same field still requires model judgment. A question
about interpretation can go to the answer evaluator separately from
the facts. Blind item audits receive no such hints.

Optional corroboration is advisory. A mandatory check needs a basis in the task. For a centered grid, Python compares the
decoded positions with the absolute labels from the image. One disputed
position can trigger a single cropped reread before a fresh computation.

For a ranked decision, Python requires the same winner at three or more
increasing work limits. At each limit the best score must be positive and
the runner-up must score at most half as much. This rule gives the same
verdict when both scores change units by the same positive factor. The
evaluator checks the setup, objective, legality, scoring direction and
whether zero represents a neutral outcome on the shared scale.
Keep `comparisons` and `score_basis` together in `facts["checks"]`. The
reader accepts a text or structured description of the scale. It can
unwrap one redundant `checks` layer when it contains the whole report,
and rejects competing reports instead of choosing the most favorable.
This can establish strong support. A request to submit a proof has a
separate requirement when the response can contain one.

The evaluator sees the relevant code, selected observations, result and supporting
facts without the previous verdict. A required computation must match the
candidate and have usable inputs. The evaluator judges whether the method
justifies the claim, including any alternatives it needs to rule out.
A bounded search can still leave a guarantee unproven.

Inspect `run["plans"]` for task revisions, `run["programs"]` for capabilities,
code and program reviews, and `run["executions"]` for results or failures.

## What the program can do

`inputs` carries the question, ordered attachments, a single-attachment compatibility view, a map from authorized IDs to local filenames and scoped observations. Each observation has
an ID, tool name, text, provenance and failure status. For classification
tasks, `inputs["selection_inputs"]` contains the exact ordered items, including
duplicates. The program calls one of three
[helpers supplied by the runner](../gaia_agent/agents/code/execution.py).
Defining these helpers inside `solve` can break the return format.

| Result | What happens next |
| --- | --- |
| `need(action, source="", text="", **options)` | The host validates the request, adds the observation or error and can rerun the program. |
| `revise(problem, facts=None)` | The code writer receives the problem and measurements. A revised function goes through preflight and execution again. |
| `answer(value, evidence=None, facts=None)` | The program reviewer audits the execution. The director routes an audited result back for a task-level decision. Only Review mode adds an independent answer evaluator. |

A failed check can send a calculation back to the code writer or a direct
answer back to research. Prior judgments stay out of the answer evaluator's prompt.
The default Final mode uses a tool-free selection call. Allowing a best effort
answer does not waive a required computation or source. Check `result.metadata`
for gaps, answer status and verification. See [the three modes](matched-trials.md#measuring-the-effect-of-answer-verification).

## Count answers

For an itemized count in Review mode, the program records an inclusion flag and a
basis for each item. A blind reviewer classifies the entire inventory independently.
The host compares the decisions, sums the flags and checks the program's answer.
Incomplete inventories and unresolved disagreements block approval.

Use the goal to identify what counts, the criteria to require coverage and the output contract to describe the requested presentation. For a count, `12.0` can be rendered as `12`. A fraction needs correction. [Shared output validation](llm-agent.md#output-validation) preserves the raw computation for replay. A formatting change cannot automatically retain approval.

## Video measurements

The video capability accepts a measurement request on the video action. It can describe units, groups, exclusions, sampling and the desired aggregation. For example, five tiles might represent two distinct colors. The user’s requested quantity belongs in the plan. Sampling settings belong with the reader.

Both agents use the same [sampler](../gaia_agent/tools/video_sampling.py). It scans presentation timestamps, codec markers, and global and local changes in brightness and color. With adaptive sampling and a null frame rate, the baseline density depends on elapsed time, movement and the type of comparison. The sampler adds frames near transitions and peaks in movement. A cut is an estimate and camera movement can resemble subject motion.

A numeric frame rate requests a regular baseline. Uniform sampling uses that grid alone. Adaptive sampling adds observations if capacity permits. A combined measurement also includes shot centers. Exact timestamps select only those instants. The default resolution is 360p. Changing resolution preserves the sampling policy.

The [reader](../gaia_agent/tools/video.py) schedules all selected instants. It writes individual images to the evidence store in batches. The model receives one batch at a time, subject to the run's actual call and time limits and the calls reserved to finish. A shortage is reported with unread images, the longest uninspected gap and any uncovered transitions. The offline sensitivity study can set an explicit frame allowance. Ordinary agent runs have no separate frame cap. Even a completed sample can miss events or leave an important observation uncertain.

Each batch labels images in chronological order with absolute times and possible scene changes. The adjacent image on each side, when available, supplies context without another measurement. The reader can use continuity to interpret identity but must establish presence separately at each instant. It can repair missing or ambiguous output positions once. Only another tool request can choose a different view.

A source excerpt or requested transcript can supply possible identification cues. The [alignment step](../gaia_agent/tools/frame_identity.py) groups the collected descriptions without requesting new images. A candidate name alone cannot establish presence. Uncertain observations stay explicit. Incomplete readings or missing assignments block aggregation.

The [code writer](../gaia_agent/agents/code/measure.py) writes `measure(frame)`
and `combine(rows)` for that task. The code writer, reviewer and Docker program
share the same small input format. Each frame has an ID, seconds and a list
of confirmed labels. The list preserves repeated occurrences. A separate
reviewer checks the executed functions and example outputs for safety,
determinism, use of the input, measurement and aggregation. All five must
pass before the result is used. A failed draft can be repaired and reviewed
once. In Review mode the answer evaluator sees visual features, notes and
uncertain sightings alongside the calculation. Sampling can miss short events, and
visual identification can still be wrong even when the arithmetic is reproducible.

After running the [GAIA notebook](../notebooks/01_gaia.ipynb), use this cell to
inspect a completed calculation and replay the Python with the same observations.
Replay makes no model calls.

```python
from gaia_agent.agents.code.measure import replay_frames

for item in llm_log.investigation["memory"].entries:
    data = item.provenance
    if item.tool != "analyze_video" or "measurement" not in data:
        continue
    proof = data["measurement"]
    print("Identity groups", data["identification"]["groups"])
    print("Views", data["video_passes"])
    print("Program attempts", proof["attempts"])
    print(proof["brief"], proof["code"], proof["review"], sep="\n")
    if proof["error"]:
        print(proof["error"])
        continue
    for frame, value in zip(data["frames"], proof["values"], strict=True):
        print(frame["seconds"], value, frame["labels"], frame["uncertain"])
    print("Computed", proof["answer"], "Replay matches", replay_frames(item)["matches"])
```

## Inspect and replay

After a successful run, set `REPLAY = True` in the second notebook cell or
use the following snippet in the same kernel.

```python
from gaia_agent import replay

run = llm_log.investigation
print(run["programs"])       # Generated code and program reviews
print(run["executions"])     # Results and errors from each attempt
if run["replay_data"].steps:
    print(replay(run))
```

Replay compares execution results or error categories in fresh Docker using
saved inputs and wheel archives. It makes no model calls or live lookups.
A direct answer may have no Python steps to replay. To follow an investigation
one model action at a time, see [LLMAgent](llm-agent.md).
