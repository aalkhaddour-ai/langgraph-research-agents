# How the agents answer a question

A ticket opens on March 31 at 23:52 UTC. An automatic receipt arrives a minute later. A human replies at 00:11 on April 1. **Which month earns the service credit?**

Follow that incident through the LLM agent, then look for the same ticket in the Code agent’s monthly audit. The two examples show who chooses the next step, where evidence lives and how a proposed answer becomes a result.

[System](#1-from-task-to-prediction) · [Classes](#2-who-calls-whom) · [Lifetimes](#3-what-survives-a-call) · [LLM loop](#4-one-ticket-through-the-llm-agent) · [Code loop](#5-a-month-through-the-code-agent) · [Delegation](#6-when-the-llm-agent-delegates-code) · [Evidence](#7-what-the-reviewer-can-see) · [Trace guide](#reading-your-own-run)

**To follow along**, open the [incident notebook](../../examples/01_incident.ipynb) and [monthly audit notebook](../../examples/02_monthly_audit.ipynb). The [setup guide](../../examples/README.md#run-locally) covers both. Only the audit requires [Docker](../python-workspace.md#set-up-local-docker). Both notebooks use Review mode and [scripted model replies](../../examples/service_credits/offline.py), including the approvals. The graph, file read and sandbox calculation run locally. These examples demonstrate control flow. They cannot measure a live model’s accuracy.

## 1. From task to prediction

Start across the top of Figure 1. The caller chooses an agent and supplies a [`Task`](../../gaia_agent/benchmark/course.py#L21). The task holds the question and its identifier. The caller can also supply a store and select which files the run may use. In the first notebook the agreement is a required attachment.

![Figure 1. The caller supplies a task. A shared runtime invokes one of two workflows and turns its final state into a prediction.](./figures/01-system.png)

[Full-size PNG](./figures/01-system.png) · [Vector diagram](./figures/01-system.svg)

Read the two arrows in the middle as a call and a return. [`BaseWorkflowAgent.__call__`](../../gaia_agent/agents/runtime.py#L128) prepares the initial state, calls the chosen agent’s `solve()` and waits for the graph to finish. The agent can use models, tools and a restricted Python workspace as needed. The runtime converts the final state into a [`Prediction`](../../gaia_agent/agents/contracts.py#L14).

Three fields leave the workflow with the caller. `answer` holds the value, `sources` lists distinct URLs from evidence entries and `metadata` reports review and formatting status. For a local file, `sources` can be empty even when review cited the file. Figure 7 shows where to find that citation.

## 2. Who calls whom?

![Figure 2. Both concrete agents inherit the common runtime and each creates its own controller. Both controller classes inherit Director.](./figures/02-classes.png)

[Full-size PNG](./figures/02-classes.png) · [Vector diagram](./figures/02-classes.svg)

Trace one path from `LLMAgent` through the diagram.

- **Solid line, hollow triangle.** [`LLMAgent`](../../gaia_agent/agents/llm/agent.py#L9) inherits the common call sequence from `BaseWorkflowAgent` and implements `solve()`. [`CodeAgent`](../../gaia_agent/agents/code/agent.py#L9) does the same with a different graph.
- **Dashed line, hollow triangle.** The [`Agent` protocol](../../gaia_agent/agents/contracts.py#L32) describes what a caller can rely on. A class satisfies it by supporting the required call signature, even without explicitly inheriting from `Agent`.
- **Dashed line, open arrow.** The label explains the dependency. For example, `LLMAgent.solve()` creates one `LLMAgentController` for this invocation.

**Why are both “controller” and “director” on the page?** The controller is the Python object that implements several steps. The word `director` names one node in the graph. The capitalized [`Director` class](../../gaia_agent/agents/director.py#L30) supplies shared methods to both controllers, including the method for that node.

```python
graph.add_node("director", controller.next_step)
graph.add_edge("planner", "director")
```

The first line registers a bound method for LangGraph to call later. The second says where execution goes when the planner returns. On each visit, [`next_step()`](../../gaia_agent/agents/director.py#L319) checks shared conditions, such as a pending inspection. When those checks leave a choice, it calls the concrete controller’s `_direct()`. Compare the [LLM implementation](../../gaia_agent/agents/llm/controller.py#L79) with the [Code implementation](../../gaia_agent/agents/code/controller.py#L482).

## 3. What survives a call?

![Figure 3. The same agent can accept two calls. Each receives fresh services, working memory and a controller. The last run reference changes.](./figures/03-lifetimes.png)

[Full-size PNG](./figures/03-lifetimes.png) · [Vector diagram](./figures/03-lifetimes.svg)

Follow the **WorkingMemory** row across Figure 3. Every return to the director during call A sees the same memory, including findings added since its previous visit. Starting call B creates new memory even if the caller repeats the exact question.

[`_new_run()`](../../gaia_agent/agents/runtime.py#L93) creates a budget, model services, toolbox and working memory. [Input preparation](../../gaia_agent/memory/inputs.py#L48) builds an authorized catalog from the caller’s selected files. The client and settings can stay on the agent. Each `solve()` creates a controller, and its cleanup closes any coding workspace it opened.

To compare two completed calls, keep a reference to the first record **before** calling the agent again.

```python
first_run = agent.last_run
print(first_run["calls_by_role"])
print(first_run["memory"].entries)
```

The runtime clears `agent.last_run` at the start of the next call. The saved reference still points to the earlier record. A delegated calculation within call A shares A’s resources, as Figure 6 shows.

## 4. One ticket through the LLM agent

The [LLM graph](../../gaia_agent/agents/llm/graph.py#L10) shows which transitions are possible. Figure 4 follows the path taken by the incident notebook. Read down the blue rows. Each row represents another visit to the **same method on the same controller**. The state columns show selected fields.

![Figure 4. The LLM director first requests the agreement, then proposes a March credit and finally accepts the assessment.](./figures/04-llm.png)

[Full-size PNG](./figures/04-llm.png) · [Vector diagram](./figures/04-llm.svg)

The planner records a goal, output requirements and subgoals. The original question stays in `question`. A node returns the fields it changes. LangGraph merges that update into the [run state](../../gaia_agent/agents/workflow.py#L63) and follows the next edge.

1. **Row 02 — Get the rule.** The director requests `read_file` for the agreement. The action and arguments go in `decision`. The graph reads `route`, which points to `tool_executor`. The [executor](../../gaia_agent/agents/llm/controller.py#L169) reads the file and records observation `e1`. Its fixed edge returns to the director.
2. **Row 04 — Propose March.** Clause 1 of the [agreement](../../examples/service_credits/terms.txt) starts the clock at opening and stops it at the human reply. Eight minutes before midnight plus eleven after it gives **19 minutes**. That exceeds the 15-minute P1 target in clause 2. Clause 3 assigns the credit to the opening month. The director proposes March, and the [evaluator](../../gaia_agent/agents/llm/controller.py#L319) adds the candidate, evidence snapshot and assessment to `attempts`.
3. **Row 06 — Select the reviewed answer.** Python recognizes the approved proposal against the current evidence and routes it to assembly. The director needs no new model reply here. With an unresolved objection, the director could instead seek another reading.

This is iteration through graph edges. The director returns after each decision. LangGraph calls it again when the next step finishes. The incident took **eight node visits, three director visits and four scripted model calls**. The planner used one call, the director two and the evaluator one.

## 5. A month through the Code agent

The same ticket appears as `INC-112` in the [13-row export](../../examples/service_credits/incidents.csv). This time the caller includes the agreement in the question and supplies the CSV as a file. The answer must identify all qualifying incidents and give the totals before and after the monthly cap.

![Figure 5. The Code director routes the monthly audit through writing, execution, program review, a research decision, answer evaluation and assembly.](./figures/05-code.png)

[Full-size PNG](./figures/05-code.png) · [Vector diagram](./figures/05-code.svg)

Read the [Code graph](../../gaia_agent/agents/code/graph.py#L10) beside its [controller](../../gaia_agent/agents/code/controller.py#L482). Each specialist reports an `outcome`. The director uses that outcome to choose a `route`. For example, the runner’s `audit` outcome leads to the `program_reviewer` node.

| Rows | What happened in this run | What to inspect |
|---|---|---|
| 01–05 | The planner defined the audit. The writer supplied [`solve(inputs)`](../../examples/service_credits/audit.py). The runner executed it in Docker against the authorized CSV. | [Writer](../../gaia_agent/agents/code/controller.py#L118) and [runner](../../gaia_agent/agents/code/controller.py#L309) |
| 06–08 | The program reviewer checked how the code used its inputs and produced its output. The director sent the audited result to the researcher. | [Program review](../../gaia_agent/agents/code/controller.py#L210) |
| 09–12 | The researcher proposed the calculated value for the whole task. The answer evaluator received the program, bound inputs, facts and audit. The director selected the approved result. | [Researcher](../../gaia_agent/agents/code/controller.py#L58) and [answer evaluation](../../gaia_agent/agents/code/controller.py#L397) |
| 13–14 | The assembler packaged the selected result and the formatter checked its presentation. | [Assembly](../../gaia_agent/agents/director.py#L749) and [formatting](../../gaia_agent/agents/formatting.py#L329) |

**Why review twice?** Program review asks whether the calculation used legitimate inputs and actually derived its result. Answer evaluation asks whether the result satisfies the question. A correct capped total can hide a mistake in the individual rows.

Two P1 incidents earn USD 120 each and two P2 incidents earn USD 48 each. That gives **USD 336 before the cap and USD 288 after**. Counting the repeated `INC-105` twice would raise the first total to USD 384 while leaving the second at USD 288. Inspect the row decisions in the monthly notebook with `agent.last_run["executions"][-1]["result"]["facts"]["audit"]`.

The audit took **14 node visits and six director visits**. Python handled all six routing decisions. The five scripted calls went to the planner, writer, program reviewer, researcher and answer evaluator. Here the researcher used the computed result without requesting a search.

## 6. When the LLM agent delegates code

Figure 6 illustrates an alternative route. Both notebooks above start their own top-level agent. Here the LLM agent already owns the question and asks for a calculation during its investigation.

![Figure 6. The LLM controller gives the code workflow an assignment. A missing input can return to the parent before the same program resumes.](./figures/06-delegation.png)

[Full-size PNG](./figures/06-delegation.png) · [Vector diagram](./figures/06-delegation.svg)

**Follow the solid arrow at step 1.** The [parent controller](../../gaia_agent/agents/llm/controller.py#L195) creates a Code controller on demand. It invokes the [delegated graph](../../gaia_agent/agents/code/graph.py#L10) with an assignment, the current memory and the same model services, budget and toolbox. This path starts at the writer and skips a second top-level planning pass.

**Read the orange section only if input is missing.** A program can request an additional reading. The [Code controller](../../gaia_agent/agents/code/controller.py#L460) returns the request to its parent. The parent keeps the program in `pending_program` and routes an authorized request to the executor. After a successful read, [`code_delegate()`](../../gaia_agent/agents/llm/controller.py#L223) resumes the same version with the new input. A defect in the program can instead send work back to the writer.

**Follow the dashed return at step 11.** The parent records the audited computation. An assigned subgoal supplies evidence for the remaining work. Even a calculation covering the whole question returns to the parent, which owns answer selection. The delegate has no path to submit a separate prediction.

## 7. What the reviewer can see

![Figure 7. The recorder links operations to findings. A context builder selects evidence for each role, and the director receives the assessment.](./figures/07-evidence.png)

[Full-size PNG](./figures/07-evidence.png) · [Vector diagram](./figures/07-evidence.svg)

Follow `terms.txt` from the top left. The [store](../../gaia_agent/memory/store.py#L58) holds the file. The [toolbox](../../gaia_agent/tools/toolbox.py#L129) checks the requested operation. The [recorder](../../gaia_agent/memory/recorder.py#L24) connects three records that answer different questions.

| Record | Question it answers | In the incident example |
|---|---|---|
| `WorkflowEvent` | What happened? | A file read succeeded. A blocked request would also leave an event. |
| `Observation` | What did we learn? | Reading `e1` contains the agreement, including the human-reply rule. |
| `OperationResult` | What did the caller receive? | The executor receives the result and references to its findings, or a blocker it can act on. |

A download receipt can establish that the agent obtained a file. Reading the file establishes what it says. The [context builder](../../gaia_agent/memory/context.py#L214) selects the readings that fit each role’s request. A passage omitted from one request can remain in working memory for later use.

The [review snapshot](../../gaia_agent/agents/review/snapshots.py#L183) captures the evidence prepared for a particular proposal. In the incident example the evaluator cited `e1`. In the monthly audit the program opened the CSV directly. Its snapshot contained `bound_inputs`, `code`, `facts` and `audit` with no separate reader observation. This is why the two examples can both have empty URL lists and still have inspectable support.

### What changes in another answer mode?

| Mode | Who makes the last decision? | Independent answer review |
|---|---|---|
| Direct | The director accepts the first eligible proposal. | No |
| Final (default) | The director uses a tool-free model call for final selection. | No |
| Review (both examples) | The director considers the evaluator’s assessment and may request more work. | Yes, for proposals sent to the evaluator |

[Selection](../../gaia_agent/agents/director.py#L648) happens before assembly. All three modes retain required-source checks and applicable program audits. The assembler attaches support to the selected answer. The formatter can revoke verification if the value changes or fails the output contract. An unresolved run can leave the answer empty and report why in metadata. When verification is mandatory, the [runtime](../../gaia_agent/agents/runtime.py#L152) raises an error if it cannot return a verified result.

## Reading your own run

Run this in a fresh cell after either example. It uses the completed record and makes no model requests.

```python
run = agent.last_run
print("Answer", result.answer)
print("Status", result.metadata["status"], run["format_status"])
print("Calls by role", run["calls_by_role"])

for attempt in run["attempts"]:
    assessment = attempt["assessment"] or {}
    print("Candidate", attempt["candidate"])
    print("Cited observations", assessment.get("supporting_evidence", []))
    print("Review inputs", sorted(attempt["snapshot"]))

for execution in run.get("executions", []):
    print("Files opened", execution["opened_files"])
```

If a result surprises you, compare the proposed value with the selected answer first. Then inspect the snapshot for that proposal, the observation or file it used and the director’s next route in the trace. `attempts` records answer evaluations. It cannot reconstruct every graph visit or tool request.

For alternate branches, open the [compiled graph gallery](README.md#ten-current-compiled-workflows). For field names and review rules, use the [glossary](glossary.md). To follow the implementation lesson by lesson, start with the [lesson guide](../../lessons/README.md).
