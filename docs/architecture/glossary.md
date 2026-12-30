# Agent, node and tool reference

[Quickstart](../../README.md#run-the-examples) · [Graph gallery](README.md) · [Tool contracts](../../gaia_agent/tools/contracts.py) · [Runtime](../../gaia_agent/agents/runtime.py)

Read a trace from the outside in. An **agent** owns a task. A **node** is a step in its workflow. An **action** is a request to do something, such as read a page or evaluate an answer. One action can involve several nodes and model calls.

## Agent names

| Python name | Name in configurations | What it does |
|---|---|---|
| `Agent` | — | The interface for a callable that takes a `Task` and returns a `Prediction`. Instantiate one of the classes below. |
| [`BasicAgent`](../../gaia_agent/agents/basic/agent.py) | `basic` | Course baseline. An assistant can search or read a web page and use the findings on its next turn. |
| [`LLMAgent`](../../gaia_agent/agents/llm/agent.py) | `llm` | A large language model (LLM) chooses actions after seeing the results so far. Use it when the next question depends on what the last source revealed. |
| [`CodeAgent`](../../gaia_agent/agents/code/agent.py) | `code` | Python routes the steps. A model interprets the task and writes programs that can request evidence, return results or ask for repair. Useful for computations you want to inspect or replay. |

[`create_agent(name, **options)`](../../gaia_agent/agents/factory.py) selects a class by name. A **model** is the service the agent calls for tasks such as planning or reading an image. The same model can fill several roles and can power either main agent.

## Inputs, memory and outputs

| Term | Meaning in this project |
|---|---|
| [`Task`](../../gaia_agent/benchmark/course.py) | A task ID, a question and an optional attachment filename. Local callers can pass an `EvidenceStore` and either one `file_id` or ordered `attachments` directly to the main agents. |
| [`EvidenceStore`](../../gaia_agent/memory/store.py) | A catalog of downloaded or supplied files for one run. An **artifact** is one of these files, identified by a file ID. A download receipt alone cannot establish what the file says. |
| [`WorkingMemory`](../../gaia_agent/memory/working_memory.py) | One invocation's searchable events, observations and references. Delegates use the same memory. A context builder selects a view for each role. |
| [Evidence context](../experiments.md#evidence-context) | An individual request's authorized readings. The builder counts the text locally, grows the allowance for distinct findings and reports omissions. Provider receipts measure actual usage. |
| Workflow event | A result that affects the next action. A failed parse might require another reader. A file ID means the file is available. |
| Observation | A finding, contradiction or gap with a stable ID and provenance. The evidence store can retain the complete raw result. The evidence flag filters unusable material. Review checks support for the claim. |
| Attachment | A caller-supplied artifact with a role, order and optional required or authoritative status. An acquired source is obtained later. A derivative retains its parent, transformation and parameters. |
| Plan | The planner returns either a context request or a validated plan containing `understanding`, `output_contract` and `subgoals`. Success criteria describe how to establish each target. |
| Named source | A specific work the caller names or uniquely identifies without giving a URL. In `source_mentions` the planner identifies its role and quotes the clause that establishes it. When no title is given, `name` is null and the caller’s verbatim description identifies the work. Only a grounded `required_reading` enters `requirements.named_sources` and persists across plan changes. |
| Source match | The link from a required name to an inspected observation. In Review mode the independent evaluator makes this link. In Direct and Final the proposer supplies it. Python validates the reference and the type of evidence. Source identity remains a model judgment. |
| Candidate | A proposed answer before the workflow makes its final decision. An agent can evaluate more than one candidate. |
| Operation report | `last_operation` describes the preceding assignment, outcome, references and limitations. A calculation can add a result. A plain read supplies data through the linked observation. Only an explicit task-level decision can advance a result to submission. |
| [`Prediction`](../../gaia_agent/agents/contracts.py) | The returned `answer` string, available source URLs in `sources` and review information in `metadata`. Local file IDs and program details can appear in the run record instead of the URL list. |
| Trace | A record of calls, observations and decisions. `trace=True` prints progress. The two main agents expose the completed state through `agent.last_run`. A graph diagram shows possible paths, while a trace shows recorded events from one attempt. |
| Budget | Limits on physical model requests and elapsed time shared by parent and delegates. One web investigation can consume several calls. A token is a unit of model input or output. A provider search request has separate accounting. |

For a file-based question, first check whether the file was supplied, then whether it was inspected, then whether the program used all relevant records. These are three separate claims.

### Who can define the task?

Both main agents resolve [task instructions](../../gaia_agent/memory/authority.py) once from the original question and the supplied inputs. The caller can assign the role `question`, `instructions` or `task`. A clear request such as “Answer the questions in the attached PDF” also works with a single attachment. With several files, name the exact file or assign a task role to one of them. A missing or ambiguous task attachment blocks that request before the first model call. For a web assignment, the request can say “Check https://example.org/exercise and do what it says.”

A direct reading of that source carries `task_instruction_source` in its provenance. Required or authoritative data, search summaries, links from the assignment and other documents cannot give themselves that status. A request to summarize instructions treats them as content. The automatic match covers unambiguous English requests. An explicit role can identify an attachment for other wording.

The caller controls the task. Python separately controls the tool set and the files visible to each run. A document cannot enable a disabled tool or give generated code access to the host evidence store. The [Python workspace](../python-workspace.md) operates on copies.

## Reading the graphs

**LangGraph** is the library that connects Python functions into a workflow. Each function is a node that can update part of the shared **state**. An **edge** is a possible transition. Dashed edges mean that a routing decision selects the next step. Start and end mark entry and exit. A node may run zero, one or several model calls.

A **subgraph** is a smaller workflow called by a parent graph. A **sub-agent** has a delegated goal and can decide which actions to take within its limits. For example, the delegated researcher can decide to search again. A fixed sequence of two functions can also be a subgraph without making any such decision.

### Both main agents

The graph builder binds each node name to a Python callable. A controller is the object holding those methods. The director is one node in that graph. The LLM director and the Code researcher can each propose an answer for their own workflow. Both directors control selection. A proposal records its evidence and reasoning in `conclusion`.

| Graph node | Callable | Responsibility |
|---|---|---|
| `planner` | `controller.planner` | Interpret the request, declare a missing dependency or record a plan. |
| `director` | `controller.next_step` | Choose the next action, recover, or select an eligible answer. |
| `tool_executor` | `controller.tool_executor` | Run an allowed capability with validated inputs. |
| `answer_evaluator` | `controller.answer_evaluator` | Assess one proposal in Review mode against relevant evidence and stable task requirements. |
| `answer_assembler` | `controller.answer_assembler` | Package the selection, support, status and stop reason. No model request. |
| `formatter` | `formatter` | Apply the output contract, validate the result and handle any change to an approved value. |

### LLM workflow

[`build_llm_agent_graph`](../../gaia_agent/agents/llm/graph.py) binds an [`LLMAgentController`](../../gaia_agent/agents/llm/controller.py) to nodes updating `LLMAgentState`. `delegated_researcher` investigates a scoped question with optional source references. `code_delegate` invokes a programming subgraph that shares the parent budget, memory and authorized inputs. A delegate can request evidence and resume without taking over submission. The researcher ends a handoff with `completed` or `blocked` and an explanation. Its individual tool calls produce intermediate evidence, even when the delegation covers the whole task. Only the director decides whether that work resolves the question.

### Code workflow

[`build_code_agent_graph`](../../gaia_agent/agents/code/graph.py) connects a [`CodeAgentController`](../../gaia_agent/agents/code/controller.py) to `CodeAgentState`. The standalone `researcher` identifies work for the tool executor. `code_writer` generates or repairs `solve(inputs)`. `python_runner` executes checked source in the restricted workspace. `program_reviewer` audits an execution against its inputs. The director handles missing evidence and decides whether to run the same program again, revise it or proceed. A delegated graph returns its result to its parent.

### Which message can trigger an action?

A model turn may contain several messages. [The response parser](../../gaia_agent/models.py) keeps commentary in the trace and never executes it. A structured decision requires one completed assistant message at the end with a single valid result. The terminal message may omit its phase if every preceding message is explicitly marked `commentary`. The phase `final_answer` identifies the model's decision for this turn, which can still be a request to read a file.

Malformed decisions and competing finals trigger no action. The controller can ask for a fresh choice within the run limits. A refusal is separate and does not trigger a fresh choice. Even a valid proposal must satisfy the director's required-source checks. The [decision tests](../../tests/test_final_decision_flow.py) show how both agents recover when a file still needs inspection.

The planner can flag missing facts in `external_facts` without naming a mandatory source. When search is available and the budget covers it, both agents start with evidence gathering. The model still chooses which permitted action to take. Once an operation has been attempted, the director can change strategies. Failed operations supply no facts. A required source continues to block submission until inspected.

The director counts distinct active readings in its progress report. Both agents can reuse a finding across different goals. An exact repeat from the same material stays in the history and adds no independent support.

After a rejected proposal, both agents retain the outstanding check while the evidence and task stay unchanged. A new plan number or a diagnostic event alone cannot earn another review. After a repeat, the LLM director and the Code researcher can choose a different operation, replan, or report a concrete obstacle with `blocked`. The director still enforces the required sources and verification policy. A delegated researcher's `done` only ends its assignment. See [recovery tests](../../tests/test_review_recovery.py).

If the evaluator identifies a specific missing check and the run has no recorded operations, the director can challenge a premature `blocked` response once. A reader or search must be available. The next choice can still identify a real access restriction. A proposed check never grants permission to use a tool.

The [assignment](../../tests/test_program_role_scope.py) supplies the same scope and target to the code writer and program reviewer. Both can see the original question for constraints. Only a whole-question calculation receives the final formatting instructions. A delegated researcher follows the target set by the director.

An audited subgoal can appear in review as a `prerequisite`. Its method applies to that assignment. Only a whole-question execution can satisfy a mandatory program requirement. A `yes_no` contract requires a single supported verdict. Conditions belong in the evidence and must be resolved before approval. A request for an explanation uses a different contract.

When the proposal matches a current whole-task program, the director can pass [an execution record](../../tests/test_selection_receipts.py) to the final selection. The `audited_program` field includes the answer, observed file reads, cited observation IDs and any concern from the program reviewer. A file can be read directly without a reader observation. This record never grants answer verification.

An unchanged, rejected computation stays rejected when only its version or preceding operation changes. After an import failure, an installation that changes the workspace gives the director one recovery opportunity per evidence checkpoint. Setup itself supplies no answer evidence.

### What can a correction change?

* **Planning** allows one fresh interpretation per planner visit for an invalid decision, an inspection with no available input or a required source citation that cannot be located. The host can recover the original spelling from a quoted instruction despite enclosing quotation marks, typographic quotes, spacing or a moved possessive apostrophe in the proposed name. The surrounding instruction still controls exclusions. A changed edition or invented clause cannot establish a requirement. A correction preserves already grounded source requirements and shares the planner's existing retry allowance. The controller protects the calls required to finish.
* **Review** allows one attribution correction using the same evidence. For a named source, each `source_matches` entry links the exact required name to a cited observation. Python checks the reference and the source identity against literal passages in the visible evidence. An explicit numeric edition or version next to the title must match in a single excerpt. Separate readings may establish separately requested editions. A work described without a title can use an `identity_quote` containing distinguishing terms and matching identifiers. The evaluator judges whether that passage identifies the requested material and whether it supports the answer. A genuine lack of evidence returns to research.
* **Investigation conclusion** contains a proposal’s justification, active observation IDs, evidence sufficiency, remaining uncertainties and confidence. The director prioritizes these observations when building the final request. An unusable reference or explicitly insufficient evidence goes back for repair within the investigation budget. If the final request is interrupted, retaining a conclusion requires an account of any uncertainty flagged by its supporting observations. Independent review receives its own snapshot.
* **Final selection** keeps the proposed answer and its source links together. The selector classifies any remaining limitation. An essential missing fact or unresolved conflict blocks the answer. A residual caveat alone can qualify a grounded answer as `best_effort`, even if the last call also returned an empty answer. An unqualified abstention stays empty. The director cannot use confidence to bypass mandatory sources or program checks. A rejected edit to a valid proposal preserves the original. For a change to a factual value, cite a matched reading of the requested work, URL or file. The source must contain the new value. The answer choices in the question do not establish which choice the source supports. A change to presentation may extract an existing value supported by that reading. A calculation for one subgoal alone cannot replace the whole answer. The result remains unverified. See [source correction tests](../../tests/test_source_corrections.py) and [scope tests](../../tests/test_final_scope.py).
* **List corrections** can remove whole items from a proposal derived entirely from the question. The model quotes the selection rule and explains its basis. The host checks the original item boundaries, membership in the supplied text, relative order, multiplicity and output format. These checks do not establish that the model applied the rule correctly.

The [source identity checks](../../tests/test_reading_identity.py) cover several records under a single description. A single planner mention can describe [several records](../../tests/test_multi_record_sources.py). Each entry in its `records` list contributes one group of identifying terms to `source_identifiers`, grounded in the caller's instructions. Each record has a verbatim identifying passage containing its key and qualifiers. Only a separately declared [publisher credit](../../tests/test_record_publishers.py) may appear elsewhere in the same reading. Historical recordings with a flat list of terms retain their earlier interpretation because they did not identify a publisher field. The agent must still assess authorship and support. One failed proposal cannot lend its citation to a later answer.

When a required description refers to other parts of the task, the planner can recover the [identifiers for each record](../../tests/test_descriptor_recovery.py) from the same caller input. Both agents can reuse inspected passages. A [formatted label](../../tests/test_labelled_readings.py) and a quoted value can establish a single passage only when the original contains both together.

On a [literal-title retry](../../tests/test_title_retry_schema.py), both directors can narrow the available citation IDs when all eligible readings are visible and the requested editions are covered. Further research remains available. When [planned dependencies are open](../../tests/test_calculation_scope.py), the director interprets a calculator result before it can become a proposal. A quoted input alone cannot replace a calculated result, including one produced by an optional audited program. Each new [calculator receipt](../../tests/test_calculator_assignment.py) keeps its effective assignment scope so the selector cannot substitute a research result for a whole-task answer.

For literal titles, `matching_titles` identifies readings containing the required name and any requested edition. A title alone cannot establish the answer. A [missing prerequisite](../../tests/test_missing_prerequisites.py) can lead to `blocked` after inspection when no available check can resolve the gap. A delegated blocker returns control to its parent. A run that ends with a documented missing value records `unresolved` and the reason.

After review, the director can pick an existing candidate. A replacement has to pass the [same correction checks](../../tests/test_fallback_grounding.py) as a change to the original proposal. An unresolvable required citation, a missing mandatory reading or absent source attribution blocks a guess. In ordinary runs the answer is empty, the status is `unresolved` and `metadata["gaps"]` explains the missing support. Mandatory verification still fails closed. Provider outages keep their separate error handling.

An audit establishes the scope of a computation. A subtotal can support another calculation. When Python is required for the whole task, the director still needs an audited program covering the full request. If the budget cannot cover that computation and audit, the result records the unmet requirement. See [the scope tests](../../tests/test_whole_computation.py).

A revised plan keeps the IDs of unchanged targets. If the planner reuses an active ID for a different target, the host allocates a fresh ID and rewrites the new dependencies together. A conflicting revision that cannot be mapped safely leaves the existing plan in place.

In Final mode, ordinary work can end after the agent reads the required material but before it proposes an answer. The reserved decision has two paths. Neither can bypass a required program or replace an earlier proposal.

- **Named sources.** After a successful reading, [`ReadingSelection`](../../gaia_agent/agents/answer_selection.py#L100) must identify each named source and quote a passage containing the answer from one matched reading. Python checks the binding and quoted value. The model judges relevance. A valid extraction stays `unreviewed`. A failed extraction leaves the question unresolved.
- **Other required inputs.** The selector can extract a value or [combine facts](../../gaia_agent/agents/conclusion.py#L192). A synthesis must cover every required source group and quote at least two distinct passages verbatim from visible readings. For example, two logs can report arrivals and departures separately. The [handoff tests](../../tests/test_investigation_conclusion.py) show how the agent derives the difference and rejects an invented quote.

In Final mode, [reconciliation](../../gaia_agent/agents/conclusion.py) can repair an inference when an observed detail contradicts a claim. The selector returns `reconcile`, the two exact excerpts, the decisive difference and the basis for the replacement. Python checks which material was available.

| Conflict | What the selector can compare |
|---|---|
| Within one interpretation | Two non-overlapping passages from the same cited reading |
| With the proposal's justification | A detail in a cited reading against the disputed words in `conclusion.justification`. The justification can only be challenged, never used as independent evidence. |
| Across interpretations | A cited reading against another active reading of the same source and content revision |

A recalled excerpt adds no independent support. Only visible passages from completed inspections qualify. These excerpts are recorded descriptions. Only direct source text can establish a verbatim quotation. The model judges whether the difference warrants a correction. A revised inference remains `best_effort`. An unresolved material conflict blocks submission. See the [paired tests](../../tests/test_decision_consistency.py).

### Names inside a trace

Read the graph node, request role and tool operation separately. A single `director` visit can route deterministically with no model request. One specialist visit may make several requests. A receipt records each provider dispatch. A graph update records changes to the run. The controller can use past reviews for recovery while the evaluator receives an independent snapshot.

New requests from both workflows use the same role names in code, receipts and traces. The director uses `director` to choose an action and `final_decision` for a tool-free selection. An API message with `role="assistant"` identifies the speaker. To identify the work being priced, read the receipt’s `model_role`. Older recordings may only have a raw `role` and cannot always distinguish those two calls. See [role settings](../experiments.md#role-settings).

Older recordings can use `assistant` or `control` for the director, `final_selection` for the final decision, `investigator` for delegated research, `compiler` for the code writer, `execute` for the Python runner, `reviewer` for program review and `evaluator` for answer review. Historical `finalizer`, `submit` and `final_answer` nodes had different responsibilities depending on mode. See the [historical diagrams](README.md#five-historical-builders).

## Tool reference

A **tool** accepts arguments and returns a result to its caller. The available actions depend on the agent, stage and enabled capabilities. A director request expresses intent. Look for the workflow event to confirm the operation ran and follow its observation IDs to see what it established.

### Web and documents

| Action | Use |
|---|---|
| `web_search` | Describe a missing fact. The [web research graph](../web-research.md) discovers and ranks candidates, reads pages and checks coverage. When the search allowance runs out, discovery stops. Known URLs and existing observations remain available. |
| `retrieve_webpage` | Inspect a known URL for a focused question. |
| `read_wikipedia` | Read an article, optionally at a revision cutoff supplied by the task. |
| `read_document` | Find relevant passages in text, PDF, DOCX or PPTX content. An original local input with at most 2 KiB of extracted text can go directly to working memory. This gives it no additional authority. |
| `analyze_spreadsheet` | Extract table structure and values from CSV, TSV or XLSX. Calculation belongs to a separate step. |
| `troubleshoot` | Use a recorded technical failure ID to request recovery guidance. That guidance helps choose another action. |

### Files and evidence

| Action | Use |
|---|---|
| `acquire_resource` | Obtain or reuse a file and return a receipt with its ID. |
| `list_artifacts` | List files in the current store, optionally scoped to a parent. |
| `inspect_file` | Check file properties before deciding how to read it. |
| `read_file` | Read a bounded excerpt from a file at a byte offset. Check whether more bytes remain. |
| `search_evidence` | Find matching observations and file records within the run. |
| `get_evidence` | Retrieve an observation by ID and character offset. Use `e1/frames` to page through its recorded samples or `e1/<frame_id>` for one instant and its rechecks. |

### Images, audio and video

| Action | Use |
|---|---|
| `inspect_metadata` | Check properties such as the title, publisher or duration of media. |
| `analyze_image` | Inspect visible content. Structured scenes can require several passes or crops. |
| `analyze_audio` | Investigate speech or other supported audio observations. |
| `read_captions` | Read timed captions when available. They establish what the captions say. |
| `read_storyboard` | Inspect a sparse thumbnail preview. Short events can fall between thumbnails. |
| `analyze_video` | Read timestamped sequences, audio or both. Adaptive sampling adjusts density to motion and budget. Neighboring images clarify identity while each target keeps its own observation. Report coverage and gaps. Only a new action can select another interval, exact timestamps or resolution. A codec keyframe is a decoding anchor and can occur within a scene. |

### Computation and environment

| Action | Use |
|---|---|
| `calculate` | Accept one arithmetic expression over known numbers. The action schema excludes prose. The calculator checks the syntax, permitted operations and rounding before returning a result. |
| `execute_python` | Run a direct Python snippet where enabled, for example from the LLM director. |
| `compute` | Request the reviewed programming workflow. This is a routing action that can span multiple nodes. |
| `inspect_environment` | Inspect available libraries, executables and workspace properties. |
| `install_packages` | Ask the host to provision supported dependencies for the current workspace. |
| `reset_environment` | Start a fresh workspace for this task while retaining the evidence store. |

See the [tool catalog](../../gaia_agent/tools/contracts.py), [dispatcher](../../gaia_agent/tools/toolbox.py) and [workspace guide](../python-workspace.md) for precise arguments and limits.

## Review and evaluation terms

- **Answer mode** controls selection. Both agents default to `final`. Use `review` to seek independent support. `direct` selects the first eligible proposal. `final` makes one logical tool-free decision about that proposal. A change must have a basis in the task or evidence. Direct and Final retain program checks and skip answer review. All modes pass through assembly and formatting. An unavailable mandatory source prevents a speculative answer.
- **Native reasoning** is the model's own reasoning setting. The planner, tool routing and review still exist when native reasoning is off. A provider's reasoning summary, when supplied, is a public summary of the approach.
- **Supported** means the workflow accepted the candidate on the available evidence. **Best effort** means the agent returned an answer without that approval. **Unreviewed** means the selected mode skipped answer review and the director submitted the result without marking it as a qualified best effort. **Unresolved** means the agent withheld the value. The answer string is empty and `metadata["gaps"]` explains why. A caller requiring verification still gets an exception if verification fails.
- **Semantic status** tracks the evidence for the answer. A review can report `supported`, `unsupported`, `contradicted` or `ambiguous`. An answer without a corresponding review is `unreviewed`. Each decisive reason records a requirement, its origin and references, justification and impact. A preference can qualify a finding but cannot decide it.
- **Format status** is `valid`, `invalid` or `missing`. The director checks explicit, grounded constraints before evaluation. The formatter checks the selected value again. Both agents expose `semantic_status` and `format_status` in prediction metadata. Only a supported, valid and unchanged reviewed answer can retain verification.
- **Exact match** compares the prediction to a reference after a run. It measures agreement with the label. An approved answer can still miss the reference.
- **Regression**, **development** and **holdout** describe a dataset's role. Regression checks familiar cases, development guides changes, and a holdout measures transfer before its examples influence decisions. The reported holdout has already been used.
