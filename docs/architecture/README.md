# Read the graphs and the Python together

Start with the [illustrated walkthrough](walkthrough.md) to follow two example runs through their Python methods and state updates. The graphs below show the other routes each agent can take.

Open [04 Architecture](../../notebooks/04_architecture.ipynb) to inspect LangGraph offline. For a trace you can generate yourself, open the [incident notebook](../../examples/01_incident.ipynb).

![Code review workflow](../diagrams/code-review.svg)

The `director` is the hub in both graphs. An edge from `director` means that the destination is allowed. To see which edge runs next, start with the shared [Director.next_step](../../gaia_agent/agents/director.py). Follow `_direct` in the [LLM controller](../../gaia_agent/agents/llm/controller.py) or [Code controller](../../gaia_agent/agents/code/controller.py) and check the update to `state["route"]`. Dashed edges are conditional. For example, the older pre-execution audit and today's post-execution audit can share edges while producing different sequences.

## Find the same responsibility in both agents

Start with the graph to see the possible routes. Open the corresponding controller to see which state changes select each route. In both graphs, `director` calls `controller.next_step`. The shared [director policy](../../gaia_agent/agents/director.py) handles decisions common to both agents.

| Responsibility | LLM agent | Code agent |
|---|---|---|
| Start a task | [LLMAgent](../../gaia_agent/agents/llm/agent.py) | [CodeAgent](../../gaia_agent/agents/code/agent.py) |
| Register nodes and edges | [graph.py](../../gaia_agent/agents/llm/graph.py) | [graph.py](../../gaia_agent/agents/code/graph.py) |
| Choose and execute steps | [LLMAgentController](../../gaia_agent/agents/llm/controller.py) | [CodeAgentController](../../gaia_agent/agents/code/controller.py) |
| Read or update run state | [LLMAgentState](../../gaia_agent/agents/llm/state.py) | [CodeAgentState](../../gaia_agent/agents/code/state.py) |
| Give the model instructions | [prompts.py](../../gaia_agent/agents/llm/prompts.py) | [prompts.py](../../gaia_agent/agents/code/prompts.py) |

Import `LLMAgent`, `CodeAgent` or `create_agent` from `gaia_agent`. See [run settings](../experiments.md#run-settings) for configuration and [names inside a trace](glossary.md#names-inside-a-trace) to match recorded roles to graph nodes.

## Follow state across one attempt

| Step | Receives | Produces | Inspect |
|---|---|---|---|
| Planner | Question, metadata, history and budget | Context request or plan with a goal, output contract and subgoals | [Contracts](../../gaia_agent/agents/planning/contracts.py) · [policy](../../gaia_agent/agents/planning/policy.py) |
| LLM director | Plan, current evidence and prior reviews | Tool request, delegation, revision or proposal | [Controller](../../gaia_agent/agents/llm/controller.py) |
| Code director | Partial state updates and limits | Next route | [State](../../gaia_agent/agents/code/state.py) · [Controller](../../gaia_agent/agents/code/controller.py) |
| Research and acquisition | Missing information and file references | Workflow events, artifact references and findings | [Research](../../gaia_agent/agents/research/graph.py) · [memory](../../gaia_agent/memory/) |
| Code writer and Python runner | Evidence, workspace files, earlier problems | Generated function, execution result, input request or revision | [Driver](../../gaia_agent/agents/code/execution.py) |
| Program reviewer | Code, inputs and result | Audit of hardcoding and contradictory inputs | [Controller](../../gaia_agent/agents/code/controller.py) |
| Answer evaluator | One answer and supporting observations | Support, issues, missing evidence | [Evaluator](../../gaia_agent/agents/review/evaluator.py) · [checks](../../gaia_agent/agents/review/checks.py) |
| Decision and output | Candidate, context and output contract | Answer, review status and explanation | [Answer selection](../../gaia_agent/agents/answer_selection.py) · [formatter](../../gaia_agent/agents/formatting.py) |

## Ten current compiled workflows

The [display builders](../../gaia_agent/visualization/graphs.py) call the same graph factories as the agents, with inert callables. `get_graph().draw_mermaid()` writes each MMD file. SVG and PNG are rendered locally by Graphviz from the same LangGraph nodes and edges. The delegated graph returns to its parent without submitting an answer. No requests go to a diagram service.

| Workflow | SVG | LangGraph source | PNG |
|---|---|---|---|
| Basic | [Open](../diagrams/basic.svg) | [MMD](../diagrams/basic.mmd) | [PNG](../diagrams/basic.png) |
| Page reader | [Open](../diagrams/page.svg) | [MMD](../diagrams/page.mmd) | [PNG](../diagrams/page.png) |
| Web research | [Open](../diagrams/web.svg) | [MMD](../diagrams/web.mmd) | [PNG](../diagrams/web.png) |
| Delegated Code | [Open](../diagrams/delegate.svg) | [MMD](../diagrams/delegate.mmd) | [PNG](../diagrams/delegate.png) |
| LLM review | [Open](../diagrams/llm-review.svg) | [MMD](../diagrams/llm-review.mmd) | [PNG](../diagrams/llm-review.png) |
| LLM direct | [Open](../diagrams/llm-direct.svg) | [MMD](../diagrams/llm-direct.mmd) | [PNG](../diagrams/llm-direct.png) |
| LLM final call | [Open](../diagrams/llm-final.svg) | [MMD](../diagrams/llm-final.mmd) | [PNG](../diagrams/llm-final.png) |
| Code review | [Open](../diagrams/code-review.svg) | [MMD](../diagrams/code-review.mmd) | [PNG](../diagrams/code-review.png) |
| Code direct | [Open](../diagrams/code-direct.svg) | [MMD](../diagrams/code-direct.mmd) | [PNG](../diagrams/code-direct.png) |
| Code final call | [Open](../diagrams/code-final.svg) | [MMD](../diagrams/code-final.mmd) | [PNG](../diagrams/code-final.png) |

In each current graph the director selects the answer. Direct and Final share a topology. Direct accepts the first eligible proposal. Final, the default for both agents, uses a tool-free decision inside the director. Review adds an independent `answer_evaluator` node. Every standalone graph ends in `answer_assembler → formatter → end`. The diagrams show ordinary entry, while a persistent continuation starts in the director with the existing run state.

## Five historical builders

[First tracked LLM](../diagrams/llm-e1f0e19.svg) · [First tracked Code](../diagrams/code-e1f0e19.svg) · [Solver delegation](../diagrams/code-f1547c1.svg) · [Shared formatter](../diagrams/code-ce60747.svg) · [Before the execution-order change](../diagrams/code-2a87085.svg)

The five earlier workflows are [static records of nodes and edges](../diagrams/historical.json). The [generator](../../scripts/draw_workflows.py) renders them from data. It compiles the ten current graphs from the code in this checkout. Only a run trace can tell you which branch was taken.

## Fifteen explanatory flows

These are hand-authored explanations of concepts and operations inside nodes. They are labeled separately in [graphs.json](../diagrams/graphs.json).

Follow the [video report](../diagrams/video.svg) to see the division of work. The reader describes the selected instants and reports gaps. A requested measurement uses aligned observations. The director decides whether a gap warrants another inspection or the evidence supports a proposal.

- [System](../diagrams/system.svg) · [planning](../diagrams/planning.svg) · [evidence](../diagrams/evidence.svg) · [environment](../diagrams/environment.svg)
- [Program audit](../diagrams/audit.svg) · [answer review](../diagrams/verification.svg) · [decision modes](../diagrams/decisions.svg) · [formatting](../diagrams/format.svg) · [recovery](../diagrams/recovery.svg)
- [Images](../diagrams/image.svg) · [video](../diagrams/video.svg) · [ranked comparison](../diagrams/ranked.svg) · [classification](../diagrams/classification.svg) · [sum verification](../diagrams/sum.svg) · [evaluation](../diagrams/evaluation.svg)

To regenerate the diagrams, install the [notebook environment](../../README.md#run-the-notebooks) and Graphviz (`dot`), then run `python -m scripts.draw_workflows` from the repository root. No earlier commits are required.
