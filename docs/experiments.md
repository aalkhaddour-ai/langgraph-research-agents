# Running experiments

Run commands from the project root with the [notebook environment](../README.md#run-the-notebooks) active. These commands do not submit predictions.

## Improving the agents

Use failed examples to identify a missing capability. Describe the capability in
general terms and test it on unrelated inputs, including a case where it should
stay unused. Keep the choice of tools and sources with the relevant capability and its caller.
A tool should operate on its arguments without guessing which benchmark item
triggered the call.

## Offline checks

```sh
python -m unittest discover -s tests
python scripts/profile_workflow.py
```

The profiler measures request bytes in scripted scenarios. It uses synthetic replies.
A change in bytes alone cannot establish a change in billed tokens or accuracy.

## Run settings

Use `AgentConfig.resolve` to inspect merged preferences offline. `create_agent` accepts shared settings, agent-specific settings and explicit overrides. A profile controls the resource envelope. Model reasoning effort and native reasoning are separate options.

Both agents use Final by default. The director makes a tool-free selection from the first eligible proposal. If ordinary work ends after the required readings but before a proposal, the [reserved decision](architecture/glossary.md#what-can-a-correction-change) can still derive an answer from those readings. Set `answer_mode="review"` for independent evaluation or `answer_mode="direct"` to accept that proposal immediately. Requiring verification with `force_best_answer=False` selects Review when no mode was specified. An explicit conflict fails before the run. The [matched trial guide](matched-trials.md#measuring-the-effect-of-answer-verification) covers the equivalent trial flags.

| Profile | Model requests | Seconds |
|---|---:|---:|
| `low` | 50 | 300 |
| `medium` | 100 | 600 |
| `high` | 150 | 900 |
| `persistent` | No overall ceiling | No overall ceiling |

A finite run must be able to afford its mandatory stages. Protect those requests during research and keep a time reserve (10% capped at 30 seconds by default). A persistent run has bounded graph windows and can reassess a stalled strategy. Request timeouts and cancellation still apply. Search allowance is separate. Choose a budget profile for the run and a `ContextConfig` for context sizing.

The [budget rules](../gaia_agent/budget.py) start with planning and a proposal. Review adds one assessment. Final or an enabled fallback adds one selection slot. This gives minimum starting budgets of four requests for Review with fallback, three for mandatory Review, and three each for Direct and Final with fallback. A generated program also needs a program audit, and extra readers or a decoder require additional capacity at dispatch.

For finite runs the graph safeguard is `8 × max_calls + 32` transitions. Persistent runs use windows of 128 transitions with reassessment at 112. Two stalls prompt a new strategy. The default blocker threshold is four. These are configurable safeguards, independent of successful action counts. See [the common state](../gaia_agent/agents/workflow.py), [per-run settings](../gaia_agent/agents/settings.py) and [approval snapshots](../gaia_agent/agents/review/snapshots.py).

To compare configurations on course tasks, `python -m gaia_agent.benchmark.compare` accepts `--answer-mode`, `--profile`, `--reasoning-effort` and `--max-search-requests`. The effort applies to the two native reasoning variants. The search allowance applies to each attempt separately. Changed settings require a fresh checkpoint. The [first notebook](../README.md#run-the-notebooks) exposes the same settings for individual runs. Its checked-in example uses 900 seconds and 50 requests. The [matched runner](matched-trials.md#conditions) uses 300 seconds and 50 requests.

### Role settings

Use the same role names for either agent. For example, this offline configuration gives the director a short response budget and lets the final decision use a larger one.

```python
from gaia_agent.agents.settings import AgentConfig

settings = AgentConfig.resolve(
    default_model="gpt-5.6-luna",
    native_reasoning=True,
    reasoning_effort="low",
    models={
        "director": {"verbosity": "low", "max_output_tokens": 2048},
        "final_decision": {"max_output_tokens": 4096},
    },
)
```

Pass `settings=settings` to `create_agent`. A role can also be a model name or a mapping with `model`, `reasoning_effort`, `verbosity` and `max_output_tokens`. Later settings override only the options they specify. The final decision inherits the director's options first. An explicit output limit holds across retries. A low limit may truncate a program or use up the allowance on reasoning before an answer appears. Transcription accepts a speech model name only.

Use the same role names for model settings, context budgets and request receipts. For example, `code_writer` selects the model that writes Python and its evidence allowance. A retired name such as `compiler` will fail validation before dispatch. The [migration guide](architecture/workflow-migration.md#updating-local-callers) lists the current names. Historical reports can still group older receipts by role.

### Evidence context

Both agents select fresh evidence for each request. The planner starts at 8,000 tokens, the final decision at 32,000 and other roles at 16,000. The allowance doubles as needed up to 96,000. A shorter input stays short. The builder filters for authorization and relevance before sizing and grows for distinct readings, disagreements and cited records. Repeated text and old recall pages can use spare space. A request can still leave something out. Each shortened reading retains its ID and coverage, and the original stays available for inspection.

```python
from gaia_agent import AgentConfig, ContextConfig

adaptive = AgentConfig.resolve(context=ContextConfig())
adaptive_60k = AgentConfig.resolve(context=ContextConfig(default_tokens=60_000))
fixed_50k = AgentConfig.resolve(context=ContextConfig(adaptive=False, default_tokens=50_000))
fixed_60k = AgentConfig.resolve(context=ContextConfig(adaptive=False, default_tokens=60_000))
limited = AgentConfig.resolve(context=ContextConfig(
    role_tokens={"planner": 6000, "code_writer": 24_000},
    model_tokens={"local-deployment": 32_768},
))
```

Pass one of these as `settings` to either agent. `role_targets` and `initial_tokens` set starting sizes. `role_tokens` sets a ceiling per role in place of `default_tokens`. A smaller explicit page limit or available model window wins. Keep `model_tokens` aligned with each deployment. The [window table](../gaia_agent/memory/settings.py) covers the project trial models using the [OpenAI model catalog](https://developers.openai.com/api/docs/models). A configured deployment can reduce those windows. The fallback for other deployments is 128,000 unless you set `default_capacity`. The builder reserves space for the instructions, schema, supplied context and response, including the larger truncation retry when enabled. A larger evidence allowance grants no extra model calls or tool access.

For supported models, the [counter](../gaia_agent/memory/tokens.py) uses [tiktoken](https://github.com/openai/tiktoken) with [bundled offline vocabularies](https://pypi.org/project/bpe-openai/). It measures ordinary text and compact Unicode JSON even in a fresh process. An unmapped tokenizer uses a conservative UTF-8 byte estimate. Set a smaller deployment limit for a constrained local server.

Look for `evidence_context` on a model usage record or a trial receipt. `counter` names the tokenizer or `utf8_bytes`. `target`, `ceiling`, `allocated` and `used` describe the evidence page. `sent` measures its serialized evidence field after prompt formatting. `available`, `included`, `shortened`, `compacted`, `shared` and `omitted` count eligible records, selected records, text excerpts, reduced metadata, copies linked to another reading and missing records respectively. Shortening and compaction can overlap. A no-room notice can still take a few tokens. Use the provider's `input_tokens` for the whole request and cost, including provider overhead and any images.

The [offline context comparison](../evaluations/CONTEXT.md) measures which readings, references and source identifiers reach each agent. For live comparisons, use matched inputs and fixed search allowances. Record failures, abstentions, unsupported approvals, wall time and usage by role. Price each request before summing, particularly for models with long-context thresholds or distinct cache-write rates. Keep the known subtotal and flag any missing receipts. See [the metering code](../gaia_agent/tracing/expenses.py) for the applicable rate sources and limitations.

## Comparing two local revisions

`python -m scripts.workflow_comparison` prints the synthetic fixture matrix offline. It has four matched questions for LLM and Code on both revisions and one additional two-file question for both revised agents. Review mode uses low native reasoning. All 18 attempts share a private ledger. The money columns in the SQLite ledger use integer nanodollars. Divide `spent` by one billion for USD. Verify the pinned model, pricing, daily usage and checkout revisions before enabling any paid work.

The live comparison below was designed for a specific historical checkout that is absent from this repository. For a fresh experiment with the current source, use [Live runs](#live-runs).

A live invocation of that historical comparison requires `--live --baseline PATH --project PATH --used-today N` with a clean pinned baseline checkout, the authorized configuration root and known earlier Madrid-day Tavily requests. A missing receipt leaves the full reservation outstanding and stops dispatch. Avoid restarting or deleting the ledger to bypass an interruption. Only a complete set of frozen predictions can be scored with `--report`. The smoke comparison exercises workflows and cannot establish benchmark accuracy.

Read the metrics separately. `plans` counts planner requests, which include calls for missing context. `accepted_plans` counts complete plans and `replans` counts their replacements. Each assessment distinguishes evidence available in memory, the IDs that reached the evaluator and the subset cited. A reference answer can match even when a required search was skipped. The report flags that condition separately. Earlier checkpoints may lack those details.

## Live runs

For the original 20 course questions with a local trace viewer and optional
Langfuse upload, see [traced experiments](traced-experiments.md) and the
[Luna and Mini results](course-a5ecd1b.md).

For a fresh benchmark sample with a frozen agent and a separate holdout,
follow the [unseen evaluation guide](unseen-evaluation.md).

Set up [Docker](python-workspace.md) for Python execution. Local media processing
uses FFmpeg and ffprobe. YouTube downloads can require Deno or Node.js.
For gated attachments, set `HF_TOKEN` after obtaining [dataset access](https://huggingface.co/datasets/gaia-benchmark/GAIA).

```sh
# Try a single question with one agent.
python evaluate.py --agent llm --limit 1

# Try both agents with native reasoning off and on. This makes four attempts.
python -m gaia_agent.benchmark.compare --limit 1 --output results/trial-01.jsonl

# Report completed attempts offline.
python -m gaia_agent.benchmark.compare --report --output results/trial-01.jsonl
```

Each attempt uses a new evidence store. The runner removes it before saving the prediction.
The default checkpoint is `results/comparison-v2.jsonl` to keep earlier results separate.
Omit `--limit` to continue through the full course set. The same file resumes
prior attempts, including errors. Use a fresh filename when changing code,
model, settings or input data. Use `--search-provider auto` to enable OpenAI
search with optional Brave fallback. The comparison defaults to OpenAI search.

For a separate process and empty store per attempt, see the [native GPT runner](native-gpt.md)
and [matched GPT and Qwen trials](matched-trials.md). Both use prepared local inputs.
The [historical scores](progress.md) came from earlier versions.

## Expenses and diagnostics

Live calls can incur charges. Check estimated totals in the second GAIA notebook
cell. Local receipts in `results/expenses.jsonl` omit prompts and answers. Unpriced
calls such as Brave searches are excluded. Check provider billing for actual costs.

Use `SHOW_LLM_IO = True` to inspect model requests and replies. Traces can contain
source material, so keep them private. Test a search provider separately with
`python scripts/check_search.py --provider auto "site:nasa.gov Hubble"`.
