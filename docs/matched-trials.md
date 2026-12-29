# Comparing the two agents across models

The [matched runner](../scripts/run_trials.py) runs four configurations for
one backend. Each gets the same 20 questions, the same named attachments,
fresh live tools and the same agent code. The scoring script has separate
access to the community labels. It never submits answers.

See the [evaluation protocol](unseen-evaluation.md) for arbitrary manifests, offline references and the history of the development and holdout splits. The 13 reserved questions have already been evaluated.

## Conditions

| Setting | Value |
|---|---|
| Agents | LLM and Code |
| Qwen | Qwen3-4B Q4_K_M via llama.cpp b13569, seed 42, temperature 0 |
| GPT | The [trial adapter](../gaia_agent/benchmark/trial_models.py) accepts `gpt-5.4-mini` (default), `gpt-5.4-nano`, `gpt-5.6-luna` and `gpt-5.6-terra`. Availability depends on the configured provider. |
| Native reasoning | Disabled or enabled. Qwen has a 160-token thinking budget. GPT uses low effort. |
| Limits per question | 50 provider model requests including specialists and retries, 300 seconds, [adaptive evidence sizing](experiments.md#evidence-context) per request |
| Search | [Independent live search](../gaia_agent/benchmark/live_search.py) with public endpoints by default, Tavily only, Brave only, or public endpoints with Brave backup |
| GPT vision | The selected GPT model reads images and video frames with the same reasoning setting |
| Qwen vision | Local Qwen3-VL-2B-Instruct Q4_K_M with the Q8 projector and thinking disabled |
| Speech | Whisper base.en via whisper.cpp v1.9.6 on CPU |
| Other tools | Web readers, FFmpeg and offline Python containers |

The model adapters supply the same schema outline and task instructions.
Qwen receives chat messages and a JSON grammar. GPT receives Responses
input and a strict schema. The models have different tokenizers, native
context capacities and reasoning controls. Live search can return different
pages on different requests. Compare observed outcomes under these limits,
without assuming identical generated tokens or identical retrieved sources.
Vision tasks now compare the two complete systems. Earlier GPT runs used
the same local reader as Qwen. Score those results separately.

### What counts as inspection

The planner distinguishes answers available from the givens, file properties
and source contents. A download returns a reusable file ID. A reader can also
open a URL directly. The Code researcher can propose a candidate after gathering
evidence. When the plan requires a source,
both agents can search, inspect, compute or replan while it is missing. Direct
answer proposals become available after an observation of the requested type.
In Review mode the evaluator checks the citations independently. A duration can come from
metadata. A claim about contents needs an observation or a checked calculation
using the file. At the budget limit the director can still select a justified
answer from sufficient readings. A missing mandatory source blocks submission.

### Measuring the effect of answer verification

Use the same inputs in a separate trial root per mode. Both `LLMAgent` and
`CodeAgent` accept `answer_mode`. Native reasoning is a separate setting.

| Python value | Flag for `scripts/run_trials.py` | What happens at the first proposal |
|---|---|---|
| `"review"` | `--answer-mode review` | The evaluator checks the answer. The agent may revise it. |
| `"direct"` | `--answer-mode direct` | The director selects the first eligible proposal for assembly and formatting. |
| `"final"` | Default or `--answer-mode final` | One tool-free model call selects the answer from the question, output requirements, evidence, calculation and draft. |

Direct and Final skip independent answer review. A returned answer can be
`unreviewed` or `best_effort`. An explicit `unresolved` decision withholds the
answer. See [status definitions](architecture/glossary.md#review-and-evaluation-terms).
Older rows with only `verify_answer=False` count as `"direct"` during scoring.
Every mode keeps program checks, sandbox isolation, assembly and formatting. The formatter
can validate numeric precision or order a list. A `text` contract allows
multiword values and punctuation, so passing validation does not establish
which part of a source is the requested value.

With `--trace-methods`, compare `method_trace.proposal` with `answer` in
final mode. Check `calls_by_role.final_decision` for the extra call. The
runner and scorer refuse to mix modes. Use `--answer-mode review` to resume a
reviewed trial. The staged 2023 test release still pins Review for its
launcher and workers. A withheld answer has status `unresolved` and can
end before the selection call.

### Isolation

A single attempt means one question, model, agent and reasoning setting.
A fresh Python child starts with a temporary home and empty evidence store.
Only the named original attachment is imported. The process exits and its
temporary directory is removed before the prediction is saved. This also
discards temporary transcripts, source downloads, agent
memory and generated programs. Shared installed tools, model weights,
original inputs, usage receipts and scored results are retained. Earlier
notebook stores and user files are left untouched.

`--trace-methods` saves the planned answer format, the final
`output_validation` result, plan targets, dependencies, the first lookup, web
leads and reader findings alongside image transcriptions, methods, programs,
executions and assessments. For a tool-free final decision it also records
the stopping reason and attempted searches. These optional private JSON
fields may contain sensitive task or source text. They exclude raw images
and model traffic. On exceptions, `failure_site` records the agent function
and line when available, without the exception text or frame contents.
The scorer ignores these diagnostics.

By default, frame measurements keep timings, numeric values and program
attempt statuses. The runner counts sandbox attempts separately from valid
results. A draft that fails preflight never executes. An audit rejection happens after execution. For a local diagnosis, add
`--trace-frames` to a new run. Each attempt JSON then
includes `frame_batches` with the reader's query, ordered timestamps and
visual descriptions before filtering or identification. The trace also
keeps feature groups, independent visual checks, classified rows, the answer
type, the computed answer and any blocking program review issues. It records
the candidate names and visual cues without saving the full publisher excerpt or transcript.
These observations may reveal video content. Keep the results private.
No images are saved in the trace and the scorer does not use it.

The matched runner fetches remote inputs anew for every attempt. Tools
can reuse a recording and its frames within that attempt. The [GAIA notebook](../README.md#run-the-notebooks)
has a separate, optional `REUSE_MEDIA` setting. It can reuse a verified
original from the same question while rebuilding observations from scratch.
An explicit `cache_dir` selects a parent for private stores. A caller supplying
`store=` controls which inputs are preloaded.

Run IDs stay out of model instructions. OpenAI requests set `store=False`
and the report separately records provider prompt caching. Local inference
servers disable prompt caching and erase each allocated slot after use.

## Running on the configured workstation

The private directory `results/head-to-head/` contains the original
`inputs/questions.json` manifest, five named task files, local models in
`runtime/` and the isolated speech helper in `speech/`. Model weights,
benchmark data and private results are deliberately excluded from Git.
Use a fresh trial directory so the original checkpoints remain untouched.
The following example reuses installed services on the same workstation.

```sh
mkdir -m 700 results/matched-vision
cp -R results/head-to-head/inputs results/matched-vision/
ln -s ../head-to-head/speech results/matched-vision/speech
# Qwen only
ln -s ../head-to-head/runtime results/matched-vision/runtime
```

GPT runs use the OpenAI API for all image-bearing requests and need no
llama.cpp servers. For Qwen only, launch the following services from
separate terminals. Both use private Unix sockets. After a clean
stop, check that the corresponding server has exited before removing any
leftover socket. The commands below assume the installed CUDA 12.8 runtime.

```sh
# Text controller for Qwen trials
cd results/head-to-head/runtime
umask 077
env -i HOME="$PWD" LANG=C.UTF-8 PATH=/usr/local/bin:/usr/bin:/bin \
  LD_LIBRARY_PATH="$PWD:/usr/local/cuda-12.8/lib64" ./llama-server \
  --host "$PWD/text.sock" --offline --no-webui --no-cache-prompt --cache-ram 0 \
  --slot-save-path "$PWD/slots/" -t 5 -tb 6 -fa on -ctk q4_0 -ctv q4_0 \
  -ngl 99 --no-warmup -b 1024 -ub 512 -m Qwen3-4B-Q4_K_M.gguf \
  -np 4 -c 131072 --reasoning-budget 160 --reasoning-format deepseek
```

```sh
# Vision specialist for Qwen trials
cd results/head-to-head/runtime
umask 077
env -i HOME="$PWD" LANG=C.UTF-8 PATH=/usr/local/bin:/usr/bin:/bin \
  LD_LIBRARY_PATH="$PWD:/usr/local/cuda-12.8/lib64" ./llama-server \
  --host "$PWD/vision.sock" --offline --no-webui --no-cache-prompt --cache-ram 0 \
  --slot-save-path "$PWD/slots/" -t 5 -tb 6 -fa on -ctk q8_0 -ctv q8_0 \
  -ngl 99 --no-warmup -b 1024 -ub 512 -m vision.gguf --mmproj mmproj.gguf \
  -np 1 -c 32768 --image-max-tokens 768 --reasoning off
```

Run from the project root. The default Qwen batch needs no API key. GPT attempts
incur charges. A fresh project key takes priority over an exported key.
Use `--project-key` to require the project credential or `--process-key` to
use only the exported one. A GPT batch starts on the first pending question
and opens the parallel workers only after that attempt. A rejected key stops
the batch without switching accounts. Keep the two batches separate.
Saved predictions are skipped on resume, including errors.
If the connection drops, the runner stops new work. A question with no
OpenAI response stays pending. A partially completed attempt is saved so
its cost and failure are visible.

```sh
python scripts/run_trials.py results/matched-vision gpt
# Optional comparison once the Qwen servers are ready
python scripts/run_trials.py results/matched-vision qwen
python scripts/score_trials.py results/matched-vision
```

For a new experiment use a new directory with the same inputs and runtime
resources and an empty `attempts/` directory. Never add selected retests
to an existing comparison. A file named `PAUSE` inside the trial root
stops new workers between attempts. Remove that marker before resuming.

To compare GPT models, use the same search setting for each. The runner
locks each directory to one GPT model and search setting. Repeat both flags
when resuming. This example uses public search with Brave backup and needs a
Brave key. It leaves the notebook default unchanged.

```sh
python scripts/run_trials.py results/matched-nano gpt --gpt-model gpt-5.4-nano --search-provider auto --project-key --trace-methods
python scripts/score_trials.py results/matched-nano
# For Luna, prepare another directory with the same inputs and speech runtime.
python scripts/run_trials.py results/matched-luna gpt --gpt-model gpt-5.6-luna --search-provider auto --project-key --trace-methods
python scripts/score_trials.py results/matched-luna
```

### Retest one interrupted case

Use a fresh trial directory prepared with the same inputs and any required
media services. Keep the original result, provider and reasoning setting.
This example runs only index 0 with GPT Code and reasoning off.

```sh
python scripts/run_trials.py results/retest gpt --index 0 --agent code --mode off --search-provider public
python scripts/score_trials.py results/retest
```

### Inspect the vision reader before aggregation

For example, run the video question at index 1 in a fresh trial directory
prepared as above. The trace is opt-in and cannot be recovered from an
earlier checkpoint.

```sh
python scripts/run_trials.py results/retest gpt --index 1 --agent code --mode off --project-key --trace-frames
```

Use the model's one-based position to find the timestamp. Replies can
arrive out of order. Duplicate or missing positions can trigger a repair
batch. Compare against `frame_measurements` to see which times reached the
calculation. A run without a frame measurement task has no batches.

```python
import json
from pathlib import Path

attempt = json.loads(Path("results/retest/attempts/gpt-code-off/01.json").read_text())
for batch in attempt["frame_batches"]:
    for row in batch["rows"]:
        pos = row["position"]
        if 1 <= pos <= len(batch["seconds"]):
            print(batch["seconds"][pos - 1], row["labels"], row["uncertain"], row["note"])

for step in attempt["frame_measurements"]:
    print("Larger views", step["detail_times"])
    print("Candidate guide", step.get("guide", []))
    print("Identity groups", step["groups"])
    print("Local checks", step.get("checks", []))
    print("Answer type", step.get("answer_type"))
    print("Draft outcomes", step["program_attempts"])
    print("Python result", step["computed_answer"])
    for row in step["identified"]:
        print(row["seconds"], row["labels"], row["uncertain"])
```

### Retrieval and outages

The [shared research graph](web-research.md) compares query results and reads
several relevant pages. A reader still needs access to the original document
and any requested historical revision. A different search provider
cannot remove a publisher's rate limit.

The public search adapter tries the namespace-aware MediaWiki index first
for explicit English Wikipedia searches. A query can start with `Wikipedia:`
for project pages or `Help:` for documentation. The article index remains
available as a fallback. A result link to a section is checked in full,
then grouped with other links to the same document.

The notebook's `auto` setting uses the publisher's index when a tool request
explicitly targets a supported site or namespace. The current index accepts
`site:en.wikipedia.org`, `site:wikipedia.org`, `Wikipedia:` and `Help:`.
General queries and clean index misses go to OpenAI. One HTTP 200 response
can include several web operations with different outcomes. If any operation
is incomplete, the adapter discards the generated summary and keeps only URLs
from completed operations. With no usable links it can try Brave. Screening
still covers the full response, and a blocked source prevents fallback.
`scripts/check_native.py` pins OpenAI for its separate diagnostic run.

- Workers share a [request schedule](../gaia_agent/tools/rate_limits.py) in
  `results/.rate-limits.sqlite3`. It stores host digests and next request times
  only. Local evidence cleanup preserves these timers. Wikipedia reads and
  searches share a conservative ceiling of [10 requests per minute](https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits).
  Brave uses its [quota and reset headers](https://api-dashboard.search.brave.com/documentation/guides/rate-limiting).
- A transient read failure allows up to two retries within the task deadline
  and 75 seconds of retry backoff. The reader respects `Retry-After`. An
  excessive wait stops the attempt. Successful repeats stay blocked.
- A missing or deleted URL (404 or 410) is a source limitation. A 403
  denies access. Search can try another index. When the service remains
  unavailable, the graph stops without calling the final answer model.
  The notebook reports the interruption and submission stays disabled.
- For an [OpenAI 503](https://developers.openai.com/api/docs/guides/error-codes),
  graph calls retry the same request at most twice, within the call and time
  budgets. Provider delays and retry vetoes take precedence over backoff.
  Readers manage their own attempts so a retry never restarts the graph.
- GPT image requests start with a 4,096-token output allowance. An incomplete
  response can retry once at 16,384. Persistent truncation stops the attempt
  unscored. The notebook trace totals visual usage and `llm_log.show_usage()`
  shows individual attempts, including output ceilings and cooldowns.

### Use Tavily for both models

Select `--search-provider tavily` for a fresh matched trial directory or
`search_provider="tavily"` for interactive runs. Set `TAVILY_SEARCH_API_KEY`
privately. The provider sends individual keyword queries using basic search.
The same source screening, ranking and page readers apply. It does not call
Brave or request a generated answer. Each request can consume credits.
`python scripts/check_search.py --provider tavily` is a **live**, billable
connectivity check. Offline tests use synthetic credentials and mock responses.

### Use Brave for both models

Set `BRAVE_SEARCH_API_KEY` privately and check access with
`python scripts/check_search.py --provider brave`. Use a fresh trial directory
prepared as above. The matched runner ignores interactive provider settings.
Use `--search-provider auto` on both commands for public search first and
Brave as backup. Matched trials give GPT and Qwen the same primary service.
Both `auto` and `brave` require a Brave key before workers start.
The commands below show the Brave-only configuration.

```sh
python scripts/run_trials.py results/matched-brave qwen --search-provider brave
python scripts/run_trials.py results/matched-brave gpt --search-provider brave
python scripts/score_trials.py results/matched-brave
```

Both backends use the same search provider throughout a directory. Older
checkpoints count as public. A rejected Brave credential stops new work and
leaves the affected question pending. Each worker receives only required
credentials via standard input. Search credentials never enter model prompts.
The native GPT validation script keeps its original hosted tools.

## Reading the results

The [scorer](../scripts/score_trials.py) matches IDs and question wording
against the pinned course reference by default or private labels supplied
with `--references`. It ignores case and outer whitespace
for exact match. Agent errors count as misses. Missing runs and tool outages
are excluded from accuracy. Check coverage alongside the number correct.

- `report.md` shows totals by model and configuration, including cleanup checks.
  When failures affect some questions, a second table compares only the
  indices where all eight configurations returned an answer.
- `summary.csv` covers all eight settings or four with `--backend`. `details.csv` contains individual
  answers, references, tool errors and usage. `searches` counts agent queries.
  `provider_requests` counts recorded provider attempts and `brave_requests`
  counts the Brave subset. Both are blank for older runs.
  The private attempt JSON records `search_events`, `model_errors` and
  `tool_retries`. An outage has `status=tool_unavailable`, a blank answer,
  a failed tool and a cause. Its usage still counts toward costs.
- Input includes cached tokens. Output includes native thinking. The local
  server reports total completion tokens without a separate thinking count.
  `total_tokens` covers text calls. The `vision_*` counters cover whole
  requests containing images, including the accompanying text. The private
  `combined_tokens` field includes both text and vision. The private
  `vision_usage` list records image counts, token usage, output limits,
  truncation, HTTP status and estimated cost for each returned attempt.
  Audio and non-model tools are counted by invocation.
- USD estimates use standard token prices for
  [GPT-5.4-mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini),
  [GPT-5.4-nano](https://developers.openai.com/api/docs/models/gpt-5.4-nano)
  or [GPT-5.6 Luna](https://developers.openai.com/api/docs/models/gpt-5.6-luna).
  Luna prices [cache writes](https://developers.openai.com/api/docs/guides/prompt-caching)
  separately from reads. Both are part of input. The runner prices each request
  before summing so long-context rates apply only to individual long requests.
  They exclude hardware, electricity, network costs and any Brave fees.
  Brave attempts appear as unpriced in the private expense log.
  `priced_usd` covers reported text and vision API usage,
  even for interrupted attempts. `estimated_usd` stays blank when a paid
  request has no usage report. `uncached_usd` prices the same reported
  tokens at full input rates for comparison.
