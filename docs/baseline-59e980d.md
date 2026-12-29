# GAIA baseline after removing specialized solvers

At commit `59e980d`, **GPT-5.4-mini with low effort matched 11/20 with either
agent**. Qwen3-4B peaked at **3/20**. The [earlier 20/20 runs](progress.md)
used curated evidence or question-specific logic. All 20 questions have been
used in development, so these results measure regression performance.

## First attempts

| Model | Agent | Reasoning | Exact | Errors | Input tokens | Output tokens | API USD |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen3-4B | LLM | Off | 2/20 | 0 | 348,467 | 37,207 | 0 |
| Qwen3-4B | LLM | On | 2/20 | 1 | 495,677 | 82,092 | 0 |
| Qwen3-4B | Code | Off | 2/20 | 0 | 251,848 | 30,799 | 0 |
| Qwen3-4B | Code | On | 3/20 | 1 | 334,390 | 68,907 | 0 |
| GPT-5.4-mini | LLM | Off | 6/20 | 1 | 491,120 | 19,088 | 0.406716 |
| GPT-5.4-mini | LLM | Low | 11/20 | 1 | 298,023 | 67,199 | 0.500943 |
| GPT-5.4-mini | Code | Off | 6/20 | 1 | 361,947 | 21,876 | 0.304584 |
| GPT-5.4-mini | Code | Low | 11/20 | 0 | 150,720 | 62,994 | 0.387268 |

Across both agents, enabling reasoning took Qwen from 4 to 5 matches in 40
attempts with 47% more text tokens. GPT went from 12 to 22 matches with 35%
fewer text tokens. At low effort the LLM reviewer supported 8 of GPT's 11
matches. The Code reviewer supported 2 of 11. The other matches came from
best-effort answers. Keep review status separate from correctness.

## Conditions and limits

- One pass per configuration using the [matched trial setup](matched-trials.md).
  Qwen3-4B Q4_K_M used a 160-token thinking budget when enabled. GPT used low
  effort. These settings are model-specific. Both had 20 model calls, 50 actions
  and a nominal 300 seconds per question.
- Both used public search, local Qwen3-VL-2B and Whisper base.en. Brave and
  hosted OpenAI search were disabled. Live results varied. DuckDuckGo often
  returned HTTP 202 or 403 and Wikipedia sometimes rate-limited requests.
- Each attempt started in a fresh process with only the original task and any
  attachment. All 160 local cleanup checks passed. OpenAI reported 217,856
  cached input tokens, included above. Provider caching is outside local control.
- Community references were joined after prediction. Exact match ignores case
  and outer whitespace. Two Qwen errors and three GPT attempts with HTTP 503
  counted as misses. There were no replacement runs or submissions.
- The table counts main-model tokens. Shared vision added 118,464 input and
  138,531 output tokens. Estimated API cost was **$1.599511** for reported
  usage. The three 503 responses lacked receipts. Local compute is excluded.

## Where Qwen struggled

| Observation across four variants | Qwen | GPT |
|---|---:|---:|
| First tool searched an empty evidence store | 31/80 | 0/80 |
| Attempt included a duplicate tool request | 42/80 | 17/80 |
| External research attempts that got search links | 38/40 | 34/40 |
| External research attempts that tried a web or Wikipedia reader | 6/40 | 16/40 |
| Correct among answers marked verified | 1/16 | 16/20 |
| Code agent program attempts that failed | 33/33 | 9/17 |

The research group contains ten questions grouped for analysis only.
In 33 of the 38 Qwen attempts with links, neither web reader ran. Link
relevance is unknown. All 33 recorded Qwen program attempts failed during
execution (21), installation (7), timeout (3) or output validation (2).
The shared vision reader hit its output limit on six Qwen attempts and five
GPT attempts. Reliability problems affected both agents.

## Follow-up on GPT failures

The Code researcher chose `done` on 24 of 40 GPT attempts. All 24 went
straight to the tool-free final choice with zero answer reviews. Both runs
at index 1 acquired a recording and stopped after four calls, without
inspecting any frames. Only one matched the reference.

The three HTTP 503 receipts reported `server_is_overloaded` from OpenAI.
They interrupted the planner at index 1, the assistant at index 16 and
the final choice at index 18.

Two separate index 1 diagnostics with GPT-5.4-mini vision and reasoning
off returned 2 against a reference of 3. The largest visual request used
13,872 input tokens and 475 output tokens. Neither run hit an output limit.
The [current runner](matched-trials.md) changes the vision reader, retry
policy and review path. The historical scores above remain unchanged.

## Can Qwen use a known good source?

I tested the LLM agent with reasoning off on eight fictional lookups. Each
passage contained the requested identifier and a distractor. In the search
condition, any ordinary query returned the correct link without the answer.
These offline checks are separate from GAIA.

| How the same fact was supplied | Original prompt | Extra tool guidance |
|---|---:|---:|
| Passage in question | 8/8 | 8/8 |
| Direct URL | 2/8 | 1/8 |
| Available through search | 0/8 | 0/8 |

With the original prompt, Qwen got a search link in three cases and opened
none. Adding short instructions about when to search, open a page or use local
memory increased that to five links, still with none opened.

Called directly, the page reader returned the correct identifier without the
distractor **8/8** times. In a separate direct-URL test, the harness chose
only the first action, opening the page with the question. The agent then
returned **6/8** exact answers. Both remaining answers contained the right
identifier with extra prose. The reviewer approved all eight. This isolates
two issues in these examples, choosing a useful action and checking the
requested answer format.

I also tried four simple calculations twice each, with inline numbers and
with a file. The Code agent was asked to use the standard library in an
offline environment without extra packages. Seven tasks triggered unavailable
dependency requests. Adding a short `solve(inputs)` example with
`packages=[]` got all eight tasks to Python, up from one. Both prompts
matched **2/8** answers. Fourteen of 16 program runs with the example still
failed, including file path, value and syntax errors. A known-good program
and its replay succeeded in Docker.

## Next experiment

1. Compare the full tool menu with a smaller set based on available inputs.
   Keep the model in charge of choosing a source. Measure whether it opens
   useful leads, handles distractors and stops when the prompt is sufficient.
2. Check the Python interface, file bindings and requested output form before
   accepting results. Give the agent one specific error to repair at a time.
3. Repeat on new tasks with separate evaluation data. Consider fine-tuning on
   unrelated tool choices and repairs only if these failures persist.

These are small, single-pass diagnostics. The temporary changes were confined
to the experiments. The agent prompts, tools and model weights are unchanged.

## Follow-up after adding retrieval limits

I retested only index 0 with GPT-5.4-mini, Code, reasoning off and public
search. The first run encountered rate limits and returned an incorrect
answer. The isolated retest matched the community reference after one
successful Wikipedia lookup. It took 13.1 seconds and seven model calls
at an estimated $0.0139. The final answer remained unverified. No retry
was needed, so this run alone cannot establish that retries caused the
improvement. The baseline above retains the original miss.
