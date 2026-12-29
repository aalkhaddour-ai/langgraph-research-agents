# Validate one GPT agent on the 20 course questions

Use [check_native.py](../scripts/check_native.py) from the project root.
It runs the same LLM graph as the notebook with GPT-5.4-mini, low reasoning,
a ceiling of 50 model requests and 300 seconds per question.
The notebook has a [longer time allowance](../README.md#run-the-notebooks). Hosted search,
native vision and transcription are available. The [matched comparison](matched-trials.md)
uses separate search, speech and vision tools to make them available to
both model families. Keep the results of these experiments separate.

## Run and score

By default the runner expects `results/head-to-head/inputs/questions.json` and
the original attachments. Pass `--inputs PATH` for another directory with the
same manifest structure and unmodified filenames. The script needs the
project environment and the same FFmpeg and Docker setup as the
notebook. A live run uses the project loader for the OpenAI key. Use
`--process-key` to skip that loader and require the exported credential.

```sh
# Start a new run or resume missing attempts in the same directory.
python scripts/check_native.py results/native-new
# Compare against the pinned community references after saving all predictions.
python scripts/check_native.py results/native-new --score
```

Use a new directory for changed code, inputs or settings. The runner
checks the digest of the agent source, runner and original inputs before
resuming a partial trial. It can still score completed older runs. Both commands
accept `--off` or `--agent code`. For development, `--only 0 1 2` runs a
subset. Keep such checks separate from full validation. The scorer reports
missing indices separately, compares trimmed case-insensitive strings and
writes a private `details.csv`. It never sends predictions to the course.
An exact match measures text agreement. This runner uses the default Final
mode. A match can be unverified. For independent answer evaluation, use
[matched trials in Review mode](matched-trials.md#measuring-the-effect-of-answer-verification).

Each question has a new process, temporary home and empty evidence store.
The child receives a credential on stdin, the original question and any
named attachment. It cannot inherit a previous session's observations via
this store. Raw files and tool state are discarded before checkpointing.
Responses use `store=False`. Any automatic provider prompt reuse is reported
in `cached_tokens`. The cost estimate includes priced model calls,
transcription and hosted search. The private ledger records interrupted
calls as well. If the provider fails, check `interruptions.jsonl` and
resume the same command after recovery.
