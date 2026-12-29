# Decision handoff checks

These are paired follow-ups to the original evaluation. Always report the
[unchanged protocol](PROTOCOL.md) first, including its non-submissions. Freeze
both runtimes separately with the **same** extension before comparing results.
The reserve is excluded. No new reference value enters an agent request.

## Can an additional decision finish the original workflows?

Version 1 of the scripted model pauses on a second decision after a calculation
or a successful program. An implementation requiring that decision can reach
the pause even when a usable result is visible. The extension adds **one**
response when the operation reports a successful, whole-question, scope-matched
value and an evaluation or finish action is offered. Use the reported value
and references verbatim. Stop where the original scripted model stops for a
subtask, missing input, description, or visual probe. Never derive an answer
from the expected output, file contents, task name or hidden signal sequence.

Keep the same 39 designs, seeds, repetition counts, input hashes and scoring
rules. Compare the old and new runtime under this extension. On the old
runtime check whether extending the fixture changes any verdict, destination,
value or number of requests. A previously unsupported result becoming a
checkpoint tests the opportunity to recover. It does not show that a model
will recover or even decide to investigate.

## What survives a failed last call?

Use the six original selection experiments from [the diagnostics](DIAGNOSTICS.md).
Force the same proposal from the agent-visible result even if the source is
ambiguous. Ignore visual uncertainty **deliberately** to isolate the backstop.
Apply each of the following three inputs to every case, including clear controls.

1. Supply no assessment, as in older archived responses.
2. Explicitly assert sufficient evidence, even where that assertion is wrong.
3. Explicitly report insufficient evidence, even where the evidence is clear.

Use the same support text and IDs in all three. Send a new field only when
the response schema offers it. A runtime without the field gets the unassessed
input in each arm. The original interventions after a proposal remain keep,
explicit missing information on ambiguous cases, and incomplete on every
selection dispatch. A blocked proposal stops at the next investigation
decision. A refusal to propose, an unresolved decision, a best-effort answer
and an unverified submission are distinct. The deliberately incorrect arms
measure the limits of software checks, not expected error rates.

Check all pre-intervention turns and the first selection request for equality
within each group. Check retries separately. They must repeat the same visible
request and follow an incomplete envelope. Reject any unexpected checkpoint,
missing cell, different history or trace error. Report all conditions, including
unfavorable outcomes. Keep this experiment separate from version 1 scores.

## Reproduction

For each pinned runtime with the same evaluation sources, use fresh directories.
Use the original setup in [the guide](README.md) and its offline guard.

```sh
python -m evaluations.continuation record "$pairs" --expect-runtime "$runtime"
python -m evaluations.continuation score "$pairs"
python -m evaluations.recovery record "$recovery" --expect-runtime "$runtime"
python -m evaluations.recovery inspect "$recovery"
```

Add `--compare "$old_pairs"` or `--compare "$old_recovery"` when comparing.
Do not pass the version 1 archives to these commands. The extension has its
own source identity.
