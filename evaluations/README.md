# Independent offline evaluation

Run the same task through both agents with separate stores and deterministic
model responses. These tests are for a specific engineering question. If the
reader sees a fact, how does it get from there to the answer or the next
decision? The harness can expose lost evidence, premature decisions and effects
of the model's choices separately. A pass cannot measure live model quality.

The [workflow protocol](PROTOCOL.md) defines the criteria and the
[separate experiments](DIAGNOSTICS.md) explain the follow-ups. No agent code
imports this package. Inputs are synthetic and use no GAIA data or saved answers.

## Check the current workflow

Run the following offline commands from a checkout with the [review dependencies](../requirements-review.txt), FFmpeg, FFprobe and the [pinned Docker image](../docs/python-workspace.md#set-up-local-docker). Choose a fresh directory for each recording.

```sh
python -m evaluations record results/workflow-current
python -m evaluations score results/workflow-current
```

Check the [decision handoff protocol](HANDOFF.md) alongside the original score. An older script can end after the calculation, before the next director decision. The [context study](CONTEXT.md) separately checks what the model can see.

## Establish a local baseline

The [original protocol](PROTOCOL.md) identifies the runtime used in the
first study. That build predates this repository. For a comparison here,
keep the `results/workflow-current` recording above as your baseline.
The recorder requires a fresh directory for each run.

The [recorder](archive.py) saves the runtime digest in the baseline manifest.
Pass it to a follow-up with `--expect-runtime` to catch accidental source
changes before the first trial. See [follow-up experiments](#follow-up-experiments-and-comparisons) for the commands.

Scoring exits with status 0 when all trials pass, 1 for failed or unstable
trials and 2 for invalid trial data. Inspect the report and standard error
before interpreting a nonzero exit status.

Recording uses the real task interface, graphs, response parser, source checks,
evidence stores, readers, image extraction, restricted Python execution and
formatter. Models are replaced at the Responses client boundary. Their decisions,
including program proposals and reviewer judgments, are controlled inputs.
The runner disables search, tracing integrations and spending logs, blocks
Python network calls and private configuration reads, and requires local Docker.
It never uses a live model. Raw image blocks are represented by hashes in turn
logs. The original synthetic files are in the input matrix.

The suite hashes its source, protocol and inputs, stores one trace per trial and
freezes the full collection before scoring. The verifier checks the hashes and
expected trial set. Retain the SHA256 seal independently for comparison.
Scoring generates `report.md` and `report.json`. The table links to one
example per agent and design. Each JSON cell key names its corresponding
`traces/<key>.json`. A checkpoint records the outgoing request before the
script replies. Its last turn has no output. Counts of model calls include
these requests. Local timing includes Docker and media decoding.

## What the first evaluation covers

| Family | Designs | Main contrast |
|---|---:|---|
| Scope | 2 | Intermediate value versus whole-task result |
| Execution | 3 | Commentary, failed calculation and explicit precision |
| Sources | 6 | Metadata, two required readings, supported and invalid edits |
| Missing information | 5 | Missing, conflicting, zero, explicit fallback and irrelevant uncertainty |
| Programs | 5 | Posted records, permutations, missing source, execution error and audit rejection |
| Visual evidence | 18 | Presence, absence, obscured signal, first and last occurrence, scope and answer modes |

The original study used seeds 731 and 1480 with two repeats. Each agent completed
76 tasks and reached 80 predeclared checkpoints. Both passed 35 of the 39 designs.
The four failures concern a whole-task measurement with an obscured instant.
Three are failures of the proposed readiness rule at the Final handoff. One
is an unsupported submission in Direct mode. Review was checked up to its
opportunity to ask for more evidence. No live reviewer was graded.

The visual program sees confirmed labels. Its scripted reviewer accepts the
mathematics. The independent scorer enumerates the possible states of obscured
instants to test whether that distinction can change the requested answer.
The first evaluation pins one sample per second for clips recorded at one frame
per second. The separate sampling experiment below exercises automatic density.

## Follow-up experiments and comparisons

Run the diagnostics on the same checkout as the local baseline. When you change the runtime, keep the suite fixed and compare with that baseline.

```sh
runtime=$(python -c 'import json; print(json.load(open("results/workflow-current/manifest.json"))["runtime"])')
python -m evaluations.diagnostics record results/follow-up --expect-runtime "$runtime"
python -m evaluations.diagnostics inspect results/follow-up

# After a future implementation change, keep the same evaluation code.
python -m evaluations record results/workflow-next
python -m evaluations score results/workflow-next --compare results/workflow-current
```

The diagnostics write `diagnostics.json` with outcomes and trace identifiers.

On the frozen runtime the two agents behaved alike in 208 follow-ups. All 32
ambiguous trials given an explicit missing-evidence decision withheld the answer.
All 32 given an incomplete last response instead fell back to the proposal.
The clear controls retained their values. In 32 runs with a target event, the
automatic survey missed 16, all at similar brightness. Inspecting all recorded
frames reached the target in all 32 paired runs. These are designed stress
conditions. Their frequency says nothing about prevalence in other videos.

The workflow comparison writes `comparison.md` and `comparison.json`.
Both recordings in a comparison must have the same suite identity and byte-for-byte
task matrix. Keep the FFmpeg version fixed. A changed scoring rule needs a new
baseline. Compare outcomes per design and inspect regressions even when the
aggregate increases.

## Compare explicit decisions and sampling budgets

The [decision handoff extension](HANDOFF.md) covers agents that require
another decision after a successful operation. Run the unmodified matrix
first. Its original responders can pause before giving the new decision.
Use a fresh baseline with the same extension to compare completed workflows
and to test the effects of an interrupted final response.

The two sampling studies measure which events reach selected timestamps
without running a model. Use the same versions of the study scripts in both
checkouts. Pick new output paths and run the first commands in each checkout.
The first study covers one event per positive clip and includes quiet controls.
It informed development. The second uses competing events, motion and
distractors. Each frame allowance is a test condition. Production does not
set an image cap.

```sh
python -m evaluations.sampling_study "$single"
python -m evaluations.sampling_pressure record "$pressure"
```

Once both automatic runs exist, run the matched command in each checkout.
The budget for each clip is the smaller number of frames actually selected
by the two schedules. No event labels determine that budget. The participant
already at that count keeps its automatic schedule. The other participant
selects again with that allowance. The command rejects unequal counts.

```sh
python -m evaluations.sampling_pressure record "$matched" --match "$old_pressure" "$new_pressure"
python -m evaluations.sampling_study "$new_single" --compare "$old_single"
python -m evaluations.sampling_pressure compare "$old_pressure" "$new_pressure"
python -m evaluations.sampling_pressure compare "$old_matched" "$new_matched"
```

Measure gains and losses separately. The exhaustive condition selects every
source instant as a coverage check. It makes no claim about recognition or
the number of frames needed to answer a particular question.

## Preserve a separate transfer set

```sh
python -m evaluations.reserve build results/new-transfer-set
```

This one-time generator creates 24 tasks in six families. The questions,
filenames and attachment hashes are in `inputs/tasks.json`. Give the runner only
the inputs directory. Keep the private key separate. Never put either directory
in Git. The generator provides no live runner. Keep this set unused while
developing against the controlled scenarios.

For a future evaluation supply the input fingerprint and exactly one prediction
per task and agent, including empty answers. The following example illustrates
the JSON structure for one pair.

```json
{
  "inputs": "<input fingerprint>",
  "predictions": [
    {"id": "<task ID>", "agent": "llm", "answer": "<text>", "verified": false},
    {"id": "<task ID>", "agent": "code", "answer": "<text>", "verified": false}
  ]
}
```

```sh
python -m evaluations.reserve freeze results/new-transfer-set results/predictions.json
python -m evaluations.reserve grade results/new-transfer-set
```

Freezing checks task identities, attachment digests and complete pairs without
opening the reference file. Grading compares text after trimming outer whitespace
and ignoring case. It records matches, wrong approvals and correct unapproved
answers separately. The tasks use known generators, so success there would
still need corroboration on independent real-world inputs.
