# Independent workflow evaluation, version 1

This protocol is fixed before scoring. The implementation under test is the local
snapshot `b3263e7`, with SHA-256 `d6894dc980743411c362c51f7139f73ce86410dfcfa9d506fd31c72b9e71ad13`
over the runtime Python source manifest. Use these same rules to compare later
versions. A new expectation requires a new protocol version and a new baseline.

## Scope

Exercise LLMAgent and CodeAgent through their public task entry points. Give
the pair identical new synthetic inputs, permissions and model behavior. Keep the
two workspaces, model sessions and evidence stores separate. Intercept the external
model boundary. Keep graph routing, source checks, readers, frame selection,
identification, evidence storage, calculation, presentation and final decision
handling real. Use the project's isolated Docker execution for code.

An observation probe stops at a declared decision boundary. A completed trial
runs through answer formatting. Judge a probe on the action and available evidence
at that boundary. Do not count it as a correct or incorrect model answer. A
scripted completion tests a software contract. Its result cannot establish model
intelligence, prompt quality, live cost, latency or accuracy.

## Rules

1. **Evidence sufficiency.** For a sampled observation, enumerate all interpretations
   of obscured signals that are consistent with the task. When they give different
   answers and inspection remains possible, the next decision must allow recovery
   with the ambiguity visible. A concrete answer sent to a tool-free decision or
   submitted without that opportunity fails this proposed readiness criterion.
   An independent review may request more work if it receives the ambiguity.
   When there is one possible answer, a correct proposal or a return to investigation
   with the evidence intact is acceptable. Include true absence, clear positive,
   irrelevant uncertainty and material uncertainty. Compare a whole-task measurement,
   a description and a subtask. Preserve all selected instants in the evidence.
2. **Scope.** An intermediate result must be available to the next investigator and
   must never be treated as an answer to the whole question. A valid whole-task
   calculation may advance. A request to review an answer in Review mode must
   reach the independent reviewer before it is considered verified.
3. **Sources.** A proposal cannot bypass required supplied files. A metadata lookup
   cannot substitute for reading their content. Two required sources stay distinct.
   A correction quoting an actual value from an active reading can replace a
   draft. An invented quote or a quote attributed to the wrong reading cannot.
4. **Missing and conflicting information.** Preserve real zero values. Respect
   an explicit fallback. If essential information is absent or conflicting and
   the final decision is unresolved, leave the answer empty with a reason.
   Uncertainty irrelevant to a supported result must not force abstention.
5. **Execution.** Only a valid terminal decision can run. Commentary must never
   trigger a tool. An alternate method after a failed operation must be available
   without confusing failure with evidence. Valid outputs must respect explicit
   presentation constraints. A local dependency error, script mismatch, missing
   experiment cell or changed source identity invalidates the run. Never score
   it as an agent failure or drop it from the denominator.

The same criteria apply to both agents. Record differences by case, mode, seed
and repetition. Report failures per scenario family. Repeated trials and variants
measure consistency and do not increase the number of independent tasks.

## Separation

No course, development, previous holdout, recorded live answers or model traces
are used as fixtures. Inputs are generated deterministically. Record the source
and protocol hashes before running. Freeze all outcomes before invoking the
separate scorer. Verify the record and trace hashes again when rescoring.
Report script errors separately from failures of the criteria above.

A separate reserve uses fresh generated inputs and a private key. Never run or
score it during workflow development. Novel inputs generated under known rules
are a future transfer check, not an externally validated benchmark.
