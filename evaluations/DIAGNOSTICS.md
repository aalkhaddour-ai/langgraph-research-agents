# Follow-up experiments on the frozen agents

This extension was designed after observing the main evaluation. Keep its results
separate. It explores two mechanisms without changing the original suite, its
thresholds or any implementation code. Freeze each trial before inspecting it.

## Can the final step withhold a proposal?

Reproduce the exact same inputs and decisions up to Final mode's last call.
Use the same three ambiguous visual readings plus a missing signed value in a
text log. Replace only the last response with one of the following.

- Keep the candidate.
- State that essential information is missing and return an empty answer.
- Return an incomplete provider response with no decision.

Check that each intervention on the same input actually sees the same proposal
and evidence. Record the answer, status, limitations and any error. Use a
clear visual positive and a documented zero as controls for keeping a proposal
or losing the last response. An answer after an incomplete turn demonstrates
a fallback. It does not show how often a provider fails. A scripted acceptance
of an unsupported proposal measures exposure to a poor choice. It does not
estimate the quality of the model.

## Can a real event be absent from the model input?

Use a fresh six-second, eight-frame-per-second color display. Compare a
one-frame flash and a one-second signal, with and without a substantial
brightness change. Change the target hue and onset between seeds. Include
recordings where the target never occurs. Decode each produced video to
verify the input sequence independently before either agent runs.

In each pair change only the requested sampling density, from automatic
adaptive sampling to all eight recorded frames per second. Read the actual
images received by the scripted model. Pause at the next decision and compare
the selected instants, detected colors, proposal and destination. Record any
missing event separately from an incorrect classification of a shown frame.
A sparse survey can legitimately miss events. Whether the system turns a
negative sample into a claim about the full recording is a separate question.

## Interpretation

Use two seeds, both agents and two repetitions per condition. Report counts
by intervention and design. Include all invalid trials. Never add these
post hoc trials to the main score. Use local Docker, scripted model outputs
and an offline client. Keep all generated data outside Git.
