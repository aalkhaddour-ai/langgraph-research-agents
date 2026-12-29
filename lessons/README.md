# From a support ticket to a research agent

A customer reports an outage at 23:52 on March 31. An automated receipt arrives one minute later. A person replies at 00:11. Does the customer earn a credit, and on which bill?

The [agreement](../examples/service_credits/terms.txt) defines which reply counts. The [incident export](../examples/service_credits/incidents.csv) adds duplicates, planned maintenance and a monthly cap. These two fictional files carry the example through all 16 lessons.

**[Read the tutorial](../docs/tutorial.md)** · [Set up Jupyter](../README.md#run-the-notebooks) · [Compare the workflows](../docs/architecture/README.md)

## Choose a starting point

- **New to Python** — Open [First steps](../examples/00_python.ipynb) and work through lessons 1–4 in order.
- **Comfortable with Python** — Start with [lesson 5](../docs/tutorial.md#05-give-the-assistant-a-question). Follow one decision from the question to the evidence it uses.
- **Reviewing the design** — Start with [the two graphs](../notebooks/04_architecture.ipynb), then work through lessons 9–15. Compare the program's output with the evidence the evaluator sees.

## Lesson map

| Lesson | Try it yourself |
|---|---|
| [01 · Was the reply late?](../docs/tutorial.md#01-was-the-reply-late) | Count the minutes across midnight. Change the human reply to 00:07 and check the boundary. |
| [02 · Functions](../docs/tutorial.md#02-where-a-function-begins-and-ends) | Predict what happens when you define a function and never call it. |
| [03 · Look up a rule](../docs/tutorial.md#03-look-up-the-rule) | Request a priority missing from the agreement. Observe how the program reports the gap. |
| [04 · Connect two steps](../docs/tutorial.md#04-connect-two-steps) | Follow the output of one function into the next through shared state. |
| [05 · Ask the agent](../docs/tutorial.md#05-give-the-assistant-a-question) | Identify the original question, the attachment and the response. |
| [06 · What the model sees](../docs/tutorial.md#06-what-the-model-sees) | Separate the task instructions from the evidence in a model request. |
| [07 · Planning](../docs/tutorial.md#07-make-a-plan) | Identify what the planner must learn before deciding how to answer. |
| [08 · Evidence](../docs/tutorial.md#08-keep-track-of-evidence) | Trace one observation back to the file it came from. |
| [09 · One incident](../docs/tutorial.md#09-follow-one-incident) | Run the [LLM example](../examples/01_incident.ipynb). Find the director's request and check which reply stopped the clock. |
| [10 · A month of records](../docs/tutorial.md#10-check-a-whole-month) | Work out which rows qualify before applying the monthly cap. |
| [11 · Execution and replay](../docs/tutorial.md#11-run-and-replay-the-code) | Run the [monthly audit](../examples/02_monthly_audit.ipynb) with Docker. Compare the row decisions in both executions. |
| [12 · Tool choice](../docs/tutorial.md#12-choose-the-right-tool) | Decide when a file read is enough and when a computation is needed. |
| [13 · Answer review](../docs/tutorial.md#13-check-the-answer) | Check whether the cited evidence supports each part of the answer. |
| [14 · Debugging](../docs/tutorial.md#14-find-the-first-mistake) | Count the duplicate twice. Identify the first incorrect value even if the final bill stays the same. |
| [15 · Evaluation](../docs/tutorial.md#15-measure-results) | Recompute [aggregate metrics](../examples/03_evaluation.ipynb) and compare correct answers with reviewer approvals. |
| [16 · Extend the agent](../docs/tutorial.md#16-add-a-small-tool) | Add a tool and test both when it should run and when it should stay unused. |

## Check your work

The first human reply took **19 minutes**. The incident belongs on the March bill. In the monthly audit, compare **USD 336 before the cap** with **USD 288 after it**. Double-counting a duplicate can leave that final amount unchanged. That is why the exercise checks the intermediate rows too.

The notebooks start with empty outputs. Run each one from the first cell down. The tutorial includes worked examples if you prefer to read along. The [notebook guide](../examples/README.md) lists the requirements for each exercise.
