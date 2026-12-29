# Worked examples

These four notebooks start with empty outputs. Run each from the first cell down to generate results locally. After setup, all four work without API keys. Only the monthly audit needs Docker.

| Notebook | What to look for |
|---|---|
| [00 · First steps in Python](00_python.ipynb) | Solve a customer's question by hand. Learn how indentation, functions and loops work, then find a rule on a page. |
| [01 · Does an automatic receipt stop the clock?](01_incident.ipynb) | Follow the LLM agent from a support ticket to the agreement it reads. Find observation `e1` in the trace and check the 19-minute delay yourself. |
| [02 · Can the right total hide a counting error?](02_monthly_audit.ipynb) | Inspect the Code agent's program, its decision on each of 13 rows and the Docker replay. See why a USD 48 error can leave the final credit unchanged. |
| [03 · Which agent did better?](03_evaluation.ipynb) | Compare accuracy, reviewer decisions, calls and known costs across 66 recorded GAIA attempts. |

## What actually ran

Notebook 00 uses only plain Python. Continue with [lesson 04](../docs/tutorial.md#04-connect-two-steps) to connect those functions with LangGraph.

Notebooks 01 and 02 use a fictional [agreement](service_credits/terms.txt) and [incident export](service_credits/incidents.csv). A [local client](service_credits/offline.py) supplies prepared model responses, including the proposed answer in 01, the [program](service_credits/audit.py) in 02 and both approval decisions. The graphs, file reads, sandbox calculation and replay run locally. Use these examples to understand the workflow.

Notebook 03 uses [published aggregate results](../docs/review-log.md#021--course-regression-and-one-time-holdout) from a frozen revision. It shows what happened with a live model, including the cases where review and correctness diverged.

## Run locally

From the project root, with Python 3.11+ in a virtual environment, run

```sh
python -m pip install -r requirements-notebook.txt
jupyter lab examples/
```

Open a notebook and select **Run All Cells**. The cells use paths relative to this folder. Only 02 requires [Docker with the pinned image](../docs/python-workspace.md#set-up-local-docker). All four run offline after setup. For an experiment with a live model, see the [live examples](live.md).
