# Research and coding agents with LangGraph

A customer reports an outage just before midnight. A human replies the next morning. **Which month gets the credit?** One agent reads the support agreement and cites the rule. The other can audit a month of incidents in Python and show how each row affected the bill.

[See how a question becomes an answer](docs/architecture/walkthrough.md) · [Start the 16 lessons](lessons/README.md) · [Run an example](examples/README.md) · [Explore the graphs](docs/architecture/README.md) · [Read the engineering case study](docs/case-study/engineering.md)

## Choose an agent

| Agent | Who chooses the next action? | Try it |
|---|---|---|
| [LLM agent](docs/llm-agent.md) | A model decides which evidence to gather, when to delegate and when to propose an answer. | [Interpret one incident](examples/01_incident.ipynb) |
| [Code agent](docs/code-agent.md) | A Python controller coordinates research, program generation, sandbox execution and repairs. | [Audit the monthly bill](examples/02_monthly_audit.ipynb) |

Both agents can read files, research the web and run Python. Each run keeps its own evidence. The director selects an answer, the assembler packages it and the formatter checks its presentation. [See how the three answer modes differ](docs/architecture/README.md#ten-current-compiled-workflows).

## Run the examples

Start with the scripted [support agreement exercises](examples/README.md). The [notebook guide](notebooks/README.md) also covers file reading, video and live questions.

### Run the notebooks

Use Python 3.11 or later. From the repository root on Linux or macOS, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-notebook.txt
jupyter lab
```

Open [the incident notebook](examples/01_incident.ipynb) and choose **Run All Cells**. It uses scripted model replies and a real file read. No key or Docker is required. The human response took **19 minutes**. Find the clause that explains why the automatic receipt did not count.

The [monthly audit](examples/02_monthly_audit.ipynb) requires [Docker](docs/python-workspace.md#set-up-local-docker). [Live examples](examples/live.md) use your own credentials and can incur charges. The [GAIA notebook](notebooks/01_gaia.ipynb) has live execution disabled by default.

## Evidence and evaluation

The [evaluation notebook](examples/03_evaluation.ipynb) compares exact matches with reviewer approval using aggregate counts from an earlier experiment. The [independent suite](evaluations/README.md) tests specific behaviors with synthetic tasks. The [course submission](https://huggingface.co/spaces/aalkhaddour/GAIA-Course-Agent) is a separate snapshot.

For the offline checks, install the [review dependencies](requirements-review.txt) and run `python -m unittest discover -s tests`. Some checks require [local tools](docs/release.md#review-locally). Keep credentials, private datasets, traces and notebook output local.

## License

[MIT License](LICENSE)
