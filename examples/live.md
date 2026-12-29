# Live examples with your own credentials

Run these examples from the repository root after [installing the project](../README.md#run-the-notebooks). Copy the blank [configuration template](../.env.example) to a local `.env` only if you do not already have one. Set `OPENAI_API_KEY` and select an available `OPENAI_MODEL`. Both examples make paid requests. The monthly audit also requires [Docker](../docs/python-workspace.md#set-up-local-docker).

For the same exercise with scripted replies, use the [offline notebooks](README.md).

## 1. Interpret an incident with LLMAgent

Does an automated receipt count as a response under the [fictional support agreement](service_credits/terms.txt)? This example disables Python execution so it works without Docker.

```python
from pathlib import Path
from gaia_agent import LLMAgent
from gaia_agent.benchmark.course import Task

terms = Path("examples/service_credits/terms.txt").read_text(encoding="utf-8")
task = Task("incident", f"""An unplanned P1 incident opened March 31 at 23:52 UTC.
An automated receipt arrived at 23:53. An engineer replied April 1 at 00:11.
Which month earns a credit, if any? Cite the relevant clauses.

{terms}""")

agent = LLMAgent(trace=True, allow_code=False)
result = agent(task)
print(result.answer, result.metadata["status"])
```

**March earns the credit.** Under clauses 1–3, the first human reply took 19 minutes, exceeding the 15-minute limit. The opening date determines the month.

## 2. Audit the month with CodeAgent

The [incident export](service_credits/incidents.csv) includes a duplicate, planned maintenance and replies exactly at the deadline. Pass the file by its evidence ID.

```python
from pathlib import Path
from gaia_agent import CodeAgent
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import EvidenceStore

folder = Path("examples/service_credits")
terms = (folder / "terms.txt").read_text(encoding="utf-8")
store = EvidenceStore()
log = store.put("incidents.csv", (folder / "incidents.csv").read_bytes())
task = Task("march-audit", f"""Audit the attached CSV for March 2026.
List qualifying incident IDs and calculate the credit in USD before and
after the monthly cap. Use Python and check every row.

{terms}""")

agent = CodeAgent(trace=True)
result = agent(task, store=store, file_id=log.id)
print(result.answer, result.metadata["status"])
```

Expect **USD 336 before the cap and USD 288 after it**. INC-102 and INC-112 qualify at 5% each, INC-105 and INC-110 at 2% each. Counting the duplicate twice would give the same capped total, so check the IDs too.

Each `Task` pairs an ID with a question. The returned `Prediction` separates the answer, source links and review status. `trace=True` prints progress. [Read a trace](../docs/architecture/glossary.md#names-inside-a-trace).

To supply both files instead, store the agreement too. Pass the ordered references in one call. The rest of the caller's store stays private.

```python
from gaia_agent.memory import ArtifactReference

agreement = store.put("terms.txt", terms)
inputs = [
    ArtifactReference(agreement.id, role="instructions", required=True),
    ArtifactReference(log.id, role="input", required=True),
]
monthly = Task("audit", "Apply the attached agreement to all March 2026 incidents. Report IDs and USD totals before and after the cap.")
# A separate live run, if wanted
# result = agent(monthly, store=store, attachments=inputs)
```

Both main agents also recognize a request such as “Answer the questions in the attached PDF” when the file is unambiguous. The agent can follow the assignment in that file. A search result remains evidence, and neither source can grant additional tool or file access. See [how task instructions are scoped](../docs/architecture/glossary.md#who-can-define-the-task).
