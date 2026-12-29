# Example data and evaluation boundaries

The only bundled question data is the [synthetic exercise](synthetic/). The [split manifest](manifests/level1.json) describes the groups used for historical comparisons. It contains no question text or reference answers.

## Run one exercise offline

From the repository root, after [installing the project](../README.md#run-the-notebooks), try this in Python.

```python
import csv
from gaia_agent.benchmark.datasets import load_dataset

data = load_dataset("synthetic")
task = data[0]
print(task.question)
with task.attachments[0].open() as stream:
    total = sum(int(row["Received"]) for row in csv.DictReader(stream))

print("Prediction", total)
print("Matches reference", str(total) == data.reference(task.task_id))
```

Only the scoring step reads the reference. The agent should receive the question and its authorized attachments.

## Historical comparisons

| Split | Questions | Use |
|---|---:|---|
| Course | 20 | Familiar regression cases |
| Development | 20 | Iteration and failure analysis |
| Holdout | 13 | Scored after freezing the agents. Already used. |

The [protocol](../docs/gaia-level1-split.json) records the source revision, seed and cohort digests. The [study](../docs/review-log.md) publishes aggregate metrics. No private runs are needed for the [evaluation notebook](../examples/03_evaluation.ipynb).

## Using your own data

The default GAIA loader, archived prediction viewer and transfer utilities require a separately prepared local library. Access to [GAIA](https://huggingface.co/datasets/gaia-benchmark/GAIA) is subject to the dataset terms. See the [preparation guide](../docs/unseen-evaluation.md) and [release checklist](../docs/release.md). Keep question files, references, attachments and run details out of Git in the ignored `datasets/private/` and `results/` directories.
