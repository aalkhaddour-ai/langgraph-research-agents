# Notebook guide

[Install Jupyter](../README.md#run-the-notebooks) and run the cells in order. All notebooks start with empty outputs. Use the same Python environment for the project and the Jupyter kernel.

| Notebook | What you can do | Requirements |
|---|---|---|
| [Offline practice](02_offline.ipynb) | Extract a known fact and see how a missing fact is handled. | No network or key |
| [Architecture](04_architecture.ipynb) | Inspect both agents and follow a synthetic file through a graph. | Graphviz for diagrams. Private replay stays off. |
| [Video frames](03_youtube.ipynb) | Sample a public recording and examine a shorter interval. | Internet and local media tools. No model calls. |
| [One GAIA question](01_gaia.ipynb) | Run one question, inspect evidence and compare the result. | Live use is optional and can incur charges. |

## Run a live question

1. Copy [the blank settings template](../.env.example) to a local `.env` if you do not already have one. Supply your own model key and an available model. Only set a search key if your provider requires one.
2. Open the GAIA notebook. Set `INDEX` to a zero-based question number, choose `AGENT` and check your request limits. For Python execution, prepare the [Docker workspace](../docs/python-workspace.md#set-up-local-docker).
3. Set `RUN_GAIA = True` only when ready to use live services. Restart the kernel and run all cells. This checks an answer locally and makes no leaderboard submission.
4. Keep your results private. Reset the live switch and clear outputs before sharing a copy.

For a guided introduction, try [the 16 lessons](../lessons/README.md) and the [support agreement examples](../examples/README.md).
