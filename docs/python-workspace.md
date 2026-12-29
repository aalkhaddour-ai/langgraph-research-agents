# Python workspace

Both `llm` and `code` use a disposable Python environment per question. Every
`run()` starts a fresh interpreter. Save intermediate data or helper modules
in the working directory to reuse them across steps. Installed libraries also
remain available until the workspace closes.

## What the model can request

The [capability registry](../gaia_agent/tools/capabilities.py) generates action-specific schemas for each role. The controller verifies availability again before dispatch. Planning can ask for missing context. Only an authorized operation reads a source. The `basic` agent uses web search and page retrieval.

| Purpose | Actions exposed to both agents |
|---|---|
| Verify online | `web_search`, `retrieve_webpage`, `read_wikipedia` |
| Manage evidence | `acquire_resource`, `list_artifacts`, `inspect_file`, `read_file`, `search_evidence`, `get_evidence` |
| Read documents and tables | `read_document` for text, PDF, DOCX and PPTX, `analyze_spreadsheet` for CSV, TSV and XLSX |
| Inspect media | `inspect_metadata`, `analyze_image`, `analyze_audio`, `analyze_video`, `read_captions`, `read_storyboard` |
| Diagnose a failed tool | `troubleshoot` with the failed observation ID |
| Prepare Python | `inspect_environment` with optional `modules` and `commands`, `install_packages` with `packages`, `reset_environment` |
| Run a reviewed calculation | `compute` with the objective in `text`. The code writer can declare dependencies in the program itself. |

The LLM director can also use `execute_python` for an immediate check.
It supplies Python in `text` and prints the result. A file ID in `source`
copies its bytes under the original basename. The value `question` provides
`question.txt`. Leave `package` null to work in the shared environment.
Legacy bundles, attached scripts run with empty code and delegated researcher
snippets use separate disposable sandboxes. The Code agent routes Python
through its code writer and program reviewer.

For example, the controller can check `modules=["PIL"]`, request
`packages=["Pillow"]`, then use `compute` to process an image. The workspace
also supports local subprocesses and file creation. Python process variables
last one step. Inspection shows Python version, free disk space, a bounded
file listing, installed pins and requested capability checks. A reset discards
scratch files and installations while retaining original evidence and replay
archives. Setup reports cannot substantiate an answer. Neither the answer
reviewer nor the final decision call can operate tools.

Office readers extract body text, slide text and tables. They skip speaker
notes and embedded images. XLSX extraction includes saved values and static
fill and font styles, including formatted empty cells. It does not evaluate
formulas or render conditional formatting. For other file-level work,
`compute` can open the attachment and files bound with `acquire_resource`.

## Set up local Docker

Install the [project dependencies](../README.md) and start a local Linux
Docker daemon accessible at `/var/run/docker.sock`. Pull the image once.

```sh
docker --host=unix:///var/run/docker.sock pull python:3.12.16-slim-bookworm
```

The workspace requires that exact image. If Docker is unavailable, execution
stops. The agent never runs generated Python directly on the host.

## Try two steps without a model

Run this in a notebook or Python session. The first step creates a tiny image.
The second reads it back and counts the bright pixels.

```python
from gaia_agent.tools.workspace import PythonWorkspace

create = """
from PIL import Image
image = Image.new("L", (2, 2))
image.putdata([0, 100, 150, 255])
image.save("sample.png")
"""
count = """
from PIL import Image
import numpy as np
pixels = np.asarray(Image.open("sample.png"))
print(np.count_nonzero(pixels >= 128))
"""

workspace = PythonWorkspace()
try:
    pins = workspace.install(["pillow", "numpy"])
    workspace.run(create)
    print(workspace.run(count))  # 2
finally:
    workspace.close()
```

## Discover commands and modules

`workspace.probe(commands=["sort"], modules=["json"])` reports paths and
module availability inside the offline container. A path or import spec
alone does not demonstrate a working solver. Check the execution result.

For an absent command, `workspace.install(["deb:jq"])` requests a package
from signed Debian Bookworm main using a separate downloader. The task
container extracts its binaries and libraries without root privileges
or maintainer scripts. Some packages need additional system setup and
remain unavailable. Use bare PyPI names for Python wheels in a separate
install call. Each registry can see the names requested from it.

## Evidence and program inputs

Create a run with `file_id` or ordered `attachments`. The evidence store authorizes the references, preserves their input roles and keeps derived artifacts linked to their parents. Repeated names require a unique ID to disambiguate them. The program can request missing evidence with `need`. The parent validates that request and may supply it before rerunning the same program. A new task or different input selection needs fresh bindings.

Working memory supports batch queries. Request specific records or a scope instead of assuming all history is present. The host can record a new operation with no finding, for example a failed download. The program’s `facts` are details it computed. Review checks them against the question and supporting inputs. See [the worked example](tutorial.md#11-run-and-replay-the-code).

## Replay offline

The Code agent retains replay data for its own executions. Replay uses frozen inputs, authorized files and dependencies for those steps. It cannot resolve a missing file by searching the current run or contacting a model.

`pins` includes the resolved dependency versions. The matching package archives
remain in memory after `close()`. Reuse them in the same session to run the
same programs in order. Passing a cache disables downloads, so missing package
sets raise an error. Recreate files and supply the same inputs on replay.

```python
replay = PythonWorkspace(wheels=workspace.wheels)
try:
    replay.install(pins)
    replay.run(create)
    print(replay.run(count))  # 2
finally:
    replay.close()
```

## Boundaries and limits

- A separate container downloads binary wheels from public PyPI. It receives
  package names and optional exact versions such as `numpy==2.3.1`. URLs,
  paths, pip flags and source builds are unsupported. Package requests are
  visible to PyPI. Check names carefully, since third-party libraries can run
  code and read any data you provide to the workspace.
- The task container runs as an unprivileged user with networking disabled,
  a read-only root filesystem and no host mounts. It receives only the code,
  archives and explicit input bytes. Keep secrets out of all three and treat
  printed output as untrusted.
- Each install allows up to 32 packages per source including dependencies and 96 MiB of
  downloads. The in-memory archive cache is limited to 128 MiB per question.
- Each run allows 65,536 characters of Python, 16 input files totaling 8 MiB,
  32,000 bytes of output and 15 seconds. A timeout or excess output resets
  the workspace and discards files and installed libraries.
- The task has one CPU and 768 MiB of memory, including temporary storage
  for files in `/work` and packages in `/site`. Always close it in `finally`.
