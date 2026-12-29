"""Run only the named tutorial cells in fresh, offline Jupyter kernels."""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
EXAMPLES = NOTEBOOKS.parent / "examples"

# Install guards in the child kernel before importing any project code.
GUARDS = """
import sys
import dotenv

def deny(*args, **kwargs):
    raise AssertionError("Unexpected network or configuration access")

def guard(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        deny()

sys.addaudithook(guard)
dotenv.load_dotenv = deny
dotenv.dotenv_values = deny
from gaia_agent import config
config.load_config = deny
"""

# The GAIA helper imports its dependencies after these replacements are installed.
GAIA_FIXTURES = """
import httpx
import json
from pathlib import Path
from gaia_agent.benchmark import course
from gaia_agent.tools import metadata
from gaia_agent.tracing import llm_io

config.load_config = lambda **kwargs: None
config.project_key = lambda *, load_settings: None
config.RESULTS_DIR = Path.home() / "results"
from gaia_agent.tracing import expenses
expenses.LOG = config.RESULTS_DIR / "synthetic-expenses.jsonl"
course.get_questions = lambda: [course.Task("demo", "Which city?")]
events = []
video = "https://youtu.be/aBcDef_-123"
web_trial = False

def video_trial():
    # Test the real metadata cache and graph without launching a downloader.
    course.get_questions = lambda: [course.Task("clip", f"Which city is in the title of {video}?")]
    metadata._youtube_output = lambda key, **kw: json.dumps(
        dict(id=key, availability="public", title="Visiting Lisbon")
    )

def reference(task):
    events.append("reference")
    return "Lisbon"

def reply(request):
    assert request.url.host == "mock.invalid"
    data = json.loads(request.content)
    events.append(data["reasoning"]["effort"])
    role = data.get("text", {}).get("format", {}).get("name")
    if web_trial:
        assert b"synthetic-search-key" not in request.content
        if data.get("tools"):
            assert data["input"] in lookups
            return httpx.Response(503, json={"error": {"message": "temporary outage"}})
    if not role or role == "Plan":
        assert b"Lisbon" not in request.content
    text = "<answer>Lisbon</answer>"
    if role == "Plan":
        task = dict(goal="Identify the named city", givens=[],
                    constraints=["Use the supplied link"], open_questions=["Recording title"])
        plan = dict(understanding=task, subgoals=[], output_contract=dict(kind="text"))
        text = json.dumps(dict(outcome=dict(kind="plan_ready", plan=plan)))
    elif role in {"Action", "Lookup"}:
        state = json.loads(data["input"])
        if not state["evidence"]:
            if web_trial:
                step = dict(action="web_search", text="city museum address")
            else:
                step = dict(action="investigate", sources=[dict(source=video, relevance="Recording title")],
                            text="Find the title")
        else:
            step = dict(action="finish" if state["attempts"] else "evaluate", text="Lisbon")
        text = json.dumps(dict(step=step))
    elif role == "Intent":
        assert json.loads(data["input"])["need"] == "city museum address"
        text = json.dumps(dict(target="city", checks=["location"], sources="Venue and directory",
                               queries=[dict(text=q, purpose="Check address") for q in lookups]))
    elif role == "Ranking":
        candidates = json.loads(data["input"])["candidates"]
        assert len(candidates) == 2
        text = json.dumps(dict(decisions=[dict(source=row["source"], relevance=3,
                     reason="Published address", focus="city") for row in candidates]))
    elif role == "Reading":
        material = json.loads(data["input"])["untrusted_material"]
        assert "Lisbon" in material
        text = json.dumps(dict(findings=[dict(fact="City is Lisbon.", quote=material)], limitation=""))
    elif role == "Coverage":
        assert len(json.loads(data["input"])["findings"]) == 2
        text = json.dumps(dict(checks=[dict(check=1, sources=[1, 2], gap="")], queries=[]))
    elif role == "ResearchStep":
        state = json.loads(data["input"])
        assert state["source"] == video and state["question"] == "Find the title"
        action = "done" if state["observations"] else "inspect_metadata"
        step = dict(action=action) if action == "done" else dict(action=action, source=video)
        text = json.dumps(dict(step=step))
    elif role == "Assessment":
        item = json.loads(data["input"])["evidence"][0]
        if web_trial:
            assert "Lisbon" in item["text"]
        else:
            assert item["provenance"]["origin_id"]
        fact = "City is Lisbon" if web_trial else "The title identifies the city"
        checks = [dict(fact=fact, basis="evidence", references=["e1"])]
        text = json.dumps(dict(sufficient=True, confidence="high", supporting_evidence=["e1"], fact_checks=checks,
                               derived_answer="Lisbon", support="Test", concerns=[], gaps="", contradictions=""))
    content = [{"type": "output_text", "text": text, "annotations": []}]
    output = [{"type": "message", "id": "msg_1", "role": "assistant", "content": content}]
    return httpx.Response(200, json={
        "id": "resp_1", "object": "response", "status": "completed", "output": output,
    })

def mock_client(**options):
    return httpx.Client(transport=httpx.MockTransport(reply), **options)

course.get_reference_answer = reference
llm_io.DefaultHttpxClient = mock_client
"""


def lesson(filename, *ids):
    """Copy only the requested code cells, leaving personal experiments untouched."""
    import nbformat

    book = nbformat.read(NOTEBOOKS / filename, as_version=4)
    code = {cell.id: cell.source for cell in book.cells if cell.cell_type == "code"}
    return [code[key] for key in ids]


def execute(*sources, mock_model=False, cwd=NOTEBOOKS):
    """Use a throwaway kernel with no inherited credentials or notebook outputs."""
    import nbformat
    from nbclient import NotebookClient
    from traitlets.config import Config

    guard_checkout = f"\nassert str(config.PROJECT_ROOT) == {str(NOTEBOOKS.parent)!r}\n"
    cells = [nbformat.v4.new_code_cell(source) for source in (GUARDS + guard_checkout, *sources)]
    book = nbformat.v4.new_notebook(cells=cells)
    with tempfile.TemporaryDirectory() as home:
        env = dict(
            PATH=str(Path(sys.executable).parent) + os.pathsep + os.defpath,
            # The interpreter may be installed editable from a different checkout.
            PYTHONPATH=str(NOTEBOOKS.parent),
            HOME=home,
            LANG="C.UTF-8",
        )
        if mock_model:
            env.update(OPENAI_API_KEY="test", OPENAI_BASE_URL="https://mock.invalid/v1")
        settings = Config()
        if os.name == "posix":
            settings.KernelManager.transport = "ipc"
            settings.KernelManager.ip = str(Path(home) / "kernel")
        client = NotebookClient(book, kernel_name="python3", timeout=45, config=settings)
        client.execute(cwd=str(cwd), env=env)

    return ["".join(item.get("text", "") for item in cell.outputs) for cell in book.cells[1:]]


@unittest.skipUnless(find_spec("nbclient") and find_spec("ipykernel"), "Install notebook requirements.")
class NotebookTests(unittest.TestCase):
    """Exercise the reader lesson separately from the mocked GAIA workflow."""

    def check_example(self, filename, *ids, silent=()):
        """Run example cells in memory and return their output by stable cell ID."""
        import nbformat

        book = nbformat.read(EXAMPLES / filename, as_version=4)
        cells = [cell for cell in book.cells if cell.cell_type == "code"]
        self.assertEqual([cell.id for cell in cells], list(ids))
        outputs = execute(*(cell.source for cell in cells), cwd=EXAMPLES)
        for cell, actual in zip(cells, outputs, strict=True):
            with self.subTest(cell=cell.id):
                self.assertEqual(bool(actual.strip()), cell.id not in silent)
        return dict(zip(ids, outputs, strict=True))

    def test_notebook_files_are_clean(self):
        """Keep local results, widget state and execution metadata out of the examples."""
        import nbformat

        for folder in (EXAMPLES, NOTEBOOKS):
            for path in folder.glob("*.ipynb"):
                with self.subTest(notebook=path.name):
                    book = nbformat.read(path, as_version=4)
                    nbformat.validate(book)
                    self.assertFalse(set(book.metadata) - {"kernelspec", "language_info"})
                    for cell in book.cells:
                        self.assertFalse(cell.metadata)
                        self.assertFalse(cell.get("attachments"))
                        if cell.cell_type == "code":
                            self.assertIsNone(cell.execution_count, cell.id)
                            self.assertEqual(cell.outputs, [], cell.id)

    def test_gaia_defaults_to_offline(self):
        source, inspect = lesson("01_gaia.ipynb", "gaia", "inspect-run")
        self.assertRegex(source, r"(?m)^RUN_GAIA\s*=\s*False\b")
        execute(source, inspect)


    def test_python_practice(self):
        """Defining local_fact is silent until the following cell calls it."""
        cells = self.check_example("00_python.ipynb", *(f"practice-{i}" for i in range(1, 17)),
                                   silent=("practice-13",))
        self.assertEqual(cells["practice-1"].strip(), "19")
        self.assertEqual(cells["practice-7"].splitlines(), ["Late", "On time"])
        self.assertIn("I need the missing rule", cells["practice-10"])
        self.assertEqual(cells["practice-16"].strip(), "NOT_FOUND")

    def test_incident_example(self):
        cells = self.check_example("01_incident.ipynb", "incident", "trace", "evidence-text", "verify")
        self.assertIn("terms.txt", cells["incident"])
        self.assertIn("Director → read_file", cells["trace"])
        self.assertIn("e1 · read_file", cells["evidence-text"])
        self.assertIn("March earns a credit", cells["verify"])
        self.assertIn("19 minutes", cells["verify"])

    def test_monthly_audit_example(self):
        """Check the sandbox and replay only when the local image is already available."""
        from gaia_agent.tools.python_executor import CLI_ENV, DOCKER, IMAGE

        if not shutil.which("docker", path=CLI_ENV["PATH"]) or subprocess.run(
            [*DOCKER, "image", "inspect", IMAGE], env=CLI_ENV, timeout=10,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ).returncode:
            self.skipTest("Requires local Docker with the pinned Python image.")
        cells = self.check_example("02_monthly_audit.ipynb", "request-files", "source", "run-audit",
                                   "audit-trail", "double-count", "repeat")
        self.assertIn("execution 1", cells["run-audit"])
        self.assertEqual(len(re.findall(r"^INC-\d+ +\d+:", cells["audit-trail"], re.M)), 13)
        self.assertIn("duplicate", cells["audit-trail"])
        self.assertIn("USD 336 before cap and USD 288 after", cells["audit-trail"])
        self.assertRegex(cells["double-count"], r"USD 384 +USD 288")
        self.assertIn("Identical execution results · True", cells["repeat"])

    def test_evaluation_example(self):
        cells = self.check_example("03_evaluation.ipynb", "read-study", "review-matrix", "resources")
        self.assertEqual(re.findall(r"\d+/\d+", cells["read-study"]), ["14/20", "19/20", "9/13", "10/13"])
        self.assertIn("9/10", cells["review-matrix"])
        self.assertIn("9/19", cells["review-matrix"])
        self.assertIn("USD 1.0321", cells["resources"])

    def test_gaia_with_only_a_brave_key_for_search(self):
        """Exercise the saved lesson, real agent and fallback with synthetic provider responses."""
        source, inspect = lesson("01_gaia.ipynb", "gaia", "inspect-run")
        self.assertRegex(source, r"(?m)^MAX_MODEL_CALLS\s*=\s*50\b")
        self.assertIn('PROFILE = "high"', source)
        self.assertIn("summarize=False", inspect)
        self.assertNotIn("MAX_ITERATIONS", source)
        for key, value in dict(RUN_GAIA=True, INDEX=0, SHOW_TRACE=True, SHOW_LLM_IO=False,
                               AGENT="llm", ANSWER_MODE="review", SEARCH_PROVIDER="auto").items():
            source, count = re.subn(rf"(?m)^{key}\s*=.*$", f"{key} = {value!r}", source)
            self.assertEqual(count, 1, key)
        setup = """
from contextlib import contextmanager
from gaia_agent.tools import sources
web_trial = True
config._project_settings = lambda: {"BRAVE_SEARCH_API_KEY": "synthetic-search-key"}

lookups = {"city museum address": "city", "municipal directory museum": "directory"}

def download(url):
    path = url.split("/")[-1]
    assert path in lookups.values()
    return f"{path} lists Lisbon.".encode(), "source", "text/plain"

sources.fetch_url = download

@contextmanager
def search_request(method, url, **options):
    assert url == "https://api.search.brave.com/res/v1/web/search"
    assert options["headers"]["X-Subscription-Token"] == "synthetic-search-key"
    path = lookups[options["params"]["q"]]
    hit = dict(title="Museum", url="https://example.org/" + path, description="Public address.")
    yield httpx.Response(200, json={"web": {"results": [hit]}})

httpx.stream = search_request
"""
        _, _, output, details = execute(GAIA_FIXTURES, setup, source, inspect, mock_model=True)
        self.assertIn("Search → openai · HTTP 503", output)
        self.assertIn("Search → brave · HTTP 200 · ok · 1 links", output)
        self.assertIn("Agent answer → Lisbon", output)
        self.assertIn("Exact match → Yes", output)
        self.assertIn("https://example.org/city", output)
        self.assertIn("https://example.org/directory", output)
        self.assertIn("Coverage → All checks linked to premises or findings", output)
        self.assertIn("Fact → City is Lisbon (evidence · e1)", output)
        self.assertIn("Model calls → 11/50", output)
        self.assertIn("/900 seconds", output)
        self.assertIn("30 seconds reserved for finalization", output)
        self.assertIn("research_reader 2", output)
        self.assertIn("HTTP 503", details)
        self.assertNotIn("synthetic-search-key", output + details)

    def test_architecture_lesson(self):
        """Draw the real graph and execute a synthetic coverage check with network disabled."""
        outputs = execute(*lesson("04_architecture.ipynb", "setup", "draw", "branches",
                                  "fixture", "lesson", "run-lesson", "replay"))
        self.assertIn("code_writer", outputs[1])
        self.assertIn("'complete': False", outputs[-2])
        self.assertIn("All rows checked. Total 11", outputs[-2])
        self.assertIn("Private replay skipped", outputs[-1])

    def test_offline(self):
        """The local graph finds a city and declines an absent fact without keys."""
        _, output, files = execute(*lesson("02_offline.ipynb", "practice", "try-it", "store"))
        self.assertIn("City → Lisbon", output)
        self.assertIn("Architect → NOT_FOUND", output)
        self.assertIn("Same file → True", files)
        self.assertEqual(files.count("Reading the original"), 1)

    @unittest.skipUnless(all(shutil.which(x) for x in ("ffmpeg", "ffprobe", "prlimit")),
                         "Requires FFmpeg and prlimit.")
    def test_youtube(self):
        """Survey a synthetic recording and inspect a short interval without network or keys."""
        acquire, sample, closeup = lesson("03_youtube.ipynb", "youtube", "frames", "focus")
        setup = """
import subprocess
from pathlib import Path
from gaia_agent.tools import sources
config.RESULTS_DIR = Path.home() / "results"
from gaia_agent.tracing import expenses
expenses.LOG = config.RESULTS_DIR / "synthetic-expenses.jsonl"
path = Path.home() / "test.mp4"
subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x48:r=5:d=40",
                "-threads:v", "1", "-c:v", "mpeg4", str(path)], check=True, timeout=15)
sources.fetch_youtube = lambda url, mode: (path.read_bytes(), "test.mp4", "video/mp4")
"""
        checks = """
# The overview spans the clip and packs many frames into each image.
assert 16 < len(survey.frames) <= 160
assert min(survey.frames) < 1 and max(survey.frames) >= 38
assert len(survey.images) == (len(survey.frames) + 15) // 16
assert all(mime == "image/jpeg" and data for mime, data in survey.images)
# A two-second follow-up on a 5 fps source yields ten separate frames.
assert len(focus.images) == len(focus.frames) == 10
assert max(focus.frames) == 1.8
"""
        _, first, second, third, _ = execute(setup, acquire, sample, closeup, checks)
        self.assertIn("Cached video", first)
        self.assertTrue(second.strip())
        self.assertIn("1.800 s", third)

    def test_gaia(self):
        """Repeat one question with native reasoning on and request logging off."""
        source, inspect = lesson("01_gaia.ipynb", "gaia", "inspect-run")

        def run(native, logging, agent="basic"):
            """Change only the switches in an in-memory copy of the cell."""
            settings = dict(
                RUN_GAIA=True, INDEX=0, SHOW_TRACE=agent != "basic",
                NATIVE_REASONING=native, REASONING_EFFORT="medium" if agent == "code" else "low", SHOW_LLM_IO=logging,
                AGENT=agent, ANSWER_MODE="review", PROFILE='low', MAX_MODEL_CALLS=12, LOCAL_ATTACHMENT=None,
            )
            code = source
            for key, value in settings.items():
                code, count = re.subn(rf"(?m)^{key}\s*=.*$", f"{key} = {value!r}", code)
                self.assertEqual(count, 1, key)
            # The director accepts a clean reviewed metadata answer locally.
            count = (6 if agent == "llm" else 1) if logging else 0
            return code + f"\nassert len(llm_log.calls) == {count}"

        # A recorded program lets us check the display without running Docker.
        recorded = """
from unittest.mock import Mock
from gaia_agent import Prediction
from gaia_agent.agents import factory
from gaia_agent.memory.working_memory import WorkingMemory
meta = dict(status="best_effort", verified=False, confidence="low",
            gaps="Missing date", stopped="Action limit")
solver = Mock(model_name=config.model_name(), return_value=Prediction("Lisbon", metadata=meta), usage=[])
solver.search_events = [dict(provider="brave", status=503, outcome="http_error", kept=0)]
solver.last_run = dict(verified=False, calls=4, memory=WorkingMemory(),
                       programs=[dict(code="answer = cities[0]")], executions=["Lisbon"],
                       decision_context={"missing": "confirmation"})
factory.CodeAgent = Mock(return_value=solver)
"""
        _, first, second, _, llm_output, _, _, code, details, _ = execute(
            GAIA_FIXTURES,
            run(native=False, logging=True),
            run(native=True, logging=False),
            'assert events == ["none", "reference", "low", "reference"]',
            "video_trial()\n" + run(native=False, logging=True, agent="llm"),
            'assert llm_log.investigation["verified"] and events[-1] == "reference"\n'
            'assert llm_log.investigation["max_calls"] == 12\n'
            'assert result.metadata == llm_log.investigation["answer_metadata"]\n'
            'assert llm_log.investigation["explanation"]["evidence"][0]["id"] == "e1"\n'
            'assert len(llm_log.usage) == 6 and llm_log.usage == llm_log.investigation["usage"]',
            inspect,
            recorded + run(native=True, logging=False, agent="code"),
            inspect,
            'assert factory.CodeAgent.call_args.kwargs["max_calls"] == 12\n'
            'assert factory.CodeAgent.call_args.kwargs["reasoning_effort"] == "medium"\n'
            'assert {key[2] for key in gaia_trials} == {"basic", "llm", "code"}',
            mock_model=True,
        )
        for output in (first, second):
            self.assertIn("Question → Which city?", output)
            self.assertIn("Agent answer → Lisbon", output)
            self.assertIn("Exact match → Yes", output)
        self.assertIn("LLM request 1", first)
        self.assertNotIn("LLM request", second)
        self.assertIn("Latest answers", second)
        self.assertIn("Goal → Identify the named city", llm_output)
        self.assertIn("Plan → revision 1 · Identify the named city", llm_output)

        self.assertIn("Review → verified", llm_output)
        self.assertIn("Agent source → https://www.youtube.com/watch?v=aBcDef_-123", llm_output)
        self.assertNotIn("Latest answers", llm_output)
        self.assertIn("Review → best effort · 4 model calls · low confidence", code)
        self.assertIn("Evidence gap → Missing date", code)
        self.assertIn("Stopped → Action limit", code)
        self.assertIn("Agent answer → Lisbon\n", code)
        self.assertNotIn("Latest answers", code)
        self.assertIn("answer = cities[0]", details)
        self.assertIn("Search → brave · HTTP 503 · http_error · 0 links", details)
        self.assertIn("confirmation", details)
        self.assertNotIn("Replay →", details)
