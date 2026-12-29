"""Real sandbox search and coordinate checks on a small route selection task."""

import base64
import json
import tempfile
import unittest
from io import BytesIO
from unittest.mock import Mock

from PIL import Image

from gaia_agent.agents.code.capabilities import bind_grid, reconcile_grid, solver_inputs
from gaia_agent.agents.code.execution import Recording
from gaia_agent.agents.code.state import GridProgram, StateReader
from gaia_agent.agents.review import GridSetup, assess_ranked
from gaia_agent.memory import EvidenceStore
from gaia_agent.memory.working_memory import WorkingMemory
from gaia_agent.tools.workspace import PythonWorkspace

# Each starting row is a path. Travel left to right in coordinate order,
# collecting a point for each reward and losing a point for each hazard.
GRID = dict(rows_top_to_bottom=["2", "1"], columns_left_to_right=["D", "C", "B", "A"],
            centered_symbols=True, cells=[[None, "hazard", None, "hazard"],
                                          ["reward", None, "reward", None]])
PROGRAM = """
def build_state(cells):
    return {(y, x): label for (x, y), label in cells.items()}

def solve_state(state):
    comparisons = []
    for steps in (2, 3, 4):
        scores = []
        for start in sorted({y for y, _ in state}):
            score = sum({None: 0, "reward": 1, "hazard": -1}[state.get((start, x))]
                        for x in "ABCD"[:steps])
            scores.append((score, start))
        (best, row), (second, _) = sorted(scores, reverse=True)
        comparisons.append(dict(budget=steps, choice=row, score=best, runner_up=second))
    return row, dict(result=row, checks=dict(score_basis="net rewards", comparisons=comparisons))
"""
DECODER = "def read_state(state): return {(x, y): v for (y, x), v in state.items()}"


class GridSearchTests(unittest.TestCase):
    def setUp(self):
        self.memory = WorkingMemory()
        self.workspace = PythonWorkspace()
        self.addCleanup(self.workspace.close)
        self.store = EvidenceStore(self.enterContext(tempfile.TemporaryDirectory()))
        image = Image.new("RGB", (160, 80), "white")
        image.paste("red", (120, 0, 160, 40))
        source = BytesIO()
        image.save(source, "PNG")
        file = self.store.put("sample.png", source.getvalue(), mime="image/png")
        self.memory.add("analyze_image", json.dumps(GRID), files=[file.id])

    def execute(self, decoder=DECODER):
        program = GridProgram(objective="Rank paths", packages=[], code=PROGRAM, state_type="dict")
        body = bind_grid(program, "e1", StateReader(code=decoder))
        inputs = json.dumps(dict(observations=self.memory.transcript())).encode()
        return Recording(self.workspace.wheels).run(self.workspace, body.code, {"inputs.json": inputs}, [])

    def test_scored_search_reverses_both_axes_before_verification(self):
        result = self.execute()
        self.assertEqual(result.answer, "1")
        self.assertEqual(result.facts["state_cells"][0], ["A", "2", "hazard"])
        plan = dict(method=dict(ranked_search=True), evidence_need="content")
        model = Mock()
        model.structured.return_value = GridSetup(actor_matches=True, legal_choice=True,
            scores_aligned=True, explanation="Net reward favors the selected route.")
        for delegated in (True, False):
            with self.subTest(delegated=delegated):
                snapshot = dict(question="Which route maximizes rewards?", candidate=result.answer,
                                evidence=self.memory.transcript())
                if delegated:
                    proof = dict(answer=result.answer, code=PROGRAM, inputs=result.evidence, facts=result.facts)
                    snapshot["evidence"].append(dict(id="e2", text=result.answer, provenance=dict(computation=proof)))
                else:
                    snapshot.update(code=PROGRAM, facts=result.facts, references=result.evidence)
                self.assertTrue(assess_ranked(model, snapshot, None, plan).sufficient)
                _, _, payload, schema = model.structured.call_args.args
                self.assertIs(schema, GridSetup)
                grid = json.loads(payload["evidence"][0]["text"])
                self.assertTrue(grid["native_readback_matches"])
                self.assertNotIn("cells", grid)
                self.assertEqual(grid["column_row_symbol"], result.facts["state_cells"])
                self.assertEqual(json.loads(snapshot["evidence"][0]["text"]), GRID)
                model.reset_mock()
                result.facts["state_cells"][0][0] = "D"
                self.assertFalse(assess_ranked(model, snapshot, None, plan).sufficient)
                model.structured.assert_not_called()
                result.facts["state_cells"][0][0] = "A"

    def test_single_mapping_error_rechecks_only_the_disputed_tile(self):
        result = self.execute(DECODER[:-1] + " if (x,y) != ('A','2')}")
        self.assertEqual(result.facts["disputed_cell"], ["A", "2"])
        self.assertFalse(result.answer)
        models = Mock()

        def read_tile(_, instructions, payload, schema):
            blocks = [b for b in payload[0]["content"] if b["type"] == "input_image"]
            self.assertEqual(len(blocks), 1)
            raw = base64.b64decode(blocks[0]["image_url"].split(",")[1])
            with Image.open(BytesIO(raw)) as tile:
                self.assertEqual(tile.size, (40, 40))
                self.assertEqual(tile.getpixel((20, 20)), (255, 0, 0))
            return schema(cell1="hazard")

        models._parse.side_effect = read_tile
        toolbox = Mock(models=models, store=self.store)
        check = reconcile_grid(toolbox, self.memory, "e1", result)
        self.assertIn("Confirmed", check.problem)
        self.assertFalse(check.answer)
        self.assertEqual(solver_inputs(self.memory.view()), "e2")
        reconcile_grid(toolbox, self.memory, "e2", result)
        models._parse.assert_called_once()
