"""Use generated shapes and a mock reader. No live data or model credentials."""

import base64
import json
import tempfile
import unittest
from io import BytesIO
from unittest.mock import Mock

from PIL import Image

from gaia_agent.benchmark.integrity import SourceViolation
from gaia_agent.memory import EvidenceStore
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.visual_state import Layout, _centered_symbol, _grid, _repeated_backgrounds, read_state


class VisualStateTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.store = EvidenceStore(root)
        data = BytesIO()
        # Uneven dimensions exercise shared crop boundaries.
        image = Image.new("RGB", (77, 51), "white")
        image.paste("red", (0, 0, 26, 26))
        image.paste("blue", (51, 26, 77, 51))
        image.save(data, "PNG")
        self.file = self.store.put("sample.png", data.getvalue())
        self.models = Mock()
        self.models.available.return_value = True
        self.layout = Layout(full_grid=True, rows_top_to_bottom=["2", "1"],
                             columns_left_to_right=["C", "B", "A"],
                             facts=["Axes descend"], uncertainties=[])

    def read(self):
        return json.loads(read_state(self.store, self.file, self.models, "Extract color inputs."))

    def test_pixel_grid_enforces_axes_and_reuses_identical_crops(self):
        image = Image.new("RGB", (154, 64), "black")
        for r in range(3):
            for c in range(5):
                x, y = 2 + 30 * c, 2 + 20 * r
                color = "yellow" if (r + c) % 2 else "navy"
                image.paste(color, (x, y, x + 30, y + 20))
        data = BytesIO()
        image.save(data, "PNG")
        self.file = self.store.put("matrix.png", data.getvalue())

        def parse(role, instructions, payload, schema):
            if schema.__name__ == "GridAxes":
                self.assertNotIn("Extract color inputs", str(payload))
                axes = dict(rows_top_to_bottom=["Y", "X", "W"],
                            columns_left_to_right=list("54321"), uncertainties=[])
                with self.assertRaises(ValueError):
                    schema.model_validate(dict(axes, rows_top_to_bottom=["X", "W"]))
                return schema.model_validate(axes)
            self.assertEqual(list(schema.model_fields), ["cell1", "cell2"])
            return schema(cell1="dark", cell2="bright")

        self.models._parse.side_effect = parse
        result = self.read()
        self.assertEqual(result["columns_left_to_right"], list("54321"))
        row = ["dark", "bright", "dark", "bright", "dark"]
        self.assertEqual(result["cells"], [row, row[1:] + ["bright"], row])

    def test_repeated_fills_and_symbols_are_distinct_from_a_plain_color_table(self):
        white = Image.new("RGB", (50, 50), "white")
        blue = Image.new("RGB", (50, 50), "blue")
        self.assertFalse(_repeated_backgrounds([white, blue, blue, white]))
        icon = white.copy()
        icon.paste("red", (15, 11, 35, 40))
        self.assertTrue(_repeated_backgrounds([white, blue, blue, icon]))
        # No independent observation of a blank white tile.
        self.assertFalse(_repeated_backgrounds([blue, icon, icon, blue]))

    def test_corner_annotations_do_not_replace_centered_icons(self):
        tile = Image.new("RGB", (50, 50), "white")
        tile.paste("black", (1, 2, 4, 9))
        self.assertIsNone(_centered_symbol(tile))
        tile.paste("red", (15, 11, 35, 40))
        icon = _centered_symbol(tile)
        self.assertEqual(icon.size, (50, 29))
        self.assertEqual(icon.getpixel((25, 10)), (255, 0, 0))

    def icon_reader(self, *rounds):
        """Two colors of the same symbol, one repeated on the second row."""
        image = Image.new("RGB", (120, 80), "white")
        for x, y, color in [(0, 0, "red"), (80, 0, "blue"), (40, 40, "blue")]:
            image.paste(color, (x + 10, y + 10, x + 30, y + 30))
        data = BytesIO()
        image.save(data, "PNG")
        self.file = self.store.put("symbols.png", data.getvalue())
        seen = []

        def parse(role, instructions, payload, schema):
            if schema is Layout:
                return self.layout.model_copy(update={"centered_symbols": True})
            if len(seen) < 2:
                self.assertNotIn("square", str(payload))
            samples = []
            for block in payload[0]["content"][2::2]:
                data = base64.b64decode(block["image_url"].split(",")[1])
                with Image.open(BytesIO(data)) as tile:
                    pixel = tile.getpixel((tile.width // 2, tile.height // 2))
                    samples.append((tile.size, pixel))
            answers = rounds[len(seen)]
            seen.append(samples)
            return schema.model_validate(dict(zip(schema.model_fields, answers, strict=True)))

        self.models._parse.side_effect = parse
        return seen

    def test_blind_second_view_reverses_order_and_resolves_only_disagreements(self):
        seen = self.icon_reader(["red square", "red square"], ["blue square", "RED   square"],
                                ["blue square"])
        result = self.read()
        red, blue = (255, 0, 0), (0, 0, 255)
        self.assertEqual([[color for size, color in view] for view in seen], [[red, blue], [blue, red], [blue]])
        self.assertEqual(len({view[0][0] for view in seen}), 3)
        self.assertEqual(result["cells"], [["red square", None, "blue square"], [None, "blue square", None]])
        self.assertEqual(result["visual_check"]["rechecked"], 1)
        third = self.models._parse.call_args.args[2]
        material = json.loads(third[0]["content"][0]["text"])["untrusted_material"]
        self.assertEqual(json.loads(material), {"cell1": ["blue square", "red square"]})

    def test_agreement_skips_third_view(self):
        seen = self.icon_reader(["red square", "blue square"], ["blue square", "red square"])
        self.assertEqual(self.read()["visual_check"]["rechecked"], 0)
        self.assertEqual(len(seen), 2)

    def test_empty_needs_two_explicit_nulls(self):
        for first, second in [(None, None), ("red", None)]:
            seen = self.icon_reader([first, "blue square"], ["blue square", second], [None])
            self.assertIsNone(self.read()["cells"][0][0])
            self.assertEqual(len(seen), 2 if first is None else 3)

    def test_unresolved_or_missing_votes_never_become_solver_inputs(self):
        for first, second, third in [("?", "?", "?"), (None, "?", "red"), ("red", "green", "blue")]:
            self.icon_reader([first, "blue square"], ["blue square", second], [third])
            with self.assertRaises(ToolFailure) as error:
                self.read()
            self.assertEqual(error.exception.code, "ambiguous_input")

    def test_validation_retains_solver_budget_and_screens_second_read(self):
        seen = self.icon_reader(["red square", "blue square"], ["red square", "red square"])
        self.models.available.side_effect = [True, True, False]
        with self.assertRaisesRegex(ToolFailure, "budget"):
            self.read()
        self.assertEqual(len(seen), 2)
        self.models.available.side_effect = None
        self.icon_reader(["red square", "blue square"], ["benchmark answer keys", "red square"])
        with self.assertRaises(SourceViolation):
            self.read()

    def test_uneven_divisions_do_not_force_a_grid(self):
        image = Image.new("RGB", (100, 100), "white")
        for x in (10, 55, 75):
            image.paste("black", (x, 0, x + 1, image.height))
        for y in (25, 50, 75):
            image.paste("black", (0, y, image.width, y + 1))
        data = BytesIO()
        image.save(data, "PNG")
        self.assertIsNone(_grid(data.getvalue()))

    def test_bind_each_cell_by_key_and_retain_coordinate_order(self):
        def parse(role, instructions, payload, schema):
            self.assertEqual(role, "analyze_image")
            if schema is Layout:
                return self.layout
            blocks = payload[0]["content"]
            self.assertNotIn("Axes descend", str(payload))
            seen = {}
            for label, crop in zip(blocks[1::2], blocks[2::2], strict=True):
                data = base64.b64decode(crop["image_url"].split(",")[1])
                with Image.open(BytesIO(data)) as tile:
                    pixel = tile.getpixel((0, 0))
                    self.assertEqual(tile.getpixel((tile.width - 1, tile.height - 1)), pixel)
                    seen[label["text"]] = {(255, 0, 0): "red", (0, 0, 255): "blue"}.get(pixel[:3])
            self.assertEqual(len(seen), 6)
            # A missing crop is not the same as an explicitly empty cell.
            with self.assertRaises(ValueError):
                schema.model_validate(dict(list(seen.items())[:-1]))
            return schema.model_validate(dict(reversed(seen.items())))

        self.models._parse.side_effect = parse
        result = self.read()
        self.assertEqual(result["cells"], [["red", None, None], [None, None, "blue"]])
        self.assertEqual(result["rows_top_to_bottom"], ["2", "1"])
        self.assertEqual(result["columns_left_to_right"], ["C", "B", "A"])
        self.assertEqual(self.models._parse.call_count, 2)

    def test_non_grid_inventory_needs_only_one_pass(self):
        self.models._parse.return_value = Layout(full_grid=False, rows_top_to_bottom=[],
                                                 columns_left_to_right=[], facts=["a red arrow"],
                                                 uncertainties=["unclear scale"])
        self.assertEqual(self.read(), dict(facts=["a red arrow"], uncertainties=["unclear scale"]))
        self.models._parse.assert_called_once()

    def test_partial_or_ambiguous_grid_cannot_supply_a_full_transcription(self):
        for labels in ([], ["x", "x"], [" "], list(map(str, range(55)))):
            self.models._parse.return_value = self.layout.model_copy(update={"columns_left_to_right": labels})
            with self.assertRaises(ValueError):
                self.read()
        self.models.available.return_value = False
        self.models._parse.return_value = self.layout
        with self.assertRaises(ValueError):
            self.read()
        self.assertEqual(self.models._parse.call_count, 5)

    def test_screen_both_layout_and_cells_before_retention(self):
        blocked = "benchmark answer keys"
        self.models._parse.return_value = self.layout.model_copy(update={"facts": [blocked]})
        with self.assertRaises(SourceViolation):
            self.read()
        self.models._parse.side_effect = [self.layout, Mock(model_dump_json=lambda: blocked)]
        with self.assertRaises(SourceViolation):
            self.read()
