"""Check the code a beginner sees and copies from the tutorial."""

import ast
import re
import unittest
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

READER_AVAILABLE = all(find_spec(name) for name in ("markdown_it", "pygments", "bs4"))
TUTORIAL = Path(__file__).resolve().parents[1] / "docs" / "tutorial.md"


class TutorialSourceTests(unittest.TestCase):
    def test_python_examples_import_current_project_names(self):
        """Check names in the copyable examples without running their instructions."""
        source = TUTORIAL.read_text(encoding="utf-8")
        examples = re.findall(r"^```python\n(.*?)^```", source, re.MULTILINE | re.DOTALL)
        self.assertTrue(examples)
        for number, example in enumerate(examples, 1):
            with self.subTest(example=number):
                for node in ast.walk(ast.parse(example)):
                    if not isinstance(node, ast.ImportFrom) or not node.module:
                        continue
                    if node.module.split(".")[0] not in {"gaia_agent", "examples"}:
                        continue
                    module = import_module(node.module)
                    for item in node.names:
                        self.assertTrue(hasattr(module, item.name), f"{node.module}.{item.name}")

    def test_named_python_links_point_to_their_definitions(self):
        """A renamed module or shifted method should fail here before the reader is built."""
        source = TUTORIAL.read_text(encoding="utf-8")
        links = re.findall(r"\[`([\w.]+)`\]\(([^)#]+\.py)#L(\d+)\)", source)
        self.assertTrue(links)
        definitions = {}
        for label, relative_path, line in links:
            with self.subTest(label=label, path=relative_path, line=line):
                if relative_path not in definitions:
                    path = TUTORIAL.parent / relative_path
                    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                    definitions[relative_path] = {
                        node.lineno: node.name for node in ast.walk(module)
                        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                    }
                self.assertEqual(definitions[relative_path].get(int(line)), label.split(".")[-1])


@unittest.skipUnless(READER_AVAILABLE, "Install requirements-review.txt for the HTML reader")
class TutorialReaderTests(unittest.TestCase):
    def test_notebook_preview_excludes_results_and_metadata(self):
        import json
        from scripts.tutorial import notebook

        cell = dict(cell_type="code", source=["print(7)"], metadata={"note": "local-note"},
                    outputs=[{"text": ["local-output"]}])
        preview = notebook(json.dumps(dict(cells=[cell])))
        self.assertIn("print", preview)
        self.assertNotIn("local-note", preview)
        self.assertNotIn("local-output", preview)

    def test_copy_preserves_whitespace_and_escapes(self):
        """Check browser-facing text after serialization, including the last line."""
        from bs4 import BeautifulSoup
        from scripts.tutorial import python_block

        sample = (
            'def local_fact(rows):\n'
            '    for row in rows:\n'
            '        if row == "<P1 & P2>":\n'
            '            return row\n'
            '\n'
            '    return "NOT_FOUND"\n'
            '\n'
            'print(local_fact([]))'
        )
        for source in (sample, sample + "\n", "if True:\n\tprint(1)\n"):
            with self.subTest(final_line=source.splitlines(keepends=True)[-1]):
                parsed = BeautifulSoup(str(python_block(source)), "html.parser")
                self.assertEqual(source, parsed.code.get_text())
                self.assertEqual(source.splitlines(), [
                    row.get_text() for row in parsed.select("code .code-row")
                ])

    def test_every_example_survives_rendering(self):
        """Compare with the literal Markdown, independently of the HTML parser."""
        from bs4 import BeautifulSoup
        from scripts.tutorial import article

        source = TUTORIAL.read_text(encoding="utf-8")
        examples = re.findall(r"^```python\n(.*?)^```$", source, re.MULTILINE | re.DOTALL)
        self.assertTrue(examples)
        document, menu = article(source)
        page = BeautifulSoup(menu + str(document), "html.parser")
        cells = page.select("pre code.language-python")
        self.assertEqual(len(examples), len(cells))
        for index, (expected, cell) in enumerate(zip(examples, cells, strict=True), 1):
            with self.subTest(example=index):
                self.assertEqual(expected, cell.get_text())
                compile(cell.get_text(), f"tutorial example {index}", "exec")

        for link in page.select('a[href^="#"]'):
            self.assertIsNotNone(page.find(id=link["href"][1:]), link["href"])
