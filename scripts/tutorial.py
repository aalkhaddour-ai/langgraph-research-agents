"""Build the private, offline reader for docs/tutorial.md with saved source previews.

Run 'python -m scripts.tutorial' from a full checkout with the review dependencies.
The linked Python, SVG and notebook files come from the same committed revision as the guide.
Never include edited notebooks, live credentials or local traces in the output.
"""

import base64
import html
import json
import re
import subprocess
from pathlib import Path

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

ROOT = Path(__file__).resolve().parents[1]
REVISION = "HEAD"
FORMAT = HtmlFormatter(nowrap=True, classprefix="py-", style="friendly")
LEXER = PythonLexer(stripnl=False, ensurenl=False)


def highlighting(source):
    """Style Python without changing leading spaces, tabs or blank lines."""
    # Pygments appends a newline even when the final line has no terminator.
    marked = highlight(source, LEXER, FORMAT)
    return marked if source.endswith("\n") else marked.removesuffix("\n")


def python_block(source):
    """Keep the text copyable. Line numbers and guides are CSS decorations."""
    lines = highlighting(source).splitlines(keepends=True)
    rows = []
    pairs = zip(source.splitlines(keepends=True), lines, strict=True)
    for number, (raw, styled) in enumerate(pairs, 1):
        expanded = raw.expandtabs(4)
        spaces = len(expanded) - len(expanded.lstrip(" "))
        body = styled.removesuffix("\n")
        end = "\n" if raw.endswith("\n") else ""
        rows.append(f'<span class="code-row" data-n="{number}" style="--indent:{spaces}ch">'
                    f'{body}</span>{end}')

    # Parsing bare highlighted spans first would collapse whitespace between
    # tokens. Parse inside <pre> from the start, including the empty rows.
    block = BeautifulSoup(
        '<section class="snippet"><div class="snippet-head">Python'
        '<button type="button" class="copy">Copy code</button></div>'
        '<pre class="highlight"><code class="language-python">'
        + "".join(rows) + "</code></pre></section>", "html.parser",
    )
    if block.code.get_text() != source:
        raise ValueError("The rendered Python differs from the original Markdown.")
    return block.section


def article(markdown):
    """Add reader navigation and check the final rendered text against every Python fence."""
    parser = MarkdownIt("commonmark", {"html": True}).enable("table")
    tokens = parser.parse(markdown)
    sources = [t.content for t in tokens if t.type == "fence" and t.info == "python"]
    doc = BeautifulSoup(parser.render(markdown), "html.parser")
    for code, source in zip(doc.select("pre code.language-python"), sources, strict=True):
        code.parent.replace_with(python_block(source))

    menu = []
    for heading in doc.select("h1,h2,h3,h4"):
        text = heading.get_text()
        anchor = re.sub(r"[^\w -]", "", text.lower()).replace(" ", "-")
        heading["id"] = anchor
        if heading.name == "h1":
            menu.append(f'<a href="#{anchor}"><i>↳</i><span>Start here</span></a>')
        if heading.name != "h2":
            continue
        index, _, title = text.partition(" ")
        if index.isdigit():
            if index == "01":
                menu.append('<div class="label">Lessons</div>')
            heading.string = title
            label = doc.new_tag("small")
            label.string = f"Lesson {index} / 16"
            heading.insert(0, label)
        else:
            title = text
            index = {"Source": "A", "Scripts": "B", "Test": "C"}.get(index, "↳")
            if index == "A":
                menu.append('<div class="label">Reference</div>')
        menu.append(f'<a href="#{anchor}"><i>{index}</i><span>{html.escape(title)}</span></a>')
    for table in doc.select("table"):
        table.wrap(doc.new_tag("div", attrs={"class": "table"}))
    for p in doc.select("p"):
        if p.get_text().startswith(("Checkpoint.", "Try it.", "Your turn.")):
            p["class"] = "callout"
    return doc, "".join(menu)


def notebook(content):
    """Render source only. Never copy execution results into the lesson preview."""
    sections = []
    for cell in json.loads(content)["cells"]:
        source = "".join(cell["source"])
        sections.append(highlighting(source) if cell["cell_type"] == "code" else html.escape(source))
    return "\n\n".join(sections)


def previews(doc):
    """Read only explicitly linked teaching materials from the frozen Git tree."""
    blobs = {}
    paths = set(subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", REVISION], cwd=ROOT, text=True,
    ).splitlines())
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as git:
        def read(name):
            if name not in paths or Path(name).suffix not in {".svg", ".py", ".ipynb"}:
                raise ValueError(f"Unknown tutorial asset {name}")
            git.stdin.write(f"{REVISION}:{name}\n".encode())
            git.stdin.flush()
            _, kind, size = git.stdout.readline().split()
            if kind != b"blob":
                raise ValueError("Expected a file")
            data = git.stdout.read(int(size))
            git.stdout.read(1)
            return data

        for image in doc.select("img[src]"):
            name = "docs/" + image["src"]
            image["src"] = "data:image/svg+xml;base64," + base64.b64encode(read(name)).decode()
            image["title"], image["tabindex"] = "Click to enlarge", "0"
        for link in doc.select("a[href]"):
            path, _, line = link["href"].partition("#")
            if not path:
                continue
            # The practice book accompanies this edition. Offer it as a file
            # instead of embedding a potentially edited working notebook.
            if path == "../examples/00_python.ipynb":
                link["download"] = "00_python.ipynb"
                continue
            if not path.endswith((".py", ".ipynb")):
                # The reader is under results/, one directory over from docs/.
                if "://" not in path and not path.startswith("../"):
                    link["href"] = "../docs/" + link["href"]
                link["target"], link["rel"] = "_blank", "noopener"
                continue
            name = (ROOT / "docs" / path).resolve().relative_to(ROOT).as_posix()
            if name not in blobs:
                raw = read(name).decode()
                blobs[name] = notebook(raw) if name.endswith(".ipynb") else highlighting(raw)
            link["data-file"], link["data-line"] = name, line.removeprefix("L") or "1"
            link["href"], link["title"] = "#source", name
    return json.dumps(blobs, ensure_ascii=False).replace("<", "\\u003c")


def main():
    """Write the local reader in results so relative documentation links still work."""
    doc, menu = article((ROOT / "docs/tutorial.md").read_text(encoding="utf-8"))
    files = previews(doc)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    page = (template.replace("@@STYLE@@", FORMAT.get_style_defs(".highlight"))
            .replace("@@MENU@@", menu).replace("@@DOC@@", str(doc)).replace("@@FILES@@", files))
    out = ROOT / "results/tutorial.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(page, encoding="utf-8")
    out.chmod(0o600)
    print(f"Built {out} with {len(doc.select('section.snippet'))} Python examples.")


if __name__ == "__main__":
    main()
