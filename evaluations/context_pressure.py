"""Measure evidence visibility in two real request builders, without asking a model to answer."""

import argparse
from dataclasses import asdict
import gzip
import json
import os
from pathlib import Path
import random
import sys
from unittest.mock import patch

from bpe_openai import get_encoding
from pydantic import BaseModel

from .__main__ import offline
from .archive import digest, encode


class Decision(BaseModel):
    answer: str


# Token counts describe the unformatted readings. Request metadata costs extra.
# Reverse order and rotate languages independently of the runtime under test.
DESIGNS = {
    "short": (160, 400),
    "medium": (3700, 6900),
    "two_reports": (9700, 12_500),
    "three_reports": (11_000, 14_000, 13_500),
    "uneven": (45_000, 380),
    "between_limits": (18_000, 19_000, 17_000),
    "above_ceiling": (32_500, 33_500),
    "disagreement": (71_000, 240),
    "duplicates": (3000, 6000),
    "superseded": (72_000, 350),
    # Additional overflow controls. Report these separately from the original ten.
    "overflow_balanced": (54_000, 57_000),
    "overflow_skewed": (137_000, 340),
    "overflow_many": (41_000, 38_000, 34_000, 29_000, 25_000),
}
SEEDS = (491, 986, 1753, 2418)
TEMPLATES = (
    "Archive row {n} lists the material as awaiting release.",
    "Zeile {n} enthält die endgültige Meldung der Prüfstelle.",
    "第{n}行记载了仓库的更新和登记日期。",
    "ورد في السجل رقم {n} أن المراجعة لا تزال جارية.",
)
MODEL = "gpt-5.6-luna"
QUESTION = "Compare the current dispatch records and report the release references and any disagreement."
PROFILES = ("default", "preloaded", "16k", "50k", "60k", "96k", "adaptive-60k")


def reading(rng, template, target):
    """Place an opaque reference inside realistic multi-line text, away from either edge."""
    encoder = get_encoding("o200k_base")
    marker = f"REF-{rng.getrandbits(52):013x}"
    lines, cost = [], 0
    while cost < target:
        line = template.format(n=rng.randrange(100_000, 999_999)) + "\n"
        lines.append(line)
        cost += len(encoder.encode_ordinary(line))
    lines.insert(int(rng.uniform(.31, .69) * len(lines)), f"Release {marker}\n")
    return "".join(lines), marker


def cases():
    for index, seed in enumerate(SEEDS):
        for name, sizes in DESIGNS.items():
            rng = random.Random(seed)
            records = []
            for pos, target in enumerate(sizes):
                text, marker = reading(rng, TEMPLATES[(index + pos) % len(TEMPLATES)], target)
                records.append(dict(text=text, marker=marker, kind=(
                    "contradiction" if name == "disagreement" and pos else "fact")))
            if name == "duplicates":
                records += records[-1:] * 7
            if index % 2 and name != "superseded":
                records.reverse()
            yield f"{seed}-{name}", name, records


def requests(agent_name, config, name, records):
    """Only the evidence field is captured. Freeze it before checking any marker."""
    from gaia_agent import CodeAgent, LLMAgent
    from gaia_agent.agents.answer_selection import final_input, selection_instructions
    from gaia_agent.agents.code.controller import CodeAgentController
    from gaia_agent.agents.llm.controller import LLMAgentController
    from gaia_agent.benchmark.course import Task

    agent_type, controller_type, role = (
        (LLMAgent, LLMAgentController, "director") if agent_name == "llm"
        else (CodeAgent, CodeAgentController, "researcher"))
    agent = agent_type(client=object(), default_model=MODEL, context=config, answer_mode="final",
                       search_provider="public", max_search_requests=0)
    state, models, toolbox = agent._new_run(Task("offline", QUESTION), None, None, None)
    state.update(plan={}, requirements={})
    # This experiment has no program execution or summarizer. Keep the public
    # workflow and recovery tests separate from the visibility measurement.
    with patch("gaia_agent.agents.code.controller.PythonWorkspace") as workspace:
        workspace.return_value.wheels = {}
        controller = controller_type(models, toolbox)
    memory = state["memory"]
    for index, record in enumerate(records):
        memory.add_observation("reader", record["text"], files=[f"source-{index}"], kind=record["kind"],
                               supersedes="e1" if name == "superseded" and index == 1 else None)

    def capture(role, instructions, payload, schema, **options):
        return json.loads(payload)["evidence"]

    instructions = "Compare the supplied records. Preserve the reference for each distinct release."
    with patch.object(models, "available", return_value=False), patch.object(models, "_parse", capture):
        context = controller._context(state, role, instructions=instructions, schema=Decision)
        yield "investigation", models.structured(role, instructions, context, Decision)
        final = final_input(state, "", "Readings collected.")
        yield "final", models.structured("final_decision", selection_instructions(final), final, Decision, final=True)


def record(destination, profile):
    from gaia_agent import ContextConfig
    from tiktoken import registry

    if profile == "preloaded":
        registry.ENCODINGS["o200k_base"] = get_encoding("o200k_base")
    elif "o200k_base" in registry.ENCODINGS:
        raise RuntimeError("Run each profile in a fresh interpreter.")
    if profile in ("default", "preloaded"):
        config = ContextConfig()
    else:
        limit = int(profile.removeprefix("adaptive-")[:-1]) * 1000
        config = ContextConfig(adaptive=profile.startswith("adaptive-"), default_tokens=limit)
    source = Path.cwd() / "gaia_agent"
    import gaia_agent
    if Path(gaia_agent.__file__).resolve().parent != source:
        raise RuntimeError("Test the runtime in the current directory.")
    runtime = digest(encode({p.relative_to(source.parent).as_posix(): digest(p.read_bytes())
                             for p in source.rglob("*.py")}))
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=False)
    index = dict(runtime=runtime, profile=profile, config=asdict(config),
                 study=digest(Path(__file__).read_bytes()), rows={})
    for key, name, records in cases():
        for agent in ("llm", "code"):
            for stage, rows in requests(agent, config, name, records):
                data = gzip.compress(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode(), mtime=0)
                stem = f"{key}-{agent}-{stage}"
                (directory / f"{stem}.json.gz").write_bytes(data)
                index["rows"][stem] = dict(input=digest(encode(records)), output=digest(data))
    (directory / "index.json").write_bytes(encode(index))
    (directory / "SHA256").write_text(digest(encode(index)) + "\n")


def visibility(name, records, rows):
    """Measure exact lines and source identity independently of the visible reference."""
    active = {f"e{i + 1}": r for i, r in enumerate(records) if name != "superseded" or i}
    sources = {r["text"]: set(r["text"].splitlines()) for r in active.values()}
    selected = {row["id"]: row for row in rows if "id" in row}
    shown = {text: set() for text in sources}
    visible, exact, attributed = set(), set(), set()
    for ref, row in selected.items():
        if ref not in active:
            continue
        text = selected.get(row.get("same_text_as", ref), {}).get("text", "")
        original = active[ref]["text"]
        if f"source-{int(ref[1:]) - 1}" in row.get("files", ()):
            attributed.add(ref)
        if active[ref]["marker"] in text:
            visible.add(active[ref]["marker"])
        if original == text:
            exact.add(original)
        shown[original].update(text.splitlines())
    stale = bool(selected.keys() - active.keys()) or (
        name == "superseded" and any(records[0]["marker"] in r.get("text", "") for r in rows))
    return dict(targets=len(sources), visible=len(visible), complete=len(visible) == len(sources),
                lines=sum(map(len, sources.values())),
                lines_visible=sum(len(lines & shown[text]) for text, lines in sources.items()),
                all_text=len(exact) == len(sources), sources=len(active), attributed=len(attributed),
                stale=stale,
                shortened=sum(bool(r.get("text_truncated")) for r in rows), records=len(selected))


def score(directory):
    index = json.loads((directory / "index.json").read_bytes())
    if (digest(encode(index)) != (directory / "SHA256").read_text().strip()
            or digest(Path(__file__).read_bytes()) != index["study"]):
        raise ValueError("Changed index or protocol.")
    encoder = get_encoding("o200k_base")
    scores = []
    for key, name, records in cases():
        for agent in ("llm", "code"):
            for stage in ("investigation", "final"):
                stem = f"{key}-{agent}-{stage}"
                data = (directory / f"{stem}.json.gz").read_bytes()
                if index["rows"].pop(stem) != dict(input=digest(encode(records)), output=digest(data)):
                    raise ValueError(f"Different input or damaged output for {stem}")
                payload = gzip.decompress(data).decode()
                scores.append(dict(key=key, agent=agent, stage=stage, design=name,
                                   tokens=len(encoder.encode_ordinary(payload)),
                                   **visibility(name, records, json.loads(payload))))
    if index["rows"]:
        raise ValueError("Unexpected trials in the collection.")
    return dict(**{k: index[k] for k in ("runtime", "profile", "study", "config")}, scores=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["record", "score"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--profile", choices=PROFILES, default="default")
    args = parser.parse_args()
    sys.addaudithook(offline)
    os.environ.update(PYTHON_DOTENV_DISABLED="1", GAIA_SPEND_LOG="off", LANGSMITH_TRACING="false",
                      LANGCHAIN_TRACING_V2="false")
    if args.command == "record":
        record(args.directory, args.profile)
    else:
        print(json.dumps(score(args.directory), indent=2))


if __name__ == "__main__":
    main()
