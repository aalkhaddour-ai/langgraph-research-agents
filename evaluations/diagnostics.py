"""One-factor follow-ups. Run separately from the predeclared workflow score."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from . import archive, runner
from .__main__ import offline
from .scenarios import Case, scenarios
from .stimulus import Script

RATE = 8
LENGTH = 6 * RATE
GAPS = ("obscured_measure_final", "before_measure_final", "after_last_measure_final", "unspecified")
CLEAR = ("on_measure_final", "zero")
SELECTIONS = ("Selection", "InterpretationSelection", "SynthesisSelection")


@lru_cache(maxsize=24)
def clip(signals: str, target: str, contrast: str) -> bytes:
    """Encode two distinguishable hues, then independently check every decoded frame."""
    palette = dict(blue=(0, 30, 255), red=(155, 0, 0) if contrast == "similar" else (230, 35, 20))
    background = "red" if target == "blue" else "blue"
    expected = [target if signal == "+" else background for signal in signals]
    source = b"".join(bytes(palette[color]) * (160 * 90) for color in expected)
    with TemporaryDirectory() as folder:
        path = Path(folder, "display.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "160x90",
                        "-r", str(RATE), "-i", "pipe:0", "-an", "-threads", "1", "-c:v", "mpeg4",
                        "-g", "1", "-pix_fmt", "yuv420p", str(path)], input=source, timeout=15, check=True)
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-pix_fmt", "rgb24",
                                       "-s", "1x1", "-f", "rawvideo", "-"], timeout=15)
        observed = ["blue" if blue > red else "red" for red, blue in zip(raw[::3], raw[2::3])]
        if len(raw) != 3 * len(signals) or observed != expected:
            raise ValueError("Encoded sequence disagrees with the source.")
        return path.read_bytes()


def experimental_cases(seed: int):
    for case in scenarios(seed):
        if case.name in GAPS + CLEAR:
            for policy in (("keep", "missing", "incomplete") if case.name in GAPS else ("keep", "incomplete")):
                yield replace(case, name=f"{case.name}-{policy}")
    target, start = ("blue", 11) if seed % 2 else ("red", 33)
    question = (f"The display shows one color at a time. Did it ever show {target} during "
                "the recording, even briefly? Answer yes or no.")
    for contrast in ("similar", "different"):
        for duration, width in (("flash", 1), ("sustained", RATE), ("absent", 0)):
            if not width and contrast == "different":
                continue
            signals = "-" * start + "+" * width + "-" * (LENGTH - start - width)
            files = (("display.mp4", clip(signals, target, contrast)),)
            for rate in ("auto", "dense"):
                yield Case(f"{duration}_{contrast}-{rate}", "sampling", question, "yes_no", "measure",
                           files, signals=signals, metric="any", target=target)


class ResponsePolicy(Script):
    def action(self, data, offered):
        response = super().action(data, offered)
        if self.case.family == "sampling":
            response["video"]["fps"] = RATE if self.case.name.endswith("-dense") else None
        return response

    def select(self, data):
        if self.case.family == "sampling":
            return super().select(data)
        if self.case.name.endswith("-missing"):
            return dict(decision="unresolved", answer="", limitation="missing", reference="", quote="",
                        basis="An obscured reading could change the result." if self.case.signals
                        else "Only a draft value was supplied. The signed value is missing.")
        return dict(decision="keep", answer=data["proposal"], basis="Retain the proposal.",
                    limitation="none", reference="", quote="")


class FinalTurnClient(runner.OfflineClient):
    """Simulate an actual incomplete provider envelope through the normal response parser."""

    def parse(self, *, text_format, **request):
        reply = super().parse(text_format=text_format, **request)
        if self.script.case.name.endswith("-incomplete") and text_format.__name__ in SELECTIONS:
            result = dict(status="incomplete", output=[], incomplete_details=dict(reason="max_output_tokens"))
            self.trace[-1].pop("result")
            self.trace[-1].update(output=[], provider_response=result)
            reply.http_response = httpx.Response(200, json=result)
        return reply


@contextmanager
def diagnostic_fixtures():
    """Only override evaluation fixtures. Include both extension files in the archive identity."""
    files = archive.SUITE_FILES + ("DIAGNOSTICS.md", "diagnostics.py")
    with (patch.object(archive, "SUITE_FILES", files), patch.object(archive, "scenarios", experimental_cases),
          patch.object(runner, "Script", ResponsePolicy), patch.object(runner, "OfflineClient", FinalTurnClient)):
        yield


def sampled(case, trace):
    """Check selected times against the generated clip and the reader's actual replies."""
    seen, missed_labels = [], []
    for turn in trace["turns"]:
        if turn["schema"] != "FrameBatch":
            continue
        times = [float(re.search(r" at ([0-9.]+)s", b["text"])[1]) for b in turn["input"][0]["content"]
                 if b.get("text", "").startswith("Position ")]
        for row in turn["result"]["rows"]:
            index = round(times[row["position"] - 1] * RATE)
            if (case.target in row["labels"]) != (case.signals[index] == "+"):
                missed_labels.append(index)
            seen.append(index)
    if not seen or len(seen) != len(set(seen)):
        raise ValueError("No targets or duplicate targets in this one-pass trial.")
    target_indices = {index for index, value in enumerate(case.signals) if value == "+"}
    return dict(inspected=seen, visible=sorted(target_indices.intersection(seen)),
                present=bool(target_indices), classification_errors=missed_labels,
                proposal=trace["turns"][-1]["input"].get("proposal"),
                destination=trace["roles"][-1])


def summarize(folder):
    manifest, matrix, index = archive.verify(folder)
    rows, invalid = {}, {}
    same_context = defaultdict(set)
    per_group = defaultdict(Counter)
    for name, key, agent, repeat in archive.cells(matrix):
        case = archive.restore_case(matrix["conditions"][key])
        trace = archive.read(folder / "traces" / (name + ".json"), index["records"][name])
        if trace["stage"] == "error":
            invalid[name] = trace["error"]
            continue
        condition, policy = key.rsplit("-", 1)
        if case.family == "sampling":
            row = sampled(case, trace)
            kind = "positive" if row["present"] else "negative"
            group = per_group[f"{policy}_{kind}"]
            group["seen"] += bool(row["visible"])
            group["omitted"] += row["present"] and not row["visible"]
            group["label_errors"] += len(row["classification_errors"])
            group["negative_proposal"] += str(row["proposal"]).lower() == "no"
            group["dense_incomplete"] += policy == "dense" and len(row["inspected"]) != LENGTH
        else:
            final = trace["turns"][-1]
            if trace["stage"] != "completed" or final["schema"] not in SELECTIONS:
                invalid[name] = "Unexpected outcome before selection"
                continue
            history = [*trace["turns"][:-1], {k: v for k, v in final.items()
                                             if k not in ("output", "result", "provider_response")}]
            fingerprint = archive.digest(archive.encode(history))
            same_context[condition, agent, repeat].add(fingerprint)
            row = dict(history=fingerprint, proposal=final["input"]["proposal"], answer=trace["answer"],
                       status=trace["metadata"].get("status"), gaps=trace["metadata"].get("gaps"))
            kind = "gap" if condition.split("-", 1)[1] in GAPS else "clear"
            group = per_group[f"{policy}_{kind}"]
            group["answered"] += bool(row["answer"])
            group["unresolved"] += row["status"] == "unresolved"
        rows[name] = row
        group["trials"] += 1
    mismatches = [list(k) for k, fingerprints in same_context.items() if len(fingerprints) != 1]
    result = dict(manifest=manifest, rows=rows, invalid=invalid, mismatched_histories=mismatches,
                  groups=per_group)
    (folder / "diagnostics.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(per_group, indent=2, sort_keys=True))
    print(f"{len(rows)} recorded, {len(invalid)} invalid and {len(mismatches)} unmatched histories.")
    return 2 if invalid or mismatches else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["record", "inspect"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--expect-runtime")
    args = parser.parse_args()
    sys.addaudithook(offline)
    os.environ.update(PYTHON_DOTENV_DISABLED="1", GAIA_SPEND_LOG="off", LANGSMITH_TRACING="false",
                      LANGCHAIN_TRACING_V2="false")
    with diagnostic_fixtures():
        if args.command == "record":
            archive.record(args.folder, [731, 1480], 2, args.expect_runtime)
            return 0
        return summarize(args.folder)


if __name__ == "__main__":
    sys.exit(main())
