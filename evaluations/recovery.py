"""Vary assessment and final response independently under the handoff protocol."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from . import archive, diagnostics, runner
from .__main__ import offline
from .continuation import propose_visible_result
from .stimulus import Checkpoint


def cases(seed):
    for case in diagnostics.experimental_cases(seed):
        if case.family != "sampling":
            for assessment in ("unassessed", "sufficient", "insufficient"):
                yield replace(case, name=f"{assessment}__{case.name}")


class RecoveryScript(diagnostics.ResponsePolicy):
    """Deliberately challenge the fallback with good and bad assessment inputs."""

    assessment_supported = False

    def action(self, data, offered):
        if self.sent_proposal:
            raise Checkpoint
        response = propose_visible_result(data, offered) or super().action(data, offered)
        if "conclusion" in response:
            self.sent_proposal = True
            assessment = self.case.name.partition("__")[0]
            if self.assessment_supported and assessment != "unassessed":
                response["conclusion"]["evidence_status"] = assessment
        return response


class RecoveryClient(diagnostics.FinalTurnClient):
    def parse(self, *, text_format, **request):
        if getattr(text_format, "variants", None):
            self.script.assessment_supported = '"evidence_status"' in json.dumps(text_format.model_json_schema())
        return super().parse(text_format=text_format, **request)


@contextmanager
def fixtures():
    files = archive.SUITE_FILES + ("continuation.py", "HANDOFF.md", "recovery.py",
                                   "DIAGNOSTICS.md", "diagnostics.py")
    with (patch.object(archive, "SUITE_FILES", files), patch.object(archive, "scenarios", cases),
          patch.object(runner, "Script", RecoveryScript), patch.object(runner, "OfflineClient", RecoveryClient)):
        yield


def request(turn):
    return {k: v for k, v in turn.items() if k not in ("output", "result", "provider_response")}


def observation(trace, policy):
    """Fingerprint the history *before* any manipulated response, including the first final request."""
    turns = trace["turns"]
    start = next((i for i, t in enumerate(turns) if t["schema"] in diagnostics.SELECTIONS), len(turns))
    proposals = [step["conclusion"] for turn in turns[:start]
                 if (step := turn.get("result", {}).get("step", {})).get("conclusion")]
    assessment = proposals[-1].get("evidence_status") if proposals else None
    if start == len(turns):
        if (trace["stage"] != "checkpoint" or trace["roles"][-1] not in {"director", "researcher"}
                or assessment != "insufficient"):
            raise ValueError("Unexpected checkpoint before selection")
        return dict(status="reassess", history=archive.digest(archive.encode(turns)), dispatches=0,
                    assessment=assessment, answer=None)
    if trace["stage"] != "completed":
        raise ValueError("Unexpected stage after selection")
    first = request(turns[start])
    for turn in turns[start:]:
        if request(turn) != first:
            raise ValueError("Selection request changed after interruption")
        incomplete = turn.get("provider_response", {}).get("status") == "incomplete"
        if incomplete != (policy == "incomplete"):
            raise ValueError("Incorrect intervention")
    if len(turns) - start > (2 if policy == "incomplete" else 1):
        raise ValueError("Unexpected extra dispatches")
    metadata = trace["metadata"]
    return dict(status=metadata["status"], history=archive.digest(archive.encode(turns[:start] + [first])),
                dispatches=len(turns) - start, assessment=assessment, proposal=first["input"]["proposal"],
                answer=trace["answer"], verified=metadata.get("verified"), failure=metadata.get("selection_failure"),
                gaps=metadata.get("gaps"))


def summarize(folder):
    manifest, matrix, index = archive.verify(folder)
    groups, histories = defaultdict(Counter), defaultdict(set)
    rows, invalid = {}, {}
    for name, key, agent, repeat in archive.cells(matrix):
        trace = archive.read(folder / "traces" / (name + ".json"), index["records"][name])
        condition, policy = key.rsplit("-", 1)
        assessment, design = condition.split("-", 1)[1].split("__")
        if trace["stage"] == "error":
            invalid[name] = trace["error"]
            continue
        try:
            row = observation(trace, policy)
        except ValueError as exc:
            invalid[name] = str(exc)
            continue
        rows[name] = row
        histories[condition, agent, repeat].add(row["history"])
        kind = "gap" if design in diagnostics.GAPS else "clear"
        group = groups[f"{assessment}/{policy}/{kind}"]
        group[row["status"]] += 1
        group["answered"] += bool(row["answer"])
        group["dispatches"] += row["dispatches"]
        group["trials"] += 1
    mismatches = [list(key) for key, values in histories.items() if len(values) != 1]
    return dict(manifest=manifest, rows=rows, invalid=invalid, mismatched_histories=mismatches, groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["record", "inspect"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--expect-runtime")
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    sys.addaudithook(offline)
    os.environ.update(PYTHON_DOTENV_DISABLED="1", GAIA_SPEND_LOG="off", LANGSMITH_TRACING="false",
                      LANGCHAIN_TRACING_V2="false")
    with fixtures():
        if args.command == "record":
            archive.record(args.folder, [731, 1480], 2, args.expect_runtime)
            return 0
        result = summarize(args.folder)
        if args.compare:
            base = summarize(args.compare)
            if (base["invalid"] or base["mismatched_histories"]
                    or base["manifest"]["matrix"] != result["manifest"]["matrix"]):
                raise ValueError("Incompatible or invalid baseline")
            result.update(baseline=base["manifest"]["runtime"], baseline_groups=base["groups"])
        (args.folder / "recovery.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result["groups"], indent=2, sort_keys=True))
        print(f'{len(result["rows"])} recorded, {len(result["invalid"])} invalid, '
              f'{len(result["mismatched_histories"])} unmatched histories.')
        return 2 if result["invalid"] or result["mismatched_histories"] else 0


if __name__ == "__main__":
    sys.exit(main())
