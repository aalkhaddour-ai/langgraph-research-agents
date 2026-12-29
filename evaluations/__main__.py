"""Run from the root with python -m evaluations. There is no live mode."""

import argparse
import json
import os
from pathlib import Path
import sys


def offline(event, args):
    if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo"}:
        raise RuntimeError("External connections are forbidden during offline evaluation.")
    if event == "open" and isinstance(args[0], (bytes, str)) and Path(os.fsdecode(args[0])).name == ".env":
        raise RuntimeError("Private configuration is forbidden during offline evaluation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("record", help="Run both agents and freeze each trace.")
    collect.add_argument("directory", type=Path)
    collect.add_argument("--seeds", nargs="+", type=int, default=[731, 1480])
    collect.add_argument("--repeats", type=int, default=2)
    collect.add_argument("--expect-runtime", help="Require a specific runtime source SHA-256.")
    score = commands.add_parser("score", help="Verify and score a frozen collection.")
    score.add_argument("directory", type=Path)
    score.add_argument("--compare", type=Path, help="Directory containing the frozen earlier run.")
    args = parser.parse_args()
    sys.addaudithook(offline)
    os.environ.update(PYTHON_DOTENV_DISABLED="1", GAIA_SPEND_LOG="off", LANGSMITH_TRACING="false",
                      LANGCHAIN_TRACING_V2="false")
    if args.command == "record":
        from .archive import record
        record(args.directory, args.seeds, args.repeats, args.expect_runtime)
        return 0
    from . import report
    result = report.summarize(report.score(args.directory))
    if args.compare:
        baseline = report.score(args.compare)
        result["comparison"] = report.changed_results(baseline, result)
        result["baseline"] = baseline["manifest"]["runtime"]
    text = report.markdown(result)
    print(text)
    stem = "comparison" if args.compare else "report"
    (args.directory / (stem + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    (args.directory / (stem + ".md")).write_text(text)
    if result["totals"].get("INVALID"):
        return 2
    return int(bool(result["failing_scenarios"] or result["unstable"]))


if __name__ == "__main__":
    sys.exit(main())
