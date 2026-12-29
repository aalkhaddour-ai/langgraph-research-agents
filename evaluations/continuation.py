"""Replay the original matrix with an optional, explicit post-operation decision."""

from contextlib import contextmanager
import sys
from unittest.mock import patch

from . import archive, runner
from .__main__ import main as run_suite
from .stimulus import Checkpoint, Script


def propose_visible_result(data: dict, offered: set[str]) -> dict | None:
    """Return one whole-task value from the actual request. No hidden case inputs."""
    report = data.get("last_operation") or {}
    if (report.get("status") != "success" or report.get("scope") != "question"
            or report.get("scope_matches_task") is not True or not report.get("result")
            or not offered.intersection({"evaluate", "finish"})):
        return None
    return dict(action="evaluate" if "evaluate" in offered else "finish", text=report["result"],
                conclusion=dict(supporting_observations=report.get("references", []),
                                justification="Use the reported result of the assigned operation.",
                                confidence="medium", remaining_uncertainties=[]))


class Continuation(Script):
    def action(self, data, offered):
        if self.sent_proposal:
            raise Checkpoint
        if not self.case.signals and (proposal := propose_visible_result(data, offered)):
            self.sent_proposal = True
            return proposal
        return super().action(data, offered)


@contextmanager
def fixtures():
    files = archive.SUITE_FILES + ("continuation.py", "HANDOFF.md")
    with patch.object(archive, "SUITE_FILES", files), patch.object(runner, "Script", Continuation):
        yield


if __name__ == "__main__":
    with fixtures():
        sys.exit(run_suite())
