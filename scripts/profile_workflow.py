"""Measure request payloads from a fixed set of offline LangGraph scenarios.

Run from the project root using the notebook environment. The tests script the
model replies and mock the sandbox and network. Count bytes sent to the mock
Responses API, including instructions and schemas. These are not billed tokens.
"""

import json
import os
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import httpx

# Keep the scenario list stable across commits, even when adding more tests.
CASES = {
    "test_llm_agent.LLMAgentTests": (
        "self_contained_problem_is_interpreted_before_any_lookup",
        "only_director_replans_and_reviewer_has_no_prior_context",
        "copied_false_claim_and_conflicting_primary_source",
        "repeated_guess_can_recover_with_a_focused_search",
        "delegated_researcher_changes_method_after_failure",
        "blocked_media_and_repeated_replans_do_not_repeat_work",
        "video_duration_needs_only_metadata",
        "forced_choice_can_revisit_an_earlier_candidate",
    ),
    "test_code_agent.CodeAgentTests": (
        "computation_is_reviewed_and_inspectable",
        "first_lookup_reaches_research_code_writer_and_python",
        "assessment_is_blind_to_previous_attempts",
        "spreadsheet_totals_use_a_reviewed_program",
        "successful_request_resumes_the_same_program",
        "failed_request_triggers_revision_without_refetching",
        "short_budget_prevents_an_unreviewable_program_before_dispatch",
        "replanning_can_switch_to_computation",
    ),
}


def offline(event, args):
    """Fail closed if any fixture attempts a live request or private file access."""
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("Profiling must stay offline.")
    if event == "open" and isinstance(args[0], (bytes, str)) and os.path.basename(os.fsdecode(args[0])) == ".env":
        raise RuntimeError("Profiling cannot read local credentials.")


def main():
    sys.addaudithook(offline)
    root = Path.cwd()
    sys.path[:0] = [str(root), str(root / "tests")]
    os.environ["GAIA_SPEND_LOG"] = "off"
    original = httpx.MockTransport.handle_request
    totals = Counter()

    def measure(transport, request):
        if request.url.path.endswith("/responses"):
            body = json.loads(request.content)
            payload = body["input"]
            if not isinstance(payload, str):
                payload = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            totals.update(calls=1, context_bytes=len(payload.encode()),
                          instruction_bytes=len(body["instructions"].encode()), request_bytes=len(request.content))
        return original(transport, request)

    for label, cases in CASES.items():
        totals.clear()
        names = [f"{label}.test_{case}" for case in cases]
        with patch.object(httpx.MockTransport, "handle_request", measure):
            result = unittest.TextTestRunner(verbosity=0).run(unittest.defaultTestLoader.loadTestsFromNames(names))
        if not result.wasSuccessful() or result.skipped or not totals:
            raise SystemExit("Comparison incomplete.")
        print(json.dumps(dict(suite=label, cases=len(cases), **totals)))


if __name__ == "__main__":
    main()
