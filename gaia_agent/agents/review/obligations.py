"""Compose task requirements with additional checks imposed by the recorded work."""

from copy import deepcopy
from pydantic import Field, create_model

from ...tools.contracts import SourceMatch

from ..formatting import planned_answer
from ..planning import execution_plan, unresolved_sources
from ..planning.requirements import identifies_readings, missing_record_details
from .evidence import _calculation, _method_gap
from .snapshots import _execution_proof


def review_policy(snapshot: dict, plan: dict) -> dict:
    """Infer checks from the task and execution, including when a legacy flag is absent."""
    policy = execution_plan(dict(question=snapshot["question"], plan=plan,
                                 requirements=snapshot.get("requirements")))
    checks = snapshot.get("checks") or {}
    method = dict(policy.get("method") or {})
    if "ranking" in checks:
        method["ranked_search"] = True
    if "proof" in checks:
        method["proof_required"] = True
    if method:
        policy["method"] = method
    if "arithmetic" in checks and _calculation(snapshot, policy):
        policy["calculator"] = True
    for row in reversed(snapshot["evidence"]):
        data = row.get("provenance") or {}
        measurement = data.get("measurement") or {}
        if measurement and planned_answer(str(measurement.get("answer", "")), snapshot["question"], policy) == snapshot["candidate"]:
            policy["frame_task"] = measurement.get("brief")
            break
    return policy


def reviewer_input(snapshot: dict) -> dict:
    """Exclude receipts, execution verdicts and hidden or superseded evidence from the prompt."""
    if "available" not in snapshot:
        return snapshot
    hidden = {"available", "shown", "cited", "coverage", "audit", "bound_inputs", "non_evidence",
              "plan_revision", "contract_revision", "program_version"}
    result = deepcopy({key: value for key, value in snapshot.items() if key not in hidden})
    for row in result["evidence"]:
        proof = row["provenance"].get("computation")
        if proof:
            row["provenance"]["computation"] = {key: value for key, value in proof.items()
                                                   if key not in {"bound_inputs", "audit", "review", "version"}}
    return result


def semantic_schema(schema, checks):
    """Distinguish a property of the requested result from a written proof in the answer."""
    fields = {}
    if "named_sources" in checks:
        fields["source_matches"] = (list[SourceMatch], Field(description=(
            "Link every required source to a supporting reading. For each group in source_identifiers "
            "cite its record with a verbatim identity_quote. "
            "Omit missing sources. Search leads and unrelated pages cannot establish identity.")))
    if "arithmetic" in checks:
        # The provider's strict schema requires both fields. Old recordings omit them.
        fields["operands_verified"] = (bool, Field(default_factory=bool, description=(
            "Each signed operand, unit and occurrence agrees with the original givens or cited source. "
            "For a source total, independently check completeness and duplicates.")))
        fields["calculation_verified"] = (bool, Field(default_factory=bool, description=(
            "Independent recomputation from the original operands gives this exact answer.")))
    if "ranking" in checks:
        from .ranked import SearchChecks

        fields["ranking_setup"] = (SearchChecks, ...)
    if "guarantee" in checks:
        fields.update(property_established=(bool, Field(description=(
            "True only if the evidence establishes the requested property for all applicable cases. "
            "One counterexample or a merely favorable score prevents approval."))),
                      property_basis=(str, Field(description="Evidence covering all cases, or the decisive gap.")))
    if "proof" in checks:
        fields["submitted_proof"] = (str, Field(description=(
            "Verbatim proof or derivation in the candidate itself. Empty if missing or invalid.")))
    return create_model("Assessment", __base__=schema, **fields) if fields else schema


def _gap(assessment, reason, objection="method"):
    return assessment.model_copy(update=dict(sufficient=False, objection=objection,
        gaps=reason, next_check="Resolve this gap against the original request and evidence: " + reason))


def unmatched_sources(requirements, evidence, assessment):
    """One unrelated reading cannot be smuggled in alongside a valid citation."""
    names = requirements.get("named_sources", [])
    cited = set(assessment.get("supporting_evidence", ()))
    readings = {row["id"]: row for row in evidence if row["id"] in cited}
    missing = []
    for name in names:
        links = [(readings.get(link["evidence_id"], {}), link.get("identity_quote", ""))
                 for link in assessment.get("source_matches", ()) if link["source"] == name]
        if not identifies_readings(requirements, name, links):
            missing.append(name)
    return missing


def verify_obligations(assessment, snapshot: dict, policy: dict):
    """Check all applicable safeguards after any evaluator, including specialist audits."""
    if not assessment.sufficient:
        return assessment
    checks = snapshot.get("checks") or {}
    cited = assessment.supporting_evidence
    if not set(cited) <= set(snapshot.get("shown", [row["id"] for row in snapshot["evidence"]])):
        return _gap(assessment, "Cited material was outside the evaluator's view.", "attribution")
    if "sources" in checks:
        cited_snapshot = dict(snapshot, evidence=[row for row in snapshot["evidence"] if row["id"] in cited])
        missing = unresolved_sources(snapshot, snapshot=cited_snapshot)
        if missing:
            return _gap(assessment, "Required material lacks an inspected source: " + ", ".join(missing), "input")
        if "named_sources" in checks:
            verdict = assessment.model_dump()
            missing = unmatched_sources(snapshot["requirements"], snapshot["evidence"], verdict)
            if missing:
                links = [link for link in verdict.get("source_matches", ()) if link["evidence_id"] in cited]
                required = snapshot["requirements"]
                details = "".join(missing_record_details(required, source, cited_snapshot["evidence"], links)
                                  for source in missing if source in required.get("described_sources", ()))
                return _gap(assessment, details + "Required source identity not established: " + ", ".join(missing),
                            "input")
    if "program" in checks:
        proof = _execution_proof(snapshot)
        audit = proof.get("audit") or {}
        if not audit.get("approved") or audit.get("issues"):
            return _gap(assessment, "The computation was not approved against its actual inputs.")
        refs = proof.get("references", proof.get("inputs", []))
        bound = proof.get("bound_inputs") or {}
        if "observations" in bound:
            inputs = {row["id"]: row.get("revision", 1) for row in bound["observations"]
                      if not row.get("failed") and not row.get("guidance")}
            if any(ref not in inputs or inputs[ref] != snapshot["available"].get(ref) for ref in refs):
                return _gap(assessment, "The computation cites an absent or superseded input.", "attribution")
        if (snapshot.get("requirements") or {}).get("program") or policy.get("method"):
            reviewed = list(cited)
            if policy.get("selection_inputs"):
                reviewed += [row["id"] for row in snapshot["evidence"] if row["provenance"].get("computation")]
            issue = _method_gap(snapshot, reviewed, policy.get("evidence_need") or None,
                                snapshot["question"], snapshot["candidate"], policy)
            if issue:
                return _gap(assessment, issue)
    if "arithmetic" in checks and (assessment.grade is not None or
            {"operands_verified", "calculation_verified"} & assessment.model_fields_set):
        if not getattr(assessment, "operands_verified", False):
            return _gap(assessment, "The operands or their coverage do not match the given or cited data.", "input")
        if not getattr(assessment, "calculation_verified", False):
            return _gap(assessment, "Independent recomputation did not establish the proposed value.")
    if setup := getattr(assessment, "ranking_setup", None):
        if not (setup.state_matches and setup.actor_matches and setup.legal_choice and setup.scores_aligned):
            return _gap(assessment, "The comparison cannot establish the choice. " + setup.explanation, "comparison")
    if "guarantee" in checks:
        if not getattr(assessment, "property_established", False) or not getattr(assessment, "property_basis", "").strip():
            return _gap(assessment, getattr(assessment, "property_basis", "") or
                        "The evidence does not establish the guaranteed property across all applicable cases.")
    if "proof" in checks:
        proof = getattr(assessment, "submitted_proof", "").strip()
        if not proof or proof not in snapshot["candidate"]:
            return _gap(assessment, "The submitted answer omits a valid requested proof or derivation.")
    for row in snapshot["evidence"]:
        if row["id"] not in cited:
            continue
        if row.get("kind") == "contradiction" and not assessment.concerns:
            return _gap(assessment, "A cited contradiction remains unresolved.", "conflict")
        if (("selection" in checks or "arithmetic" in checks)
                and (row.get("text_truncated") or row.get("omitted_details")
                     or (row.get("partial") and row.get("coverage", {}).get("complete") is False))
                and not (snapshot.get("audit") or {}).get("approved")
                and len([item for item in snapshot["evidence"] if item["id"] in cited]) == 1):
            return _gap(assessment, "A partial source alone cannot establish complete coverage.", "coverage")
    return assessment
