"""Build compact decision inputs while preserving the original evidence for audit."""

from ..config import resolve_model_name, response_limits
from ..tracing.roles import require_current_role
from .citations import prompt_provenance
from .records import Observation, OperationResult, audited_subgoal
from .summaries import ContextPage, excerpt, extract_ranges
from .tokens import counting_method, token_count


class EvidenceRows(list):
    """Keep page accounting with its rows across copies, outside serialized model input."""

    def __init__(self, rows=(), allocation: dict | None = None):
        super().__init__(rows)
        self.allocation = allocation


def _compact_record(row):
    """Retain the finding, its uncertainty, attribution and lookup handles."""
    keys = {"scope", "whole_file", "provisional", "origin_id", "content_id", "requested_page",
            "task_instruction_source", "extracted_text", "reader_generated", "excerpt_of",
            "character_offset", "frame_selection", "result_support"}
    details = {key: value for key, value in row["provenance"].items() if key in keys}
    compact = dict(row, provenance=details, omitted_details=True)
    compact.pop("matching_titles", None)
    return compact


def _retrievable_details(row):
    details = row["provenance"]
    return bool(row.get("frame_lookup") or details.get("result_support") or details.get("excerpt_of"))


def _fair_share(available: int, pending_sizes) -> int:
    """Split space with competing readings. Short ones return their unused share."""
    sizes = sorted(pending_sizes)
    remaining = available - len(sizes)  # separators
    count = len(sizes) + 1
    for size in sizes:
        if size >= remaining // count:
            break
        remaining -= size
        count -= 1
    return max(0, remaining // count)


def _shareable(row):
    """Only share verbatim, complete text that both decision formats can reference."""
    return (len(row.get("text", "")) > 48 and not row.get("error")
            and not any(row.get(k) for k in ("partial", "failed", "guidance")))


def _reference(row, source_id):
    return dict({key: value for key, value in row.items() if key != "text"}, same_text_as=source_id)


def _share_text(row, seen):
    """Use the first complete source on this page as a reference for later copies."""
    if _shareable(row):
        source = seen.setdefault(row["text"], row["id"])
        if source != row["id"]:
            return _reference(row, source)
    return row


class _Projection:
    """One request's authorized rows, raw artifact reads and token measurements."""

    def __init__(self, model, transform, *, decision, share_text):
        self.model = model
        self.transform = transform
        self.decision = decision
        self.share_text = share_text
        self._texts = {}
        self._rows = {}
        self._sizes = {}
        self._demand = {}
        self._seen = {}

    def row(self, item):
        if item.id not in self._rows:
            ref = item.raw_result_id
            if ref and ref not in self._texts:
                self._texts[ref] = item.text
            row = ContextBuilder.row(item, text=self._texts.get(ref))
            self._rows[item.id] = self.transform(row) if self.transform else row
        return self._rows[item.id]

    def size(self, item):
        if item.id not in self._sizes:
            self._sizes[item.id] = token_count(self.row(item), self.model)
        return self._sizes[item.id]

    def demand(self, item):
        """Estimate primary content before allocating space to retrievable attachments."""
        if item.id not in self._demand:
            original = row = self.row(item)
            if self.decision and _retrievable_details(row):
                row = _compact_record(row)
            if self.share_text:
                row = _share_text(row, self._seen)
            self._demand[item.id] = self.size(item) if row is original else token_count(row, self.model)
        return self._demand[item.id]


def plan_for_step(plan: dict | None) -> dict | None:
    """Keep the plan and its constraints without replaying a tool request each turn."""
    if not plan or not plan.get("first_lookup"):
        return plan
    step = plan["first_lookup"]
    # The first action is dispatched from the original plan. A long query,
    # including a possible copy of the full task, is no longer an instruction.
    lookup = {k: step[k] for k in ("action", "source", "as_of") if step.get(k)}
    return dict(plan, first_lookup=lookup)


def findings(rows: list[dict]) -> list[dict]:
    """Keep distinct facts, source identity and recall handles in chronological order.

    Video findings describe their coverage inline. Preserve pass metadata if
    the text was clipped. Full frame details stay available for review.
    """
    seen, result = {}, []
    for row in rows:
        item = {key: value for key, value in row.items() if value}
        if row["provenance"]:
            details = prompt_provenance(row).copy()
            details.pop("frames", None)
            details.pop("identification", None)
            if proof := details.pop("computation", None):
                details.update(computed=proof["answer"], facts=proof["facts"])
            if calculation := details.pop("measurement", None):
                details["computed"] = calculation["answer"]
            if not row["partial"]:
                details.pop("video_passes", None)
            item["provenance"] = details
        text = row["text"]
        if row.get("error", {}).get("message") == text:
            item.pop("text", None)
        elif text and not row["partial"] and not row["failed"] and not row.get("guidance"):
            # Apply references only to complete, identical findings in this prompt.
            reference = seen.setdefault(text, row["id"])
            if reference != row["id"]:
                item.pop("text")
                item["same_text_as"] = reference
        result.append(item)
    return result


def _table(value):
    """Encode repeated record keys once. Never infer columns from irregular rows."""
    if isinstance(value, dict):
        return {key: _table(item) for key, item in value.items()}
    if not isinstance(value, list):
        return value
    if len(value) >= 5 and isinstance(value[0], dict) and value[0]:
        keys = list(value[0])
        if all(isinstance(row, dict) and list(row) == keys for row in value):
            return {"columns": keys, "values": [[_table(v) for v in row.values()] for row in value]}
    return [_table(item) for item in value]


def review_input(context: dict) -> dict:
    """Lossless evidence projection for review and the final tool-free request.

    Only the serialized prompt uses tables. Python, the notebook and deterministic
    checks retain the original records. Keep each source's attribution, even for
    verbatim copies. Never merge partial excerpts, failed tools or advice.
    """
    rows = context.get("evidence")
    if not rows:
        return context
    seen, packed = {}, []
    sources = {row["id"]: prompt_provenance(row) for row in rows}
    for row in rows:
        item = row.copy()
        details = sources[row["id"]]
        if "measurement" in details:
            # A second reviewer must not inherit the earlier verdict on the code.
            proof = {k: v for k, v in details["measurement"].items() if k not in ("review", "attempts")}
            details = dict(details, measurement=proof)
        if "code" in context:
            packed.append(dict(item, provenance=details))
            continue
        parent = details.get("excerpt_of")
        # A recalled passage gets its own text and offset. Reference the parent
        # proof only if it is in this request and every inherited field matches.
        if row.get("tool") == "get_evidence" and parent in sources and details == dict(
                sources[parent], excerpt_of=parent, character_offset=details.get("character_offset")):
            item["provenance"] = dict(excerpt_of=parent, character_offset=details["character_offset"],
                                      same_provenance_as=parent)
            if "scope" in details:
                item["provenance"]["scope"] = details["scope"]
        elif details:
            item["provenance"] = _table(details)
        packed.append(_share_text(item, seen))
    return dict(context, evidence=packed)


def verdicts(attempts: list[dict]) -> list[dict]:
    """Preserve each candidate and its blockers. Only the latest needs full commentary."""
    history = []
    for index, attempt in enumerate(attempts):
        review = attempt["assessment"]
        if review:
            older = index < len(attempts) - 1
            omit = {"concerns", "support"} if older and (review["gaps"] or review["contradictions"]) else set()
            review = {k: v for k, v in review.items() if k not in omit and (v or v is False)}
        history.append(dict(candidate=attempt["candidate"], assessment=review, step=attempt["step"]))
    return history


class ContextBuilder:
    """Project just the authorized records relevant to one role and assignment."""

    def __init__(self, memory, config, models):
        self.memory = memory
        self.config = config
        self.models = models
        self._ranges: dict[tuple[str, str, str], list[tuple[int, int]]] = {}

    @staticmethod
    def row(item, *, text=None) -> dict:
        """Preserve provenance and exact IDs while keeping technical diagnostics private."""
        provenance = item.provenance
        if measurement := provenance.get("measurement"):
            proof = {k: v for k, v in measurement.items() if k != "attempts"}
            if review := proof.get("review"):
                proof["review"] = dict(approved=bool(review.get("approved") and not review.get("issues")))
            provenance = dict(provenance, measurement=proof)
        result = dict(id=item.id, tool=item.tool, files=item.files, urls=item.urls,
                      provenance=provenance, text=item.text if text is None else text, failed=item.failed,
                      partial=item.tool == "get_evidence" or item.coverage.get("complete") is False
                      or (item.tool == "read_file" and not provenance.get("whole_file")))
        if isinstance(item, Observation):
            result.update(revision=item.revision, event_ids=item.event_ids)
            if item.kind != "fact":
                result["kind"] = item.kind
            if item.inactive_reason:
                result["inactive_reason"] = item.inactive_reason
            if item.subgoal_id:
                result["subgoal_id"] = item.subgoal_id
        else:
            result.update(event_id=item.event_id, status=item.status)
        if item.raw_result_id:
            result["raw_result_id"] = item.raw_result_id
        if item.error:
            result["error"] = item.error
        if item.guidance:
            result["guidance"] = True
        if item.coverage:
            result["coverage"] = item.coverage
        if item.uncertainty:
            result["uncertainty"] = item.uncertainty
        if item.tool == "analyze_video" and (provenance.get("frames") or any(
                view.get("samples") or view.get("unread_images") for view in provenance.get("video_passes", []))):
            result["frame_lookup"] = dict(action="get_evidence", source=f"{item.id}/frames")
        return result

    def _select(self, role, *, ids=None, evidence_only=False, subgoal_id=None, source=None):
        independent = role in {"answer_evaluator", "program_reviewer"}
        evidence_only = evidence_only or independent or role == "code_writer"
        records = self.memory.get_observations(ids, subgoal_id=subgoal_id, source=source,
                                               evidence_only=evidence_only)
        if role in {"code_writer", "delegated_researcher"}:
            records = [item for item in records if item.provenance.get("scope") != "computation"
                       or (role == "code_writer" and ids is not None
                           and audited_subgoal(item.provenance, item.subgoal_id))]
        if evidence_only:
            return records
        active = {item.id for item in records}
        resolved = {ref for event in self.memory.events for ref in event.resolves}
        selected = set(ids) if ids is not None else None
        for item in self.memory.entries:
            if not isinstance(item, OperationResult) or item.event_id in resolved:
                continue
            if selected is not None and item.id not in selected:
                continue
            if role == "delegated_researcher" and (item.guidance or item.candidate):
                continue
            if role == "final_decision" and (item.guidance or item.provenance.get("scope") == "catalog"):
                continue
            event = self.memory.events[int(item.event_id[1:]) - 1]
            if subgoal_id is not None and event.subgoal_id != subgoal_id:
                continue
            if source and source not in (*event.input_refs, *event.artifact_ids, *item.urls):
                continue
            active.add(item.id)
        return [item for item in self.memory.entries if item.id in active]

    def _model(self, role: str) -> str:
        overrides = getattr(self.models, "overrides", {})
        default = getattr(self.models, "default", "")
        if isinstance(overrides, dict):
            model = resolve_model_name(role, overrides, default)
            return model if isinstance(model, str) else ""
        return ""

    def _output_tokens(self, role: str) -> int:
        """Leave room for the largest dispatch, including a truncation retry."""
        options = getattr(self.models, "role_options", None)
        if not isinstance(options, dict):
            return self.config.output_tokens
        settings = options.get(role, {})
        _, maximum = response_limits(settings, final=role == "final_decision")
        return maximum if "max_output_tokens" in settings else max(maximum, self.config.output_tokens)

    def _shorten(self, row, role, model, remaining, summarize):
        """Project an oversized record with retrieval instructions, never changing storage."""
        text = row["text"]
        short = dict(row, text="")
        if (token_count(short, model) >= remaining or row.get("frame_lookup")
                or row["provenance"].get("result_support")):
            short = _compact_record(short)
            # Keep the complete finding and original coverage when only its attachments were bulky.
            support = short["provenance"].get("result_support")
            if support and token_count(dict(short, text=text), model) > remaining:
                # Degrade to a compact index before dropping examples entirely.
                examples = support.get("examples", [])
                index = [dict(value=example["value"], uncertain=example["uncertain"],
                              reference=example["reference"]["frame_id"]) for example in examples
                         if "frame_id" in example.get("reference", {})]
                reduced = {k: v for k, v in support.items() if k not in ("examples", "task", "passes")}
                if index:
                    reduced["example_ids"] = index
                short["provenance"]["result_support"] = dict(reduced, examples_omitted=True)
                if token_count(dict(short, text=text), model) > remaining:
                    short["provenance"]["result_support"].pop("example_ids", None)
                if token_count(dict(short, text=text), model) > remaining:
                    # Preserve the finding, uncertainty and lookup before aggregate statistics.
                    short["provenance"]["result_support"] = {
                        key: reduced[key] for key in ("result", "uncertain_rows", "observations") if key in reduced
                    }
                if token_count(dict(short, text=text), model) > remaining:
                    del short["provenance"]["result_support"]
            if token_count(dict(short, text=text), model) <= remaining:
                return dict(short, text=text)
        short.pop("matching_titles", None)
        short.update(partial=True, text_truncated=True)
        if not (row.get("status") or row.get("kind") in {"hypothesis", "gap"}):
            short["continuation"] = dict(action="get_evidence", source=row["id"], offset=0)
        overhead = token_count(short, model)
        if overhead >= remaining:
            return None
        ranges = []
        if (summarize and row.get("raw_result_id") and "continuation" in short
                and role in {"planner", "researcher", "delegated_researcher", "director", "final_decision"}):
            producer = self._model("summarizer")
            key = row["raw_result_id"], producer, self.memory.question
            # Reuse the same source spans during final selection. Never spend the
            # protected final call on a new summary or share selections with review.
            if role != "final_decision" and key not in self._ranges:
                # Increasing a model's window must not turn a short excerpt request
                # into an unrestricted second copy of the complete investigation.
                available = min(self.config.capacity(producer) - self._output_tokens("summarizer"),
                                self.config.role_tokens.get("summarizer", self.config.default_tokens))
                self._ranges[key] = extract_ranges(self.models, self.memory.question, text,
                                                   capacity=available, model=producer)
            ranges = self._ranges.get(key, [])
        # A fixed number of characters per token wastes space on some sources
        # and overflows on others. Scale by measured density, then check the
        # exact serialized row. The selected passages may be shorter by design.
        upper = len(text)
        room = remaining - overhead
        if ranges:
            # A selected quotation may be less token-dense than the source.
            # Try all selected spans before clipping the last one.
            upper = size = sum(end - start for start, end in ranges) + 3 * (len(ranges) - 1)
        else:
            density_cost = max(1, token_count(dict(short, text=text), model) - overhead)
            size = min(upper, max(1, upper * room // density_cost))
        best, lower = None, 1
        while lower <= upper:
            passage = excerpt(text, self.memory.question, ranges, size)
            used = token_count(dict(short, text=passage), model)
            if used <= remaining:
                best = passage or best
                if size == upper or (passage and used >= remaining * .98):
                    break
                lower = size + 1
            else:
                upper = size - 1
            size = (lower + upper) // 2
        return dict(short, text=best) if best else None

    def evidence_budget(self, role: str, *, model=None, instructions="", schema=None, attachments=None,
                        other_inputs=None, expected_output=None, reserve=None) -> int:
        """Return the evidence allowance left after any separately supplied evidence."""
        model = model or self._model(role)
        require_current_role(role)
        schema = schema.model_json_schema() if hasattr(schema, "model_json_schema") else schema
        attachments = (attachments if attachments is not None else
                       [row for group in self.memory.store.inputs_by_id.values() for row in group])
        # Count each field once. Instructions are text, while the input and
        # schema are separate JSON documents. Keep room for the evidence key.
        supplied = dict(other_inputs) if isinstance(other_inputs, dict) else {}
        if other_inputs and not isinstance(other_inputs, dict):
            supplied["input"] = other_inputs
        if self.memory.question:
            supplied.setdefault("question", self.memory.question)
        if attachments:
            supplied.setdefault("attachments", attachments)
        supplied.setdefault("observations" if role in {"code_writer", "delegated_researcher"} else "evidence", [])
        overhead = token_count(instructions, model) + token_count(supplied, model)
        if schema:
            overhead += token_count(schema, model)
        capacity = self.config.capacity(model)
        available = capacity - overhead - (expected_output or self._output_tokens(role))
        limit = self.config.role_tokens.get(role, self.config.default_tokens)
        return max(0, min(available, limit) - (token_count(reserve, model) if reserve else 0))

    def operation_view(self, report: dict, role: str, **request) -> tuple[dict, int]:
        """Share the evidence allowance between a result and its original readings.

        Keep the receipt and uncertainty visible. Drop oversized fields as a
        whole so a clipped value cannot look like the answer. Preserve at least
        half of the content allowance for the findings when there are any.
        """
        model = self._model(role)
        fields = ("result", "requested_task", "facts")
        view = {key: value for key, value in report.items() if key not in fields}
        available = self.evidence_budget(role, model=model, reserve=view, **request)
        allowance = available // 2 if view.get("observation_ids") or view.get("references") else available
        used = 0
        for field in fields:
            if field not in report:
                continue
            cost = token_count({field: report[field]}, model)
            if cost <= allowance - used:
                view[field] = report[field]
                used += cost
            else:
                view[f"{field}_omitted"] = "Too large for this view."
        # Charge omission notices as well as successful fields. Use the complete
        # serialized view so separators and token merges are counted once.
        return view, self.evidence_budget(role, model=model, reserve=view, **request)

    def _rank(self, records, decision, priority_ids):
        """Keep exact recall handles but grow only for distinct, useful readings."""
        recent = list(reversed(records))
        distinct, duplicates = [], []
        seen = set()
        for item in sorted(recent, key=lambda item: not (item.evidence or item is recent[0])):
            key = (item.tool, item.raw_result_id or item.text)
            (duplicates if key in seen else distinct).append(item)
            seen.add(key)
        ranked = distinct + duplicates
        primary = {item.id for item in distinct if item.evidence}
        protected = set(priority_ids)
        if decision and recent:
            visible = {item.id for item in records}
            old_pages = {item.id for item in recent[1:] if item.provenance.get("excerpt_of") in visible}
            primary.difference_update(old_pages)
            primary.add(recent[0].id)
            if not priority_ids:
                protected.add(recent[0].id)
            # A correction or an unresolved concern must compete with the
            # latest result even when the earlier finding is only one sentence.
            protected.update(item.id for item in distinct if item.id not in old_pages and (
                getattr(item, "kind", "") in {"contradiction", "gap"} or item.uncertainty))
            ranked.sort(key=lambda item: (item.id in old_pages,
                                         item is not recent[0] and item.id not in protected))
        if priority_ids:
            order = {ref: i for i, ref in enumerate(priority_ids)}
            ranked.sort(key=lambda item: order.get(item.id, len(order)))
        return ranked, primary | protected, protected

    @staticmethod
    def _allocate(ranked, primary, target, ceiling, demand_for):
        """Grow to fit primary information before any shortening or model call.

        A lookup handle can stand in for bulky auxiliary metadata. Repeated
        results, old excerpts and execution history can use remaining space
        but cannot expand the request by themselves.
        """
        if target >= ceiling:
            return ceiling
        demand = 2
        for item in ranked:
            if item.id not in primary:
                continue
            demand += demand_for(item) + 1
            if demand >= ceiling:
                return ceiling
        # Grow in bounded steps. Leave room for a continuation without
        # promoting a tiny spill to the largest supported model window.
        while demand > target:
            target = min(ceiling, target * 2)
        return target

    def _competing_readings(self, ranked, protected, demand_for, *, share_primary=()):
        """Allocate for cited readings, disagreements and selected passages together."""
        if len(ranked) < 2:
            return {}
        # With no explicit assignment, share the ceiling across independent
        # findings. A failure receipt is not a second reading of a source.
        readings = [item.id for item in ranked if item.evidence and item.id in share_primary]
        if len(readings) > 1:
            protected.update(readings)
        producer = self._model("summarizer")
        seen = set()
        for item in ranked:
            if not item.evidence or not item.raw_result_id or item.raw_result_id in seen:
                continue
            seen.add(item.raw_result_id)
            if self._ranges.get((item.raw_result_id, producer, self.memory.question)):
                protected.add(item.id)
        return {item.id: demand_for(item) for item in ranked if item.id in protected}

    def _pack(self, ranked, projection, role, budget, pending, *, cursor, summarize, shorten_ids):
        """Keep whole records when possible and preserve the cursor on a partial page."""
        model = projection.model
        remaining, selected = budget - 2, []
        visible_text = {}
        continuation = {"omitted_records": len(ranked), "next_cursor": cursor + len(ranked)}
        reserve = token_count(continuation, model) if len(ranked) > 1 else 0
        for index, item in enumerate(ranked):
            allowance = remaining - int(bool(selected))
            if index < len(ranked) - 1:
                allowance -= reserve
            if allowance <= 0:
                break
            row = projection.row(item)
            reserved = pending.pop(item.id, None) is not None
            share = _fair_share(allowance, pending.values())
            # Only a full reading already admitted to this page can support a
            # reference. Keep each copy's source, ID, scope and uncertainty.
            if projection.share_text and _shareable(row) and row["text"] in visible_text:
                linked = _reference(row, visible_text[row["text"]])
                size = token_count(linked, model)
                if size > share:
                    break
                remaining -= size + int(bool(selected))
                selected.append(row)
                continue
            # Keep large, individually retrievable attachments from crowding
            # later evidence out of a multi-observation decision. Audit and
            # program inputs still need the original, ordered records.
            size = projection.size(item)
            # Even a short recalled excerpt can inherit a large source record.
            compact = projection.decision and size > budget // len(ranked) and _retrievable_details(row)
            if compact or size > share:
                if (selected and not reserved and not compact and share == allowance
                        and item.id not in shorten_ids):
                    break
                shortened = self._shorten(row, role, model, share, summarize)
                if shortened is None and share < allowance:
                    # Even a reference may exceed an equal share. Fall back to
                    # normal pagination instead of returning an empty first page.
                    shortened = row if size <= allowance else self._shorten(row, role, model, allowance, summarize)
                row = shortened
                if row is None:
                    break
            used = size if row is projection.row(item) else token_count(row, model)
            remaining -= used + int(bool(selected))
            if projection.share_text and _shareable(row):
                visible_text[row["text"]] = item.id
            selected.append(row)
        return selected

    def page(self, role: str, *, ids=None, source=None, subgoal_id=None, evidence_only=False,
             cursor=0, model=None, instructions="", schema=None, attachments=None, other_inputs=None,
             expected_output=None, token_budget=None, summarize=True, project_row=None,
             priority_ids=(), shorten_priority=False, share_text=False) -> ContextPage:
        """Charge repeated text once only for views that emit same_text_as.

        Local citation checks still receive the full original row. Program inputs
        and ordinary evidence pages pay the full cost of every copy.
        """
        model = model or self._model(role)
        ceiling = self.evidence_budget(role, model=model, instructions=instructions, schema=schema,
                                       attachments=attachments, other_inputs=other_inputs,
                                       expected_output=expected_output)
        ceiling = max(0, min(ceiling, token_budget) if token_budget is not None else ceiling)
        target = self.config.target(role, ceiling)
        records = self._select(role, ids=ids, subgoal_id=subgoal_id, source=source, evidence_only=evidence_only)
        if not 0 <= cursor <= len(records):
            raise ValueError("Invalid context continuation.")
        decision = role in {"director", "researcher", "delegated_researcher", "final_decision"}
        ranked, primary, protected = self._rank(records, decision, priority_ids)
        ranked = ranked[cursor:]
        projection = _Projection(model, project_row, decision=decision, share_text=share_text)
        budget = self._allocate(ranked, primary, target, ceiling, projection.demand)
        pending = {}
        if decision and budget:
            share_primary = primary if budget == ceiling and not priority_ids else ()
            pending = self._competing_readings(ranked, protected, projection.demand, share_primary=share_primary)
        selected = self._pack(ranked, projection, role, budget, pending, cursor=cursor, summarize=summarize,
                              shorten_ids=set(priority_ids) if shorten_priority else set())
        omitted = tuple(item.id for item in ranked[len(selected):])
        cursor = cursor + len(selected) if omitted and selected else None
        selected.sort(key=lambda row: int(row["id"][1:]))
        if omitted and selected:
            selected[-1]["omitted_records"] = len(omitted)
            selected[-1]["next_cursor"] = cursor
        # Prompt formatting links copies to the earliest displayed reading.
        # Rank order can differ from display order.
        seen = {}
        charged = [_share_text(row, seen) for row in selected] if share_text else selected
        used = token_count(charged, model) if charged else 0
        allocation = dict(role=role, counter=counting_method(model), target=target, ceiling=ceiling,
                          allocated=budget, used=used, available=len(ranked), included=len(selected),
                          shortened=sum(bool(row.get("text_truncated")) for row in selected),
                          compacted=sum(bool(row.get("omitted_details")) for row in selected),
                          shared=sum("same_text_as" in row for row in charged),
                          omitted=len(omitted))
        return ContextPage(EvidenceRows(selected, allocation), omitted, cursor, budget, used)

    def rows(self, role: str, **filters) -> list[dict]:
        return self.page(role, **filters).rows

    def findings(self, role: str, **filters) -> list[dict]:
        page = self.page(role, share_text=True, **filters)
        result = findings(page.rows)
        if not result and page.omitted_ids:
            result = [dict(omitted_records=len(page.omitted_ids), notice="Use a narrower evidence query.")]
        return EvidenceRows(result, page.rows.allocation)
