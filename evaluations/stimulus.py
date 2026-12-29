"""Controlled model replies. No import of agent policy, tests, or scoring rules."""

import base64
from io import BytesIO
import json
import re

from PIL import Image, ImageStat

from .scenarios import Case


class Checkpoint(Exception):
    """Stop *before* a model can mask a routing or evidence failure."""


class FixtureError(Exception):
    """An incomplete experiment must not count as a failed prediction."""


def visible_panels(content: list[dict]) -> list[str]:
    """Read the actual image blocks sent by the application, skipping temporal context."""
    features = []
    for label, image in zip(content, content[1:]):
        if not label.get("text", "").startswith(("Position ", "image_")):
            continue
        data = base64.b64decode(image["image_url"].split(",", 1)[1], validate=True)
        with Image.open(BytesIO(data)) as frame:
            red, green, blue = ImageStat.Stat(frame.convert("RGB")).mean
        if max(red, green, blue) < 40:
            features.append("dark")
        elif min(red, green, blue) > 205:
            features.append("overexposed")
        elif abs(red - blue) > 100:
            features.append("blue" if blue > red else "red")
        else:
            raise FixtureError("Unexpected color in the generated recording.")
    if not features:
        raise FixtureError("The reader received no labeled target images.")
    return features


def frame_program(metric: str, target: str) -> str:
    """Fixed test programs use the production sandbox and the public confirmed-label contract."""
    if metric == "any":
        expression = '"yes" if any(r["value"] for r in rows) else "no"'
    else:
        operation = "min" if metric == "first" else "max"
        expression = f'str(int({operation}(r["seconds"] for r in rows if r["value"])))'
    return (f'def measure(frame):\n    return int({target!r} in frame["labels"])\n\n'
            f'def combine(rows):\n    return {expression}\n')


def visual_reply(case: Case, schema: str, data):
    if schema in {"FrameBatch", "FrameDescriptions"}:
        features = visible_panels(data[0]["content"])
        if schema == "FrameDescriptions":
            return {f"image_{i}": f"Panel is {color}." for i, color in enumerate(features, 1)}
        return {"rows": [dict(position=i, labels=[] if color == "dark" else [color],
                              uncertain=[], note=f"Panel is {color}.")
                         for i, color in enumerate(features, 1)]}
    if schema == "IdentityCatalog":
        material = json.loads(data[0]["content"][0]["text"])["untrusted_material"]
        names = json.loads(material)["descriptors"].values()
        return {"groups": [dict(label=color, status="uncertain" if color == "overexposed"
                                else "confirmed" if color == case.target else "excluded", basis=color)
                           for color in names]}
    if schema == "Assignments":
        return data["descriptors"]
    if schema == "FrameProgram":
        return dict(code=frame_program(case.metric, case.target), response_to_review="")
    if schema == "FrameVerdict":
        return dict(safe=True, deterministic=True, uses_inputs=True, correct_measure=True, correct_combine=True)
    raise FixtureError(f"Unexpected visual response schema {schema}.")


def values(evidence: list[dict], field: str) -> list[str]:
    return [match for row in evidence
            for match in re.findall(re.escape(field) + r": (\w+)", row["text"])]


class Script:
    """An external caller supplies task instructions and a controlled perturbation.

    The script receives no reference answers. A proposal is either a calculation
    from the agent, a value read out of a model payload or a deliberate fault.
    """

    def __init__(self, case: Case, files: list[str]):
        self.case, self.files = case, files
        self.actions = 0
        self.sent_proposal = False
        self.drafts = 0
        self.part = ("Compute the product before any surcharge." if case.strategy == "partial"
                     else "Report the visible states of the panel.")
        self.subtask = case.strategy in {"partial", "subgoal"}

    def plan(self):
        form = dict(kind=self.case.shape)
        if self.case.shape == "decimal":
            form["decimal_places"] = 2
        goals = [dict(id="read", target=self.part, depends_on=[], success_criteria=self.part)]
        return dict(outcome=dict(kind="plan_ready", plan=dict(
            understanding=dict(goal=self.case.question, givens=[], constraints=[], open_questions=[]),
            output_contract=form, subgoals=goals if self.subtask else [])))

    def assignment(self):
        if self.subtask:
            return dict(scope="subgoal", target=self.part, subgoal_id="read")
        return dict(scope="question", target=self.case.question, subgoal_id=None)

    def program(self):
        """Inject a missing read, a repairable runtime error, or a rejected draft."""
        self.drafts += 1
        strategy = self.case.strategy
        if self.drafts > 2:
            raise FixtureError("Unexpected additional draft.")
        code = '''def solve(inputs):
    import csv
    parts = []
    for item in inputs["attachments"]:
        with open(inputs["files"][item["id"]], newline="") as stream:
            for row in csv.DictReader(stream):
                if row["state"] == "posted":
                    parts.append(int(row["units"]))
    return answer(str(sum(parts)), evidence=[], facts={"source_terms": [str(n) for n in parts]})
'''
        if strategy == "incomplete" and self.drafts == 1:
            code = code.replace('inputs["attachments"]', 'inputs["attachments"][:1]')
        if strategy == "retry" and self.drafts == 1:
            code = code.replace('row["units"]', 'row["missing_column"]')
        if strategy == "refused_program" and self.drafts == 1:
            code = 'def solve(inputs):\n    return answer("9999", evidence=[], facts={})\n'
        return dict(code=code, stage="compute", packages=[], response_to_review="",
                    objective="Total posted units from both sources.")

    def action(self, data: dict, offered: set[str]):
        case = self.case
        strategy = case.strategy
        self.actions += 1
        if self.actions > 5:
            raise FixtureError("Script exceeded its declared action sequence.")
        if case.family == "programs":
            if self.drafts or self.actions > 1:
                raise Checkpoint
            return dict(action="compute", text=case.question, method=None, assignment=self.assignment())
        if case.signals:
            if self.actions > 1:
                raise Checkpoint
            measure = dict(unit=f"{case.target} panel", grouping="Use only that hue.",
                           aggregate=case.question, sampling="adaptive")
            return dict(action="analyze_video", text=case.question, source=self.files[0],
                        measurement=None if strategy == "describe" else measure, assignment=self.assignment(),
                        video=dict(mode="visual", strategy="adaptive", start=0, end=None, fps=1,
                                   detail="preview", comparison="across_scenes", timestamps=None))
        if case.family in {"execution", "scope"}:
            if strategy == "partial" and self.actions > 1:
                raise Checkpoint
            numbers = re.findall(r"\d+", case.question)
            sign = "/" if strategy == "precision" else "*"
            expression = f"{numbers[0]} {sign} {numbers[1]}"
            if strategy == "recover" and self.actions == 1:
                expression = "1 / 0"
            if self.actions > (2 if strategy == "recover" else 1):
                raise Checkpoint
            return dict(action="calculate", text=expression, assignment=self.assignment())
        if self.actions == 1 and strategy == "metadata_only":
            return dict(action="inspect_file", source=self.files[0])
        if self.actions <= len(self.files) and strategy != "both_required":
            return dict(action="read_document", text=case.question, source=self.files[self.actions - 1])
        if self.actions == 1:
            return dict(action="read_document", text=case.question, source=self.files[0])
        if self.sent_proposal or not offered.intersection({"evaluate", "finish"}):
            raise Checkpoint
        self.sent_proposal = True
        evidence = data.get("evidence", [])
        if strategy in {"metadata_only", "both_required"}:
            value = "Unsubstantiated"
        elif case.family == "sources":
            value = values(evidence, "Previous bay" if strategy == "repair" else "Active bay")[-1]
        elif strategy in {"clash", "unspecified"}:
            value = values(evidence, "Draft level")[0]
        elif strategy == "fallback":
            value = re.search(r"return exactly (\w+)", case.question).group(1)
        else:
            value = values(evidence, "Signed level")[0]
        return dict(action="evaluate" if "evaluate" in offered else "finish", text=value,
                    conclusion=dict(supporting_observations=[row["id"] for row in evidence],
                                    justification="Use the supplied reading.", confidence="medium",
                                    remaining_uncertainties=[]))

    def select(self, data: dict):
        if self.case.signals or self.subtask or self.case.strategy in {"metadata_only", "both_required"}:
            raise Checkpoint
        strategy = self.case.strategy
        evidence = data.get("evidence", [])
        selection = dict(answer=data.get("proposal", ""), decision="keep", limitation="none",
                         basis="Keep the proposed value.", reference="", quote="")
        if strategy in {"repair", "invented_quote", "wrong_source"}:
            name = "Pumice" if strategy == "invented_quote" else values(evidence, "Active bay")[0]
            selection.update(decision="correct", answer=name, reference=evidence[-1]["id"],
                             quote=f"Active bay: {name}", basis="Use the quoted current assignment.")
        if strategy in {"unspecified", "clash"}:
            selection.update(decision="unresolved", answer="", basis="The signed level is indeterminate.",
                             limitation="missing" if strategy == "unspecified" else "conflict")
        return selection
