"""Audit contract corrections and retain the identity of unchanged subgoals."""

import re
from ..format_constraints import grounded_hints
from .contracts import Plan


class InvalidPlanRevision(ValueError):
    """A proposed change would make the existing subgoal history ambiguous."""


def stable_ids(plan: dict, plans: list) -> None:
    """Keep earlier observations attached to their original targets across replans."""
    targets, ids = {}, {}
    for previous in plans:
        for goal in previous.get("subgoals") or ():
            if "id" in goal:
                targets[goal["target"].casefold()] = goal["id"]
                ids[goal["id"]] = goal["target"].casefold()
    active = {goal["id"] for goal in plans[-1].get("subgoals", [])} if plans else set()
    reserved = ids.keys() | {goal["id"] for goal in plan["subgoals"]}
    remap = {}
    for goal in plan["subgoals"]:
        target = goal["target"].casefold()
        old_id = targets.get(target)
        if old_id:
            remap[goal["id"]] = old_id
        elif goal["id"] in active:
            # A planner can reuse a slot when replacing its target. Give the
            # replacement a new identity before translating any dependencies.
            suffix = 2
            while (new_id := f"{goal['id']}_{suffix}") in reserved:
                suffix += 1
            reserved.add(new_id)
            remap[goal["id"]] = new_id
        elif goal["id"] in ids:
            raise InvalidPlanRevision("A changed target needs a new subgoal ID.")
    if len(set(remap.values())) < len(remap):
        raise InvalidPlanRevision("Multiple proposed subgoals refer to the same previous target.")
    for goal in plan["subgoals"]:
        goal["id"] = remap.get(goal["id"], goal["id"])
        goal["depends_on"] = [remap.get(ref, ref) for ref in goal["depends_on"]]
    Plan.model_validate(plan)


_NUMBERS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def _supports(key, value, quote: str) -> bool:
    """Require the changed value itself, not just some substring of the request."""
    text = " ".join(quote.casefold().split())
    if key in {"decimal_places", "item_count"}:
        choices = str(value) + (f"|{_NUMBERS[value]}" if value < len(_NUMBERS) else "")
        suffix = r"\s+(?:decimal(?: places?)?|digits? after the decimal)" if key == "decimal_places" else r"\s+\w+"
        return bool(re.search(rf"\b(?:{choices}){suffix}\b", text))
    if key == "separator":
        names = {",": "comma", ";": "semicolon", "|": "pipe", "newline": "line"}
        return names.get(value.strip(), value) in text or value in quote
    if key == "kind" and value == "count":
        return bool(re.search(r"\b(?:count|how many|number of)\b", text))
    if key == "kind" and value == "yes_no":
        choices = re.sub(r"""["'“”‘’]""", "", text)
        return bool(re.search(r"\b(?:yes(?:\s*/\s*| or )no|no(?:\s*/\s*| or )yes)\b", choices))
    if key == "kind" and value == "decimal":
        return "decimal" in text
    if key == "format_constraints":
        return bool(value) and grounded_hints({"quote": quote}, {"format_constraints": value}) == value
    if isinstance(value, list):
        return all(_supports(key, item, quote) for item in value)
    return bool(value) and str(value).casefold() in text


def correction_decision(previous, proposed, correction, sources):
    """Only material explicitly designated by the caller can change the contract."""
    change = dict(old=previous, proposed=proposed, accepted=False,
                  **(correction.model_dump() if correction else {"reason": "No correction supplied."}))
    if not correction:
        return change
    quote = correction.quote or ""
    reference = correction.reference or "question"
    original = sources.get(reference, "")
    supported = bool(quote and quote.strip() and " ".join(quote.split()) in " ".join(original.split()))
    for key in previous.keys() | proposed.keys():
        old, new = previous.get(key), proposed.get(key)
        if old == new:
            continue
        if key == "format_constraints" and old:
            retained = grounded_hints(sources, {"format_constraints": old})
            if any(rule not in (new or []) for rule in retained):
                return change
            new = [rule for rule in (new or []) if rule not in old]
        if new is not None and new != []:
            if not supported or not _supports(key, new, quote):
                return change
            if key == "decimal_places" and old is not None and _supports(key, old, original):
                return change
        elif (not correction.unsupported_assumption
              or any(_supports(key, old, text) for text in sources.values())
              or key == "decimal_places" and any(re.search(r"decimal|precision|round", text, re.I)
                                                 for text in sources.values())):
            return change
    return dict(change, accepted=True)
