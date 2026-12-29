"""Connect reviewed measurements to their source rows, independently of the question."""

from ..memory.summaries import series_support


def aligned_measurements(views: list[dict], frames: list[dict], values: list) -> bool:
    """Require one identified row and one output per selected instant, in order."""
    selected = sorted({t for view in views for t in view["selected"]})
    complete = all(
        not view["missing"] and not view["provisional"]
        and len(view["selected"]) == len(set(view["selected"])) == view["sampled"]
        for view in views
    )
    return (bool(selected) and complete and selected == [frame["seconds"] for frame in frames]
            and len({frame["frame_id"] for frame in frames}) == len(values) == len(selected))


def measurement_support(provenance: dict) -> dict | None:
    """Describe the sample and link examples to the original inspection. Never certify unseen intervals."""
    calculation = provenance["measurement"]
    review = calculation.get("review") or {}
    views = provenance["video_passes"]
    frames = provenance["frames"]
    values = calculation.get("values", [])
    if (provenance.get("provisional") or calculation.get("error") or not calculation.get("code")
            or not review.get("approved") or review.get("issues")
            or not aligned_measurements(views, frames, values)):
        return None

    fields = ("frame_id", "seconds", "image_id", "labels", "uncertain", "note")
    references = [{key: frame[key] for key in fields if frame.get(key) or key in ("seconds", "labels")}
                  for frame in frames]
    support = series_support(calculation["answer"], values, references,
                             [bool(frame.get("uncertain")) for frame in frames])
    identification = provenance.get("identification", {})
    checks = {row["seconds"]: row for row in identification.get("checks", [])}
    for example in support["examples"]:
        ref = example["reference"]
        if check := checks.get(ref["seconds"]):
            ref["recheck"] = check["subjects"]
        if image := identification.get("detail_images", {}).get(ref["frame_id"]):
            ref["detail_image_id"] = image
    fields = ("strategy", "start", "end", "duration", "sampled", "decoded", "max_gap",
              "max_uninspected_gap", "budget_limited")
    support.update(scope="Selected instants only. Events between samples may be missed.",
                   task=calculation["brief"],
                   passes=[{key: view[key] for key in fields if key in view} for view in views])
    return support
