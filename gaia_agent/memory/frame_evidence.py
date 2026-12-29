"""Resolve a sampled instant within one observation, including independent rechecks."""


def frame_records(provenance: dict) -> list[dict]:
    """Return all readings in pass order. A sampled image need not have a reading."""
    records = []
    for index, view in enumerate(provenance.get("video_passes", [])):
        for sample in view.get("samples", []):
            record = dict(frame_id=sample["frame_id"], seconds=sample["seconds"], pass_index=index,
                          provisional=view.get("provisional", False), description=sample["visible"])
            record["image_id"] = sample["image_id"]
            records.append(record)
        for sample in view.get("unread_images", []):
            records.append(dict(sample, pass_index=index, provisional=True, description=None))

    frames = provenance.get("frames", [])
    values = provenance.get("measurement", {}).get("values", [])
    identification = provenance.get("identification", {})
    checks = {row["seconds"]: row for row in identification.get("checks", [])}
    for index, frame in enumerate(frames):
        record = frame.copy()
        catalog = identification.get("features", [])
        if catalog and "visible_refs" in frame:
            record["descriptions"] = [catalog[i - 1] for i in frame["visible_refs"]]
            record["uncertain_descriptions"] = [catalog[i - 1] for i in frame["uncertain_refs"]]
        if len(values) == len(frames):
            record["value"] = values[index]
        if check := checks.get(frame["seconds"]):
            record["recheck"] = check
        if image := identification.get("detail_images", {}).get(frame["frame_id"]):
            record["detail_image_id"] = image
        records.append(record)
    return records
