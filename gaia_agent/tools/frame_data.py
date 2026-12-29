"""Collect a row per selected instant. The planner and generated Python define its meaning."""

from collections import ChainMap, Counter
from functools import partial
from math import ceil

from ..models import BudgetExhausted
from .failures import ToolFailure
from .frame_identity import original_rows
from .video import coverage_warning, inspection_coverage, read_batches, speech_context
from .video_sampling import sample_video


def _views(store, clip, sampling, start, end, fps, strategy, detail, timestamps, comparison):
    """Form the union of the requested views before inspecting any batches."""
    methods = ["adaptive", "shots"] if sampling == "combined" else [strategy if sampling == "requested" else sampling]
    return [sample_video(store, clip, start=start, end=end, fps=fps, strategy=method,
                         detail=detail or "360p", individual=True, timestamps=timestamps, comparison=comparison)
            for method in methods]


def collect_frames(store, clip, models, brief, *, progress, visited, frames, passes, previous=None,
                   excerpt="", mode="visual", audio_artifact=None,
                   start=0, end=None, fps=None, strategy="adaptive", detail=None, on_batch=None,
                   timestamps=None, comparison=None):
    """Keep one unambiguous reading per image. Never fill gaps with synthetic zeros.

    Send small individual images together in time order. Position numbers are
    local to a batch so no model needs to transcribe a timestamp. A second
    pass can repair missing or duplicate positions without repeating good rows.
    """
    # An unaffordable follow-up must not supersede a complete calculation with
    # an empty pass or duplicate the entire earlier survey in decision context.
    if previous and not progress.replies and not models.available(reserve=6):
        raise BudgetExhausted
    sampling = "requested" if previous or timestamps is not None else brief["sampling"]
    views = _views(store, clip, sampling, start, end, fps, strategy, detail, timestamps, comparison)
    pixels = ChainMap(*(view.frames for view in reversed(views)))
    # Match the last view used for overlapping timestamps, just like pixels.
    image_ids = {t: ref for view in views for t, ref in getattr(view, "image_ids", {}).items()}
    times = sorted(pixels)
    scope = (clip.id, tuple(times), tuple(v.stats["detail"] for v in views),
             brief["unit"], brief["grouping"])
    if scope in visited and not progress.replies:
        raise ToolFailure("duplicate", "Already measured this selection. Use the existing rows or change the view.")
    progress.resumable = False
    # Build cues only after validating the exact time window. A transcript can
    # clarify an appearance or role, but cannot supply a frame observation.
    stats = views[0].stats
    speech = ""
    if mode == "both":
        speech = speech_context(store, audio_artifact or clip, models, stats["start"], stats["end"])
    if progress.guide is None:
        context = (excerpt + speech[:3000]).strip()
        progress.guide = (models.frame_guide(progress.query, context)
                          if context and models.available(reserve=10) else [])
    # Leave room for identification, recovery, computation, review and a decision.
    # Keep batches small and pin their boundaries so a resume cannot relabel cached images.
    capacity = max(1, len(times) if models.max_calls is None else models.max_calls - models.calls - 10)
    size = progress.sizes.setdefault(0, min(24, max(16, ceil(len(times) / capacity))))
    readings = {}
    batches = 0
    reader = partial(models.read_frames, guide=progress.guide) if progress.guide else models.read_frames
    cuts = {t for view in views for t in view.stats.get("cut_before", [])}
    for group, reply, cached in read_batches(models, progress, pixels, readings, reader, size, reserve=6, cuts=cuts):
        # Trace the validated response before position checks, retries or merging.
        # Resuming a cached batch must not look like a second model response.
        if on_batch is not None and not cached:
            on_batch(clip.id, progress.query, group, reply)
        batches += 1
        positions = Counter(r.position for r in reply.rows)
        for row in reply.rows:
            if not 1 <= row.position <= len(group) or positions[row.position] != 1:
                continue
            if any(not label.strip() for label in row.labels + row.uncertain):
                continue
            t = group[row.position - 1]
            readings[t] = dict(frame_id=f"{clip.id}@{t:.3f}s", seconds=t,
                               image_id=image_ids.get(t),
                               **row.model_dump(exclude={"position"}))
    missing = [t for t in times if t not in readings]
    edges = [stats["start"], *times, stats["end"]]
    passes.append(dict(strategy="combined" if len(views) > 1 else stats["strategy"],
                       detail="+".join(v.stats["detail"] for v in views),
                       start=edges[0], end=edges[-1], decoded=stats["decoded"], sampled=len(times),
                       images=len(readings), batches=batches, required_view="measurement",
                       selected=times, missing=missing, provisional=bool(missing), cut_before=sorted(cuts),
                       **inspection_coverage(progress, views, readings),
                       duration=stats["duration"], sources={v.stats["strategy"]: len(v.frames) for v in views},
                       keyframes=stats["keyframes"], cuts=stats["cuts"],
                       unread_images=[dict(seconds=t, image_id=image_ids.get(t), frame_id=f"{clip.id}@{t:.3f}s")
                                      for t in missing],
                       max_gap=round(max(b - a for a, b in zip(edges, edges[1:])), 3)))
    visited.add(scope)
    # A focused recheck refines the existing dataset, never replaces the survey.
    # Preserve the older observation itself for audit. Only merge within a task.
    if previous:
        prior = {row["seconds"]: row for row in original_rows(previous)}
        readings = prior | readings
        passes[:0] = previous["video_passes"]
    frames.extend(readings[t] for t in sorted(readings))
    selected = {t for view in passes for t in view["selected"]}
    uncertain = [r["seconds"] for r in frames if r["uncertain"]]
    examples = f" including {uncertain[:6]}s" if uncertain else ""
    current = passes[-1]
    limit_note = coverage_warning(current)
    return (f"{len(readings)}/{len(selected)} selected instants inspected. "
            f"Current view: {current['images']}/{current['sampled']} images, "
            f"{current['strategy']} {current['detail']}, {current['start']:.3f}–{current['end']:.3f}s. "
            f"{limit_note}Initial reading: {len(uncertain)} with uncertain visibility{examples}. "
            "Sampling can miss events between frames." + speech)
