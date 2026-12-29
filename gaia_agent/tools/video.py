"""Inspect a single caller-selected view. Additional views require new actions."""

from dataclasses import dataclass, field
from functools import partial
from itertools import groupby

from openai import APIConnectionError, APIStatusError, AuthenticationError

from ..budget import BudgetExhausted, RunBudget
from ..benchmark.integrity import SourceViolation
from .contracts import FrameBatch, FrameSequence
from .failures import ToolFailure, describe
from .media import _transcript, analyze_video as read_media, probe_media
from .retrieval import MAX_WAIT
from .video_sampling import IMAGE_BOUNDS, sample_video

DESCRIPTION_BATCH_SIZE = 16


@dataclass
class VideoProgress:
    """Keep only validated replies for one interrupted investigation, never pixels.

    The evidence store already caches the JPEGs. Pin the original batch boundaries
    because the remaining budget will be smaller when the same window resumes.
    """

    query: str
    replies: dict[tuple[int, int], dict[str, str] | FrameBatch] = field(default_factory=dict)
    sizes: dict[int, int] = field(default_factory=dict)
    failures: int = 0
    resumable: bool = False
    remaining_wait: float = MAX_WAIT
    guide: list[dict] | None = None  # Freeze comparison cues when resuming an interrupted survey.

    budget_limited: bool = False  # A batch was denied by the run's actual call or time limit.
    budget_reason: str | None = None

    def record_limit(self, models, reserve):
        """Preserve the limiting resource even if the run has capacity for a final decision."""
        self.budget_limited = True
        budget = getattr(models, "budget", None)
        if isinstance(budget, RunBudget):
            self.budget_reason = budget.operation_blocker(reserve=reserve)

    def read(self, models, key, *args, reader, reserve=3, **kwargs):
        """Retry one transient failure in place, then permit at most one later resume."""
        if key in self.replies:
            return self.replies[key]
        while True:
            try:
                reply = reader(self.query, *args, **kwargs)
                self.replies[key] = reply
                return reply
            except AuthenticationError:
                raise
            except (APIConnectionError, APIStatusError) as exc:
                if isinstance(exc, APIStatusError) and exc.status_code < 500 and exc.status_code not in (408, 429):
                    raise describe(exc) from None  # Permanent. Preserve any earlier clean batches.
                self.failures += 1
                spare = models.available(reserve=reserve)
                self.resumable = self.failures == 2 and spare and bool(self.replies)
                # This reader owns its batch retries. Honor the same provider
                # cooldown before an immediate retry or handing back a resume.
                if self.failures == 1 and spare or self.resumable:
                    status = getattr(exc, "status_code", None)
                    headers = getattr(getattr(exc, "response", None), "headers", {})
                    self.remaining_wait = models.wait_on_overload(
                        "analyze_video", headers, self.failures, self.remaining_wait,
                        code=f"http_{status}" if status else "network_error")
                if self.failures == 1 and spare:
                    models.retries.append("analyze_video")
                    continue
                raise ToolFailure("reader_interrupted", "Video reader temporarily unavailable.",
                                  retryable=self.resumable) from None


def read_batches(models, progress, pixels, readings, reader, size, reserve, *, cuts=()):
    """Emit position-bound responses. Retry only invalid or missing positions once.

    The consumer adds validated rows to readings before advancing. A second
    attempt never changes the window, resolution or the set of sampled instants.
    """
    progress.budget_limited = False
    progress.budget_reason = None
    for attempt in range(2):
        pending = [t for t in sorted(pixels) if t not in readings]
        for offset in range(0, len(pending), size):
            group = pending[offset:offset + size]
            key = (attempt, offset)
            cached = key in progress.replies
            if not cached and not models.available(reserve=reserve):
                progress.record_limit(models, reserve)
                return
            # One neighboring image on either side keeps a trajectory visible
            # across batch boundaries. Repairs request only the unanswered slots.
            times = pending[max(0, offset - 1):offset + size + 1] if not attempt else group
            sequence = FrameSequence(tuple(times), tuple(group), tuple(t for t in times if t in cuts))
            images = [("image/jpeg", pixels[t]) for t in times]
            try:
                reply = progress.read(models, key, images, reader=reader, reserve=reserve, sequence=sequence)
            except BudgetExhausted:
                progress.record_limit(models, reserve)
                return
            except SourceViolation:
                raise
            except ToolFailure as failure:
                if not readings or failure.code not in ("reader_interrupted", "model_error"):
                    raise
                return
            except ValueError:
                # A malformed response carries no reliable associations.
                continue
            yield group, reply, cached


def inspection_coverage(progress, views, readings):
    """Report actual coverage independently of the intended schedule and invalid replies."""
    stats = views[0].stats
    times = [stats["start"], *sorted(readings), stats["end"]]
    boundaries = {t for view in views for t in view.stats.get("change_times", view.stats.get("cut_before", ()))}
    return dict(budget_limited=progress.budget_limited or any(v.stats.get("budget_limited") for v in views),
                max_uninspected_gap=round(max(b - a for a, b in zip(times, times[1:])), 3),
                uninspected_changes=sorted(boundaries.difference(readings)),
                **({"budget_reason": progress.budget_reason} if progress.budget_reason else {}))


def coverage_warning(coverage):
    """Never present a partial survey as a finished inspection."""
    if not coverage["budget_limited"]:
        return ""
    reason = {"time": "Insufficient time for the next inspection request.",
              "model_calls": "Insufficient model calls for the next inspection request."}
    return (f"{reason.get(coverage.get('budget_reason'), 'Insufficient inspection budget.')} "
            f"Largest gap between inspected instants "
            f"{coverage['max_uninspected_gap']:.3f}s. "
            f"{len(coverage['uninspected_changes'])} detected transitions uninspected. ")


def inspection_limits(provenance: dict) -> tuple[dict, str]:
    """Keep the current inspection's reach distinct from uncertainty in the accumulated observations."""
    view = provenance["video_passes"][-1]
    coverage = {key: view[key] for key in ("start", "end", "decoded", "sampled", "budget_limited",
                                          "budget_reason", "max_uninspected_gap") if key in view}
    unread = len(view.get("missing", ()))
    coverage.update(inspected=view.get("inspected", view.get("images", 0)), unread=unread,
                    uninspected_changes=len(view.get("uninspected_changes", ())))
    limits = []
    if coverage.get("budget_limited"):
        limits.append("Inspection budget exhausted.")
    if unread:
        limits.append(f"{unread} selected images unread.")
    if provenance.get("provisional"):
        coverage["complete"] = False
    if frames := provenance.get("frames"):
        uncertain = [frame["seconds"] for frame in frames if frame.get("uncertain")]
        coverage.update(total_readings=len(frames), uncertain_readings=len(uncertain))
        if uncertain:
            limits.append(f"Uncertain observations at {len(uncertain)} instants, including {uncertain[:6]}s.")
    return coverage, " ".join(limits)


def speech_context(store, sound, models, start, end):
    """Keep requested audio separate from the visual labels for a measured interval."""
    info = probe_media(store.read(sound.id))
    stop = min(end, info.get("audio_duration_seconds", end))
    if info["has_audio"] and stop > start:
        speech = _transcript(store, sound, models.transcriber(), start, stop)
        return f"\nSpeech transcript {start:.3f}–{stop:.3f}s: {speech}"
    return "\nNo audio available for the interval."


def analyze_video(store, artifact, query, models, *, mode="visual", start=0.0, end=None,
                  fps=None, strategy="adaptive", detail=None, comparison=None, audio_artifact=None, passes=None,
                  visited=None, progress=None, timestamps=None):
    """Describe every sampled image and preserve its exact source address."""
    if not query.strip() or mode not in ("audio", "visual", "both"):
        raise ValueError("Provide a video question and choose visual, audio or both.")
    if mode == "audio":
        return read_media(store, artifact, query, lambda *args: models.ask("analyze_video", *args),
                          models.transcriber(), start=start, end=end, fps=1 if fps is None else fps, mode="audio",
                          audio_artifact=audio_artifact)

    progress = progress or VideoProgress(query)
    progress.resumable = False
    sample = sample_video(store, artifact, start=start, end=end, fps=fps, strategy=strategy,
                          detail=detail or "360p", individual=True, timestamps=timestamps,
                          comparison=comparison)
    stats = sample.stats
    view = (artifact.id, mode, tuple(sample.frames), stats["detail"])
    if visited is not None and view in visited and not progress.replies:
        raise ToolFailure("duplicate", "Already inspected this view. Use the existing observations.")
    speech = ""
    if mode == "both":
        speech = speech_context(store, audio_artifact or artifact, models, start, stats["end"])
    context = f"Comparison: {comparison or 'none'}." + speech[:3000]
    reader = partial(models.describe_frames, context=context)
    readings = {}
    batches = 0
    for group, reply, _ in read_batches(models, progress, sample.frames, readings, reader,
                                        DESCRIPTION_BATCH_SIZE, reserve=3, cuts=stats.get("cut_before", ())):
        batches += 1
        for position, seconds in enumerate(group, 1):
            description = reply.get(f"image_{position}", "").strip()
            if description:
                readings[seconds] = description

    missing = [t for t in sample.frames if t not in readings]
    stats.update(inspection_coverage(progress, [sample], readings))
    samples = [dict(frame_id=f"{artifact.id}@{t:.3f}s", seconds=t, visible=readings.get(t),
                    image_id=sample.image_ids.get(t)) for t in sample.frames]
    if passes is not None:
        passes.append(dict(stats, required_view="overview", batches=batches,
                           inspected=len(readings), missing=missing, provisional=bool(missing),
                           samples=samples))
    if visited is not None:
        visited.add(view)
    width, height = IMAGE_BOUNDS[stats["detail"]]
    result = [f"Inspected {len(readings)}/{len(samples)} sampled images in time order "
              f"({stats['detail']}, up to {width}×{height}, {stats['strategy']}, "
              f"{stats['start']:.3f}–{stats['end']:.3f}s). Largest gap {stats['max_gap']:.3f}s. "
              "Events between samples may be missed."]
    if stats.get("budget_limited"):
        result.append(coverage_warning(stats).strip())
    if missing:
        result.append(f"Provisional. {len(missing)} unread images, beginning at {missing[0]:.3f}s.")
    if progress.resumable:
        result.append("Repeat this request to resume at the interrupted batch.")
    # Group consecutive matching descriptions while retaining each timestamp above.
    # An unread frame always breaks a run, even if its neighbors agree.
    for description, group in groupby(samples, key=lambda row: row["visible"]):
        if description:
            times = [row["seconds"] for row in group]
            span = f"{times[0]:.3f}s"
            if len(times) > 1:
                span += f"–{times[-1]:.3f}s ({len(times)} samples)"
            result.append(f"{span}: {description}")
    return "\n".join(result) + speech
