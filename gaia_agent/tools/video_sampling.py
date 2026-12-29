"""Survey a recording locally, then expose timestamped views.

The timeline describes decoded frames, including real codec keyframes. Changes
in brightness and color work even when a decoder exports no motion vectors.
Only the selected pictures reach the vision reader.
"""

import json
import math
import random
from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops

from .storage import transform
from .contact_sheets import contact_sheets, sheet_labels
from .failures import ToolFailure
from .media import _run, _sample, _window

# Pixel bounds and decoder batches limit working memory independently of coverage.
IMAGE_BOUNDS = {"preview": (320, 180), "360p": (640, 360), "detail": (1024, 1024)}
DECODE_BATCH_SIZE = 128
CUT_SCORE = 8  # Same threshold as the scdet filter below.
STRATEGIES = ("uniform", "random", "keyframes", "scenes", "shots", "adaptive")
CHUNK = 180  # Split long recordings so each FFmpeg process has bounded work.


@dataclass
class VideoSample:
    """The actual images for one request plus coverage the evaluator can audit."""

    frames: Mapping[float, bytes]
    pages: list[tuple[str, bytes]] | None
    summary: str
    stats: dict
    image_ids: dict[float, str] = field(default_factory=dict)

    @property
    def images(self) -> list[tuple[str, bytes]]:
        """Only callers explicitly requesting the entire view load every JPEG together."""
        if self.pages is not None:
            return self.pages
        return [("image/jpeg", page) for page in self.frames.values()]

    @property
    def labels(self) -> list[str]:
        """Place each timestamp immediately before the image it describes."""
        detail = self.stats["detail"]
        if self.stats.get("individual"):
            return [f"Frame at {t:.3f}s" for t in self.frames]
        return sheet_labels(self.frames, IMAGE_BOUNDS[detail][1])


class _StoredFrames(Mapping):
    """Keep only artifact references between batches, including during a resume."""

    def __init__(self, store, image_ids):
        self.store = store
        self.image_ids = image_ids

    def __len__(self):
        return len(self.image_ids)

    def __iter__(self):
        return iter(self.image_ids)

    def __getitem__(self, time):
        return self.store.read(self.image_ids[time])


def _visual_changes(stream):
    """Combine whole-plane and local differences on a compact Y, U, V grid.

    Smooth over neighboring cells before taking the strongest local change.
    Discount small codec fluctuations. A localized change carries less weight
    than a screen-wide transition, even at the same peak contrast.
    """
    previous = None
    previous_change = 0.0
    while raw := stream.read(24 * 14 * 3):
        # A planar thumbnail is three grayscale images stacked vertically.
        current = Image.frombytes("L", (24, 42), raw)
        if previous is None:
            yield 0.0, 0.0
        else:
            difference = ImageChops.difference(current, previous)
            planes = difference.tobytes()
            plane_size = 24 * 14
            average = max(sum(planes[i:i + plane_size]) / plane_size
                          for i in range(0, len(planes), plane_size))
            strongest_tile = difference.reduce(2).getextrema()[1]
            change = max(0.0, average - 3, (strongest_tile - 3) / 4) * 100 / 255
            # Steady pans increase the sampling density without inventing cuts.
            onset = min(change, abs(change - previous_change))
            yield round(onset, 4), round(change, 4)
            previous_change = change
        previous = current


def _scan(data, start, end):
    """Measure every decoded frame without writing a full-resolution image sequence.

    scdet records the mean absolute frame difference and a separate cut score.
    The key selector reads the decoder flag. A cut need not be a keyframe.
    The thumbnail stream shares the same decode and frame order as the logs,
    including variable-rate inputs. Only the derived timeline is cached.
    """
    filters = (f"scale=160:90,format=yuv420p,settb=1/1000,scdet=threshold={CUT_SCORE},"
               "metadata=print:key=lavfi.scd.score:file=cuts,"
               "metadata=print:key=lavfi.scd.mafd:file=changes,"
               "split=2[flags][pixels];"
               "[flags]select=key,metadata=print:key=lavfi.scd.score:file=keys,nullsink;"
               "[pixels]scale=24:14:flags=area,format=yuv444p")
    with TemporaryDirectory() as root:
        _run(data, root, ["-map", "0:V:0", "-vf", filters, "-threads:v", "1",
                          "-fps_mode", "passthrough", "-f", "rawvideo", "tiles.yuv"], start, end - start)

        def readings(name):
            # Each selected metadata record has one timestamp line and one value.
            with Path(root, name).open(encoding="ascii") as lines:
                for header, value in zip(lines, lines, strict=True):
                    yield int(header.split("pts:")[1].split()[0]), float(value.split("=")[1])

        keys = {ms for ms, _ in readings("keys")}
        changes = dict(readings("changes"))
        with Path(root, "tiles.yuv").open("rb") as stream:
            rows = [[ms + round(start * 1000), ms in keys, max(score, onset), max(changes[ms], change)]
                    for (ms, score), (onset, change) in zip(readings("cuts"), _visual_changes(stream), strict=True)]
    return json.dumps(rows, separators=(",", ":")).encode()


def _timeline(store, clip, data, start, end):
    """Cache time and change data separately from the sampling choices."""
    segments, rows = [], []
    while start < end:
        stop = min(start + CHUNK, end)
        index = transform(
            store, clip.id, "video_timeline", dict(start=start, end=stop, version=2), "timeline.json",
            lambda: _scan(data, start, stop), mime="application/json",
        )
        block = json.loads(store.read(index.id))
        segments.append((start, stop, len(rows), len(block)))
        rows.extend(block)
        start = stop
    if not rows:
        raise ToolFailure("no_frames", "No decoded frames in this interval.")
    return segments, rows


def _spread(items, count):
    """Keep both ends when reducing a set of ordered candidates."""
    if len(items) <= count:
        return items
    if count <= 1:
        return items[:count]
    return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]


def _limited_survey(rows, chosen, limit):
    """Split an explicitly constrained automatic view between time coverage and changes.

    Keep the ends when possible. Use the strongest change in each temporal
    region, then spread the remaining slots over the original schedule.
    """
    times = _spread(chosen, max(1, (limit + 1) // 2))
    selected = set(times)
    remaining = limit - len(selected)
    if not remaining:
        return times
    changes = {}
    for index in chosen:
        if index in selected:
            continue
        _, _, cut, movement = rows[index]
        region = index * remaining // len(rows)
        strength = max(cut, movement)
        if strength >= 0.5 and (region not in changes or strength > changes[region][0]):
            changes[region] = strength, index
    selected.update(index for _, index in changes.values())
    selected.update(_spread([i for i in chosen if i not in selected], limit - len(selected)))
    return sorted(selected)


def _automatic_rate(rows, duration, comparison):
    """Estimate a baseline density from accumulated change, excluding cuts.

    Mean absolute differences are percentages. Sublinear growth keeps camera
    noise or a fast pan from consuming the entire budget. Keep a periodic
    check in quiet shots, and more context for comparisons than an overview.
    """
    movement = sum(change for _, _, score, change in rows if score < CUT_SCORE)
    density = max(0.25, math.sqrt(movement / (32 * duration)))
    if comparison in ("fine_distinctions", "across_scenes"):
        density *= 1.25
    return min(len(rows) / duration, max(2 / duration, density))


def _choose(rows, start, end, fps, strategy, limit, seed, *, report=None):
    """Keep the requested grid first, then add changes and their temporal context."""
    times = [r[0] for r in rows]
    cuts = [i for i, row in enumerate(rows) if row[2] >= CUT_SCORE]
    span = end - start
    count = min(len(rows), max(1, math.ceil(round(span * fps, 9))))

    def at(ms):
        return min(len(rows) - 1, bisect_left(times, round(ms, 6)))

    if strategy == "keyframes":
        anchors = [i for i, row in enumerate(rows) if row[1]]
        if not anchors:
            raise ToolFailure("no_frames", "No encoded keyframe in this interval. Try uniform sampling.")
    elif strategy == "shots":
        boundaries = sorted({0, *cuts, len(rows)})
        anchors = [(a + b) // 2 for a, b in zip(boundaries, boundaries[1:])]
    elif strategy == "random":
        rng = random.Random(seed)
        bins = min(count, limit)
        anchors = sorted({at(1000 * (start + span * (i + rng.random()) / bins)) for i in range(bins)})
    elif count == len(rows):
        anchors = list(range(len(rows)))
    else:
        anchors = sorted({at(1000 * (start + i / fps)) for i in range(count)})

    picked = set(_spread(anchors, limit))
    if report is not None:
        report.update(baseline=len(anchors), baseline_kept=len(picked),
                      budget_limited=len(anchors) > limit or (strategy == "random" and count > limit))
    if strategy not in ("adaptive", "scenes"):
        return sorted(picked)

    def include(indices):
        candidates = sorted(set(indices) - picked)
        if report is not None and len(candidates) > limit - len(picked):
            report["budget_limited"] = True
        picked.update(_spread(candidates, limit - len(picked)))

    include([0, len(rows) - 1])
    include(cuts)
    if strategy == "adaptive":
        # Sample both sides of a transition. A short shot retains its own
        # interior, even when it fits entirely between baseline instants.
        radius = min(500, 500 / fps)
        boundaries = sorted({0, *cuts, len(rows)})
        neighbors = []
        peaks = {}
        onsets = {}
        for left, right in zip(boundaries, boundaries[1:]):
            if left:
                neighbors.append(min(right - 1, at(times[left] + radius)))
            if right < len(rows):
                neighbors.append(max(left, min(right - 1, at(times[right] - radius))))
            for i in range(left + 1, right):
                # Compare motion locally so activity in one scene cannot hide
                # a short event elsewhere. Skip sub-percent compression noise.
                if rows[i][3] < 0.5 or i in picked:
                    continue
                phase = (times[i] / 1000 - start) * fps
                cell = int(phase)
                # The strongest onset may differ from the most active instant.
                # Keep the first edge of a tied pair even when the return to
                # the previous state falls closer to the center of the gap.
                onset = rows[i][2]
                if onset >= 0.5 and (cell not in onsets or onset > onsets[cell][0]):
                    onsets[cell] = (onset, i)
                # With steady motion prefer the middle of the gap. A strong
                # transient can still win even if it is near a grid point.
                score = rows[i][3] * (0.25 + min(phase - cell, cell + 1 - phase))
                if cell not in peaks or score > peaks[cell][0]:
                    peaks[cell] = (score, i)
        include(i for _, i in onsets.values())
        include(neighbors)
        include(i for _, i in peaks.values())
    return sorted(picked)


def _sample_images(store, clip, data, segments, rows, selected, bounds):
    """Reuse each source instant at the requested resolution. Decode cache misses in batches."""
    def address(ms):
        return dict(parent_id=clip.id, operation="video_frame", params=dict(milliseconds=ms, bounds=bounds),
                    name=f"frames/{ms}.jpg", mime="image/jpeg")

    ids = {}
    for start, end, offset, length in segments:
        missing = []
        for index in selected:
            if not offset <= index < offset + length:
                continue
            ms = rows[index][0]
            if cached := store.lookup_derived(**address(ms)):
                ids[ms] = cached.id
            else:
                missing.append(index - offset)
        for first in range(0, len(missing), DECODE_BATCH_SIZE):
            batch = missing[first:first + DECODE_BATCH_SIZE]
            expr = "+".join(f"eq(n,{i})" for i in batch)
            decoded = _sample(data, start, end, expr, len(batch), bounds=bounds)
            for ms, jpeg in decoded.items():
                ids[ms] = store.save_derived(**address(ms), data=jpeg).id
    if not ids:
        raise ToolFailure("no_frames", "No selected frames decoded. Try a wider interval.")
    image_ids = {ms / 1000: ids[ms] for ms in sorted(ids)}
    return _StoredFrames(store, image_ids), image_ids


def sample_video(store, clip, *, start=0.0, end=None, fps=None, strategy="adaptive",
                 detail="preview", seed=0, timestamps=None, individual=False, priority_times=(),
                 image_budget=None, comparison=None) -> VideoSample:
    """Inspect [start, end) at a requested density. There is no default frame cap.

    Adaptive and scene surveys may add frames beyond the regular grid. Keyframes
    follow the codec's timestamps. Random samples repeat for the same integer seed.
    Supply exact timestamps from an earlier survey to recheck those frames alone.
    An optional cap permits controlled comparisons of different sampling budgets.
    """
    if strategy not in STRATEGIES or detail not in IMAGE_BOUNDS or type(seed) is not int:
        raise ValueError("Choose a sampling strategy, detail level and integer seed.")
    if image_budget is not None and (type(image_budget) is not int or image_budget < 1):
        raise ValueError("Provide a positive image budget.")
    data, info, duration, start, end = _window(store, clip, start, end, 1 if fps is None else fps, "uniform")
    segments, rows = _timeline(store, clip, data, start, end)
    limit, bounds = image_budget or len(rows), IMAGE_BOUNDS[detail]
    rate = fps
    if rate is None:
        rate = _automatic_rate(rows, end - start, comparison) if strategy == "adaptive" else 1
    coverage = dict(requested_fps=fps, image_budget=image_budget, budget_limited=False)
    requested_revisits = {t for t in priority_times if start <= t < end}
    if timestamps is None:
        chosen = _choose(rows, start, end, rate, strategy, len(rows), seed, report=coverage)
        coverage["selected_before_limit"] = len(chosen)
        if len(chosen) > limit:
            if strategy == "adaptive" and fps is None:
                chosen = _limited_survey(rows, chosen, limit)
                grid = _choose(rows, start, end, rate, "uniform", len(rows), seed)
                coverage["baseline_kept"] = len(set(grid).intersection(chosen))
            else:
                chosen = _choose(rows, start, end, rate, strategy, limit, seed, report=coverage)
            coverage["budget_limited"] = True
        if requested_revisits:
            pinned = {i for i, row in enumerate(rows) if row[0] / 1000 in requested_revisits}
            if len(pinned) > limit:
                raise ValueError("Too many cited frames for a single view.")
            others = [i for i in chosen if i not in pinned]
            chosen = sorted(pinned.union(_spread(others, limit - len(pinned))))
    else:
        requested = set(timestamps)
        if any(t < start or t >= end for t in requested):
            raise ValueError("Exact times must be at or after start and strictly before end. "
                             "Use end null to include the last requested instant.")
        chosen = [i for i, row in enumerate(rows) if row[0] / 1000 in requested]
        if not 0 < len(chosen) <= limit or len(chosen) != len(requested):
            raise ValueError("Request existing presentation times within the frame budget.")
        strategy = "recheck"
    frames, image_ids = _sample_images(store, clip, data, segments, rows, chosen, bounds)
    expected = {rows[i][0] / 1000 for i in chosen}
    if set(frames) != expected:
        raise ToolFailure("decode_mismatch", "The decoder did not return the selected presentation times.")
    individual = individual or detail == "detail"
    pages = None if individual else [("image/jpeg", page) for page in contact_sheets(frames, height=bounds[1])]
    picture_count = len(frames) if individual else len(pages)
    gaps = sorted(zip([start, *frames], [*frames, end]), key=lambda pair: pair[0] - pair[1])
    left, right = gaps[0]
    keys = {r[0] for r in rows if r[1]}
    cuts = {r[0] for r in rows if r[2] >= CUT_SCORE}
    seen = {round(t * 1000) for t in frames}
    stats = dict(start=start, end=end, duration=duration, strategy=strategy, detail=detail, fps=rate, **coverage,
                 decoded=len(rows), sampled=len(frames), images=picture_count, individual=individual,
                 keyframes=len(keys), keys_shown=len(seen & keys), cuts=len(cuts),
                 cuts_shown=len(seen & cuts), max_gap=round(right - left, 3))
    instants = list(frames)
    # Mark likely shot boundaries even when the cut itself could not fit.
    stats["change_times"] = sorted(cut / 1000 for cut in cuts)
    stats["cut_before"] = sorted({instants[i] for cut in cuts
                                  if 0 < (i := bisect_left(instants, cut / 1000)) < len(instants)})
    if requested_revisits:
        stats["revisited"] = sorted(requested_revisits.intersection(frames))
        if missing := requested_revisits.difference(frames):
            stats["missing_revisits"] = sorted(missing)
    times = (", ".join(f"{t:.3f}s" for t in frames) if individual else
             "Separate instants labeled in seconds, left to right then top to bottom.")
    summary = (f"{strategy} · {detail} · {start:.3f}–{end:.3f}s of {duration:.3f}s. "
               f"Scanned {len(rows)} {info.get('video_codec', 'video')} frames locally. "
               f"Shown {len(frames)} frames in {picture_count} images, including "
               f"{stats['keys_shown']}/{len(keys)} encoded keyframes and "
               f"{stats['cuts_shown']}/{len(cuts)} possible cuts. "
               f"Largest gap {left:.3f}–{right:.3f}s ({stats['max_gap']:.3f}s). "
               f"Samples can miss events. {times}")
    return VideoSample(frames, pages, summary, stats, image_ids)
