"""Compare sparse and unrestricted event coverage in clips with competing changes.

Generate 24 new clips with six events on each. Keep this stress check separate
from the original agent evaluation. A hit means an event reached the chosen
timestamps. It says nothing about whether a reader would recognize that event.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops

from gaia_agent.memory import EvidenceStore
from gaia_agent.tools.video_sampling import sample_video
from .sampling_study import FPS, HEIGHT, LENGTH, WIDTH, encode

SEEDS = (296, 503, 1671, 2029)
BACKGROUNDS = ("textured", "pan", "distractors")
SIZES = ("small", "large")
CAPS = (2, 6, 12, 24)


def clip(seed, background, size):
    rng = random.Random(seed)
    pattern = Image.new("L", (WIDTH, HEIGHT))
    for y in range(0, HEIGHT, 8):
        for x in range(0, WIDTH, 8):
            pattern.paste(rng.randint(80, 145), (x, y, x + 8, y + 8))
    durations = [1, 1, 2, 3, 5, 8]
    rng.shuffle(durations)
    events = []
    for group, duration in enumerate(durations):
        start = 16 * group + rng.randint(1, 15 - duration)
        side = 2 * rng.randint(5, 10) if size == "small" else 2 * rng.randint(16, 24)
        left, top = rng.randrange(WIDTH - side), rng.randrange(HEIGHT - side)
        plane = rng.choice([0, 1, 2])
        events.append(dict(start=start, stop=start + duration, plane=plane, value=rng.choice([48, 194]),
                           box=[left, top, left + side, top + side]))
    source = bytearray()
    for index in range(LENGTH):
        y = ImageChops.offset(pattern, index * 2, index // 3) if background == "pan" else pattern.copy()
        if background == "distractors" and index % 7 in (2, 3):
            left = (17 * (index // 7)) % (WIDTH - 36)
            y.paste(223, (left, 0, left + 36, HEIGHT))
        planes = [y, Image.new("L", (WIDTH // 2, HEIGHT // 2), 128),
                  Image.new("L", (WIDTH // 2, HEIGHT // 2), 128)]
        for event in events:
            if event["start"] <= index < event["stop"]:
                channel = event["plane"]
                divisor = 2 if channel else 1
                planes[channel].paste(event["value"], tuple(n // divisor for n in event["box"]))
        for plane in planes:
            source.extend(plane.tobytes())
    return encode(source), events


def record(path, limits):
    data = {}
    for seed in SEEDS:
        for background in BACKGROUNDS:
            for size in SIZES:
                name = f"{seed}-{background}-{size}"
                raw, events = clip(seed, background, size)
                views = {}
                with TemporaryDirectory() as root:
                    store = EvidenceStore(root)
                    artifact = store.put("stimulus.mkv", raw, mime="video/x-matroska")
                    options = {str(cap): dict(image_budget=cap) for cap in CAPS}
                    options.update(automatic={}, exhaustive=dict(fps=FPS))
                    if limits:
                        # Do not let a cap alter the schedule of the implementation
                        # that already selected the smaller number of frames.
                        default = sample_video(store, artifact, individual=True)
                        options = {"matched": {} if len(default.frames) == limits[name]
                                   else dict(image_budget=limits[name])}
                    for key, kwargs in options.items():
                        survey = sample_video(store, artifact, individual=True, **kwargs)
                        chosen = [round(timestamp * FPS) for timestamp in survey.frames]
                        if (survey.stats["decoded"] != LENGTH or chosen != sorted(set(chosen))
                                or not all(0 <= n < LENGTH for n in chosen)
                                or len(chosen) > kwargs.get("image_budget", LENGTH)
                                or (key == "exhaustive" and len(chosen) != LENGTH)
                                or (key == "matched" and len(chosen) != limits[name])):
                            raise ValueError(f"Unexpected frame coverage for {name} under {key}")
                        views[key] = dict(chosen=chosen, limited=survey.stats["budget_limited"])
                data[name] = dict(sha256=hashlib.sha256(raw).hexdigest(), events=events, views=views)
    with path.open("x") as stream:
        json.dump(data, stream, sort_keys=True, indent=2)


def pairs(old, new):
    if not old or old.keys() != new.keys():
        raise ValueError("Mismatched clips")
    for name in old:
        a, b = old[name], new[name]
        if (a["sha256"] != b["sha256"] or a["events"] != b["events"]
                or a["views"].keys() != b["views"].keys()):
            raise ValueError("Unpaired source or cap")
        yield name, a, b


def compare(old, new):
    counts = {}
    for name, a, b in pairs(old, new):
        for cap, prior in a["views"].items():
            row = counts.setdefault(cap, Counter())
            current = b["views"][cap]
            row["clips"] += 1
            row["old_frames"] += len(prior["chosen"])
            row["new_frames"] += len(current["chosen"])
            row["limited_clips"] += current["limited"]
            for event in a["events"]:
                times = set(range(event["start"], event["stop"]))
                before, after = [bool(times.intersection(view["chosen"])) for view in (prior, current)]
                row["events"] += 1
                row["old_hits"] += before
                row["new_hits"] += after
                row["lost"] += before and not after
                row["gained"] += after and not before
                row["short_events"] += len(times) == 1
                row["short_old"] += len(times) == 1 and before
                row["short_new"] += len(times) == 1 and after
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("record")
    run.add_argument("destination", type=Path)
    run.add_argument("--match", type=Path, nargs=2, metavar=("OLD", "NEW"))
    score = commands.add_parser("compare")
    score.add_argument("sources", type=Path, nargs=2)
    args = parser.parse_args()
    if args.command == "record":
        limits = {}
        if args.match:
            for name, old, new in pairs(*(json.loads(path.read_text()) for path in args.match)):
                limits[name] = min(len(x["views"]["automatic"]["chosen"]) for x in (old, new))
        record(args.destination, limits)
    else:
        print(json.dumps(compare(*(json.loads(path.read_text()) for path in args.sources)), indent=2))


if __name__ == "__main__":
    main()
