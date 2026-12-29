"""Offline sampling sensitivity study. Run the same script against each checkout.

Measure whether an event reaches an inspected image, independent of inference.
No reference, model or agent is involved. Keep this post-baseline experiment
separate from the frozen benchmark and its predeclared scoring rules.
"""

import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from gaia_agent.memory import EvidenceStore
from gaia_agent.tools.video_sampling import sample_video

WIDTH, HEIGHT, FPS, LENGTH = 144, 96, 12, 96
LIMITS = (2, 3, 6, 12, 24, None)
KINDS = ("luma", "chroma", "local", "moving_background", "static", "jitter")
SEEDS = (13, 57, 91)


def clip(kind: str, seed: int, duration: int) -> tuple[bytes, set[int]]:
    """Create and verify lossless YUV clips with varying placement and contrast."""
    rng = random.Random(seed)
    start = rng.randrange(3, LENGTH - duration - 3)
    target = set(range(start, start + duration)) if kind not in {"static", "jitter"} else set()
    y_size = WIDTH * HEIGHT
    start_x, start_y = rng.randrange(WIDTH // 2 - 12), rng.randrange(HEIGHT // 2 - 12)
    foreground = rng.choice([45, 196])
    source = bytearray()
    for instant in range(LENGTH):
        luma = 180 if kind == "luma" and instant in target else 106
        if kind == "jitter":
            luma += rng.choice([-1, 0, 1])
        y = bytearray([luma]) * y_size
        if kind == "moving_background":
            offset = instant * 3 % (WIDTH - 16)
            for row in range(HEIGHT):
                y[row * WIDTH + offset:row * WIDTH + offset + 16] = bytes([162]) * 16
        u = bytearray([122]) * (y_size // 4)
        if instant in target and kind == "chroma":
            u[:] = bytes([foreground]) * len(u)
        if instant in target and kind in ("local", "moving_background"):
            for row in range(start_y, start_y + 12):
                offset = row * WIDTH // 2 + start_x
                u[offset:offset + 12] = bytes([foreground]) * 12
        source.extend(y + u + bytes([138]) * (y_size // 4))
    return encode(source), target


def encode(source: bytes | bytearray) -> bytes:
    """Keep clip content identical across samplers and verify lossless reconstruction."""
    ffmpeg = ["ffmpeg", "-v", "error", "-threads", "1"]
    with TemporaryDirectory() as root:
        subprocess.run(
            [*ffmpeg, "-f", "rawvideo", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-pix_fmt", "yuv420p",
             "-i", "pipe:0", "-threads", "1", "-c:v", "ffv1", "-fflags", "+bitexact", "stimulus.mkv"],
            cwd=root, input=source, capture_output=True, timeout=15, check=True)
        encoded = Path(root, "stimulus.mkv").read_bytes()
    decoded = subprocess.run(
        [*ffmpeg, "-i", "pipe:0", "-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1"],
        input=encoded, capture_output=True, timeout=15, check=True).stdout
    if decoded != source:
        raise ValueError("Clip verification failed")
    return encoded


def record(destination: Path):
    rows = []
    for seed in SEEDS:
        for kind in KINDS:
            for duration in ((0,) if kind in {"static", "jitter"} else (1, 9)):
                data, target = clip(kind, seed, duration)
                with TemporaryDirectory() as root:
                    store = EvidenceStore(root)
                    artifact = store.put("stimulus.mkv", data, mime="video/x-matroska")
                    for limit in LIMITS:
                        options = {} if limit is None else dict(image_budget=limit)
                        survey = sample_video(store, artifact, individual=True, **options)
                        chosen = [round(timestamp * FPS) for timestamp in survey.frames]
                        if survey.stats["decoded"] != LENGTH or (limit and len(chosen) > limit):
                            raise ValueError("Sampling bounds violated")
                        rows.append(dict(kind=kind, seed=seed, duration=duration, limit=limit,
                                         sha256=hashlib.sha256(data).hexdigest(), target=sorted(target),
                                         chosen=chosen, hit=bool(target.intersection(chosen)) if target else None,
                                         limited=survey.stats["budget_limited"], transitions=survey.stats["cuts"]))
    with destination.open("x", encoding="utf-8") as report:
        json.dump(rows, report, indent=2)


def compare(original: Path, candidate: Path):
    baseline, current = [json.loads(path.read_text()) for path in (original, candidate)]
    for old, new in zip(baseline, current, strict=True):
        if any(old[key] != new[key] for key in ("kind", "seed", "duration", "limit", "sha256", "target")):
            raise ValueError("Different stimuli or limits")
    for cap in LIMITS:
        pairs = [(old, new) for old, new in zip(baseline, current) if old["limit"] == cap and old["target"]]
        same = [(old, new) for old, new in pairs if len(old["chosen"]) == len(new["chosen"])]
        print(json.dumps(dict(limit=cap, samples=len(pairs), equal_samples=len(same),
                              old_hits=sum(o["hit"] for o, _ in pairs), new_hits=sum(n["hit"] for _, n in pairs),
                              old_images=sum(len(o["chosen"]) for o, _ in pairs),
                              new_images=sum(len(n["chosen"]) for _, n in pairs),
                              equal_old_hits=sum(o["hit"] for o, _ in same),
                              equal_new_hits=sum(n["hit"] for _, n in same),
                              old_only=sum(o["hit"] and not n["hit"] for o, n in pairs),
                              new_only=sum(n["hit"] and not o["hit"] for o, n in pairs))))
    for rows in (baseline, current):
        controls = [row for row in rows if not row["target"] and row["limit"] is None]
        print("Controls with detected transitions", sum(bool(row["transitions"]) for row in controls),
              "of", len(controls))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.compare:
        compare(args.compare, args.path)
    else:
        record(args.path)
