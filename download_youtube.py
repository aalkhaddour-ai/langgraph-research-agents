#!/usr/bin/env python3
"""Export a public YouTube video, MP3 or timestamped JPEGs without a model call.

The manual video notebook and this exporter share a cache outside agent runs.
Other quality limits get separate cache keys and output names.
"""

import argparse
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

from gaia_agent import config
from gaia_agent.memory import EvidenceStore, LoadResult
from gaia_agent.tools import media, sources
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.storage import transform
from gaia_agent.tools.tracks import acquire_tracks, youtube_url


def _quality(value: str) -> int | None:
    """Translate the CLI's best option into an uncapped height."""
    if value == "best":
        return None
    height = int(value)
    if height < 1:
        raise argparse.ArgumentTypeError("Choose a positive height or best.")
    return height


def _mp3(data: bytes) -> bytes:
    """Encode the first audio track through the same restricted FFmpeg input as the agent."""
    duration = media.probe_media(data).get("audio_duration_seconds")
    if not duration:
        raise ToolFailure("no_audio", "No audio track with a known duration.")
    if duration * 24_000 > sources.MAX_BYTES:  # 192 kilobits per second.
        raise ToolFailure("size_limit", "The MP3 would exceed the download size limit.")
    with TemporaryDirectory() as root:
        return media._run(data, root, [
            "-map", "0:a:0", "-c:a", "libmp3lame", "-b:a", "192k", "-f", "mp3", "pipe:1",
        ], duration=duration)


def _save(path: Path, data: bytes) -> None:
    """Create each export exclusively so a second run cannot overwrite a user's files."""
    try:
        with path.open("xb") as target:
            target.write(data)
    except FileExistsError:
        print("Skipped existing file →", path)
    else:
        print("Saved →", path)


def _export(args) -> None:
    """Canonicalize before fetching. Only the validated video ID identifies local exports."""
    url = youtube_url(args.url)
    if not url:
        raise ToolFailure("invalid_url", "Provide a public HTTPS YouTube video URL.")
    stem = url.rsplit("=", 1)[1]
    directory = args.output.expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    store = EvidenceStore(config.RESULTS_DIR / "evidence")
    if args.audio:
        track, _ = acquire_tracks(store, url, "audio")
        mp3 = transform(store, track.id, "mp3", {"kbps": 192}, f"{stem}.mp3",
                           lambda: _mp3(store.read(track.id)), mime="audio/mpeg")
        _save(directory / mp3.name, store.read(mp3.id))
        return

    variant = None if args.quality == 720 else f"video-{args.quality or 'best'}"
    def recording():
        data, name, mime = sources.fetch_youtube(url, "both", quality=args.quality)
        return LoadResult(data=data, name=name, mime=mime)

    clip = store.acquire(url, recording, variant=variant)
    if variant:
        stem += f".{args.quality or 'best'}"
    _save(directory / (stem + Path(clip.name).suffix), store.read(clip.id))
    if args.frames:
        start, end = args.frames
        frames = media.extract_frames(store, clip, start=start, end=end, fps=args.fps or 0.5)
        for seconds, jpeg in frames.items():
            _save(directory / f"{stem}.{seconds:.3f}s.jpg", jpeg)


def main(argv=None) -> None:
    """Check all options before downloading a single recording."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Quoted YouTube video URL")
    parser.add_argument("-o", "--output", type=Path, default=Path("."), help="Export directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("-a", "--audio", action="store_true", help="Export only MP3 at 192 kb/s")
    group.add_argument("-q", "--quality", type=_quality, default=720,
                       help="Maximum height (default 720) or best")
    parser.add_argument("--frames", nargs=2, type=float, metavar=("START", "END"),
                        help="Also save up to 16 JPEGs in this interval in seconds")
    parser.add_argument("--fps", type=float, help="Requested frames per second (default 0.5)")
    args = parser.parse_args(argv)
    if args.frames:
        start, end = args.frames
        if args.audio or not (0 <= start < end < 1e9 and end - start <= 3600):
            parser.error("--frames requires video and a valid interval of up to one hour.")
    if args.fps is not None and (not args.frames or not 0.001 <= args.fps <= 30):
        parser.error("Use --fps with --frames and a rate between 0.001 and 30.")
    try:
        _export(args)
    except ToolFailure as failure:
        parser.exit(1, f"[{failure.code}] {failure}\n")
    except ValueError:
        parser.exit(1, "Invalid source or media. Check the YouTube URL.\n")
    except (OSError, sqlite3.Error):
        parser.exit(1, "Could not read the cache or write the requested files.\n")


if __name__ == "__main__":
    main()
