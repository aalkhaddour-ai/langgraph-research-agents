"""Question-focused readers. Cache reusable inputs, then ask afresh for each query."""

import json
import math
import shutil
import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from zipfile import ZipFile

from PIL import Image, ImageOps

from .storage import transform
from ..memory import Artifact, EvidenceStore
from .failures import ToolFailure

MAX_FRAMES = 16
MAX_SPEECH = 600  # Seconds of mono 16 kHz PCM fit below the transcription upload limit.
FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpeg,mpegts,mp3,wav,aac,flac,ogg"
IMAGE_FORMATS = ("PNG", "JPEG", "GIF", "WEBP", "BMP", "TIFF")
MEDIA_PATH = "/usr/local/bin:/usr/bin:/bin"


def _preview(data: bytes) -> bytes:
    """Keep the upright first frame. Re-encode pixels without copying file metadata."""
    try:
        with Image.open(BytesIO(data), formats=IMAGE_FORMATS) as image:
            if image.width * image.height > 24_000_000 or max(image.size) > 16_384:
                raise ValueError("Image exceeds the pixel limit.")
            image.thumbnail((1600, 1600))
            pixels = ImageOps.exif_transpose(image).convert("RGBA")
            clean = Image.new("RGBA", pixels.size)
            clean.paste(pixels)
            result = BytesIO()
            clean.save(result, "PNG")
            return result.getvalue()
    except (OSError, SyntaxError, Image.DecompressionBombError):
        raise ValueError("Unreadable or unsupported image.") from None


def analyze_image(store, artifact, query, ask) -> str:
    """Ask a fresh vision reader about one image. Animated files use frame one."""
    if not isinstance(query, str) or not query.strip() or artifact.size > 24 * 1024**2:
        raise ValueError("Provide a question and an image of at most 24 MiB.")
    preview = transform(
        store, artifact.id, "image_preview", {"max_side": 1600}, "preview.png",
        lambda: _preview(store.read(artifact.id)), mime="image/png",
    )
    return ask(query, "Still image (first frame only).", [("image/png", store.read(preview.id))])


def _run(data: bytes, root: str, output=None, start=0.0, duration=None) -> bytes:
    """Run a bounded FFmpeg job or probe in a private, disposable working directory.

    Feed a seekable descriptor for videos with a trailing index. The input allows
    no network, paths or playlists. Only our own fixed output names reach FFmpeg.
    """
    source = ["-protocol_whitelist", "fd", "-format_whitelist", FORMATS,
              "-max_streams", "32", "-threads", "1", "-i", "fd:"]
    limits = ["prlimit", "--as=1610612736", "--cpu=30", "--fsize=25165824", "--"]
    if output is None:
        command = ["ffprobe", "-v", "error", "-of", "json", "-show_entries",
                   "stream=codec_type,codec_name,duration,width,height,avg_frame_rate:stream_disposition=attached_pic:"
                   "format=duration", *source]
    else:
        command = [
            "ffmpeg", "-v", "error", "-nostdin", "-max_alloc", "67108864",
            "-filter_threads", "1", "-max_pixels", "24000000",
            "-ss", f"{start:.6f}", "-t", f"{duration:.6f}", *source,
            "-map_metadata", "-1", *output,
        ]
    for program in ("prlimit", command[0]):
        if not shutil.which(program, path=MEDIA_PATH):
            raise ToolFailure(f"missing_{program}", f"Media processing requires {program}.")
    try:
        with TemporaryFile(dir=root) as source_file:
            source_file.write(data)
            source_file.seek(0)
            return subprocess.run(
                [*limits, *command], cwd=root, stdin=source_file, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, check=True, timeout=40,
                env={"PATH": MEDIA_PATH, "OPENBLAS_NUM_THREADS": "1"},
            ).stdout
    except subprocess.TimeoutExpired:
        raise ToolFailure("media_timeout", "Media processing exceeded the time limit.") from None
    except (OSError, subprocess.SubprocessError):
        raise ToolFailure("decode_failed", "Cannot decode this media within the limits.") from None


def _transcript(store, artifact, transcribe, start=0.0, end=None) -> str:
    """Cache speech by exact time range and transcription model, independently of query."""
    if end is not None and end - start > MAX_SPEECH:
        raise ValueError("Select at most 10 minutes of audio per request.")

    def produce() -> bytes:
        # Decode an extra second for a whole recording to detect overlong inputs.
        duration = MAX_SPEECH + 1 if end is None else end - start
        data = store.read(artifact.id)
        if end is None and not probe_media(data)["has_audio"]:
            raise ToolFailure("no_audio", "This file has no audio track.", capabilities=("visual",))
        with TemporaryDirectory() as root:
            _run(data, root, [
                "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "speech.wav",
            ], start, duration)
            audio = Path(root, "speech.wav").read_bytes()
        if not 80 < len(audio) <= MAX_SPEECH * 32_000 + 1024:
            raise ToolFailure("audio_length", "Audio is empty or longer than 10 minutes.")
        text = transcribe(audio, "speech.wav").strip()
        if not text or len(text) > 60_000:
            raise ToolFailure("no_transcript", "No usable speech transcript in this interval.")
        return text.encode("utf-8")

    model = getattr(transcribe, "model_name", None)
    params = {"start": start, "end": end, "model": model if isinstance(model, str) else "default"}
    item = transform(store, artifact.id, "transcribe", params, "transcript.txt", produce, mime="text/plain")
    return store.read(item.id).decode("utf-8")


def analyze_audio(store, artifact, query, ask, transcribe) -> str:
    """Answer from a speech transcript. Nonverbal sounds and speaker identity are unverified."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Provide an audio question.")
    text = _transcript(store, artifact, transcribe)
    return ask(query, "Speech transcript only. Transcription can be inaccurate.\n" + text, [])


def probe_media(data: bytes) -> dict:
    """Inspect audio or video tracks without sampling frames or returning embedded tags."""
    with TemporaryDirectory() as root:
        info = json.loads(_run(data, root))
    # Album artwork is a picture, not a playable video track.
    streams = [s for s in info.get("streams", []) if not s.get("disposition", {}).get("attached_pic")]
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), {})
    if not (video or audio):
        raise ToolFailure("no_tracks", "No audio or video track found.")
    result = dict(has_video=bool(video), has_audio=bool(audio))
    if video.get("codec_name"):
        result["video_codec"] = video["codec_name"]
    if rate := video.get("avg_frame_rate"):
        numerator, _, denominator = rate.partition("/")
        if denominator.isdecimal() and int(denominator) and numerator.isdecimal():
            result["average_fps"] = round(int(numerator) / int(denominator), 3)
    for key in ("width", "height"):
        if video.get(key):
            result[key] = video[key]
    for key, track in (("duration_seconds", video or audio), ("audio_duration_seconds", audio)):
        if not track:
            continue
        for duration in (track.get("duration"), info.get("format", {}).get("duration")):
            if duration and duration != "N/A" and 0 < float(duration) < math.inf:
                result[key] = float(duration)
                break
    return result


def _sample(data, start, end, select, limit, *, bounds=(1024, 1024)) -> dict[int, bytes]:
    """Keep actual presentation times in milliseconds, including after a seek."""
    filters = (f"select='{select}',"
               f"scale='min({bounds[0]},iw)':'min({bounds[1]},ih)':force_original_aspect_ratio=decrease")
    frames = {}
    with TemporaryDirectory() as root:
        _run(data, root, [
            "-map", "0:V:0", "-vf", filters, "-frames:v", str(limit),
            "-threads:v", "1", "-q:v", "3", "-fps_mode", "passthrough",
            "-enc_time_base", "1:1000", "-frame_pts", "1", "%010d.jpg",
        ], start, end - start)
        for frame in sorted(Path(root).glob("*.jpg")):
            # Input seeking makes FFmpeg's output timestamps relative to the chosen start.
            millis = round(start * 1000) + int(frame.stem)
            if start <= millis / 1000 < end:
                frames[millis] = frame.read_bytes()
    return frames


def _frames(data: bytes, start: float, end: float, fps: float, strategy: str) -> bytes:
    """Reserve up to half the image budget for well-separated possible cuts."""
    frames = _sample(data, start, end, f"gte(t,selected_n/{fps:.12f})", MAX_FRAMES)
    if not frames:
        raise ToolFailure("no_frames", "No frames in this interval. Try a wider interval.")
    times = set(frames)
    cuts = {}
    if strategy == "scenes" and len(frames) >= 2:
        limit = len(frames) // 2
        spacing = (end - start) / limit
        # Always emit an anchor. Some FFmpeg versions fail on completely empty outputs.
        select = f"eq(n,0)+gt(scene,0.2)*(eq(selected_n,1)+gte(t-prev_selected_t,{spacing:.6f}))"
        cuts = _sample(data, start, end, select, limit + 1)
        cuts.pop(min(frames), None)
        if cuts:
            # Keep the opening frame, then fill the largest gaps from uniform samples.
            times = {min(frames), *cuts}
            while len(times) < len(frames):
                candidates = sorted(frames.keys() - times)
                times.add(max(candidates, key=lambda t: min(abs(t - s) for s in times)))
            frames.update(cuts)

    result = BytesIO()
    with ZipFile(result, "w") as archive:
        archive.comment = json.dumps(sorted(cuts)).encode()
        for millis in sorted(times):
            archive.writestr(f"{millis}.jpg", frames[millis])
    return result.getvalue()


def _cached_frames(store, artifact, data, start, end, fps, strategy):
    """Share one frame bundle across notebook previews and model queries."""
    rate = min(float(fps), MAX_FRAMES / (end - start))
    params = dict(start=start, end=end, fps=rate, strategy=strategy, limit=MAX_FRAMES)
    item = transform(
        store, artifact.id, "video_frames", params, "frames.zip",
        lambda: _frames(data, start, end, rate, strategy), mime="application/zip",
    )
    with ZipFile(BytesIO(store.read(item.id))) as archive:
        frames = {int(name[:-4]) / 1000: archive.read(name) for name in archive.namelist()}
        return frames, json.loads(archive.comment)


def _frame_notes(frames, cuts, start, end):
    """Report actual frame times and the largest gap for follow-up queries."""
    times = list(frames)
    left, right = max(zip([start, *times], [*times, end]), key=lambda gap: gap[1] - gap[0])
    notes = ["Frame times in image order: " + ", ".join(f"{t:.3f}s" for t in times) + "."]
    if cuts:
        notes.append("Possible scene changes at " + ", ".join(f"{t/1000:.3f}s" for t in cuts) + ".")
    else:
        notes.append("Uniform sampling.")
    notes.append(f"Largest gap {left:.3f}–{right:.3f}s. Samples can miss events.")
    return notes


def _window(store, artifact, start, end, fps, strategy, *, audio_only=False):
    """Validate before decoding, then clamp the requested interval to the source track."""
    if strategy not in ("uniform", "scenes"):
        raise ValueError("Choose uniform or scenes sampling.")
    values = (start, fps) if end is None else (start, fps, end)
    if not all(type(v) in (float, int) and -1e9 < v < 1e9 for v in values):
        raise ValueError("Use finite numeric video times and frame rate.")
    if start < 0 or (end is not None and end <= start) or not 0.001 <= fps <= 30:
        raise ValueError("Use 0 <= start < end and 0.001 to 30 frames per second.")
    data = store.read(artifact.id)
    info = probe_media(data)
    if not audio_only and not info["has_video"]:
        raise ToolFailure("no_video", "No video track found.", capabilities=("audio",))
    if audio_only and not info["has_audio"]:
        raise ToolFailure("no_audio", "This video has no audio track.", capabilities=("visual",))
    length = info.get("audio_duration_seconds" if audio_only else "duration_seconds")
    if length is None:
        raise ToolFailure("unknown_duration", "Media duration unavailable.")
    start = float(start)
    end = length if end is None else min(float(end), length)
    if end <= start or end - start > 3600:
        raise ToolFailure("invalid_window", f"Choose up to one hour within this {length:.3f}s clip.")
    return data, info, length, start, end


def extract_frames(store: EvidenceStore, artifact: Artifact, *, start: float = 0.0,
                   end: float | None = None, fps: float = 0.5,
                   strategy: str = "uniform") -> dict[float, bytes]:
    """Sample a stored clip locally. Return actual timestamps in seconds mapped to JPEG bytes.

    The interval includes start and excludes end. Omit end to sample through the
    end of the clip. Each call spans at most one hour and yields up to 16 frames.
    Choose a shorter interval for denser sampling or "scenes" to include likely cuts.
    The agent can reuse these frames from the evidence store without resampling.
    """
    data, _, _, start, end = _window(store, artifact, start, end, fps, strategy)
    frames, _ = _cached_frames(store, artifact, data, start, end, fps, strategy)
    return frames


def analyze_video(store, artifact, query, ask, transcribe, *,
                  start=0.0, end=None, fps=0.5, mode="visual", strategy="uniform",
                  audio_artifact: Artifact | None = None) -> str:
    """Inspect [start, end) in seconds, optionally with a separate track on the same timeline.

    This single-pass helper also serves audio-only requests from the video agent.
    For adaptive visual inspection with follow-ups use tools.video.analyze_video.
    Audio mode also accepts a standalone audio file as the main artifact.
    """
    if not isinstance(query, str) or not query.strip() or mode not in ("visual", "audio", "both"):
        raise ValueError("Provide a video question and choose visual, audio or both.")
    if mode == "audio" and audio_artifact is not None:
        artifact = audio_artifact
    data, info, length, start, end = _window(
        store, artifact, start, end, fps, strategy, audio_only=mode == "audio",
    )
    audio = audio_artifact or artifact
    sound = probe_media(store.read(audio.id)) if mode == "both" and audio.id != artifact.id else info
    audio_end = min(end, sound.get("audio_duration_seconds", end))
    if mode != "visual" and sound["has_audio"] and audio_end - start > MAX_SPEECH:
        raise ToolFailure("audio_length", "Select at most 10 minutes of audio per request.")

    kind = "Audio" if mode == "audio" else "Video"
    notes = [f"{kind} interval {start:.3f}–{end:.3f}s of {length:.3f}s."]
    images = []
    if mode != "audio":
        frames, cuts = _cached_frames(store, artifact, data, start, end, fps, strategy)
        images = [("image/jpeg", jpeg) for jpeg in frames.values()]
        notes.extend(_frame_notes(frames, cuts, start, end))
    speech = ""
    if mode != "visual":
        if not sound["has_audio"]:
            notes.append("No audio track.")
        elif audio_end <= start:
            notes.append(f"Audio ends at {audio_end:.3f}s before the selected interval.")
        else:
            text = _transcript(store, audio, transcribe, start, audio_end)
            if mode == "both":
                notes.append(f"Audio interval {start:.3f}–{audio_end:.3f}s.")
            speech = "\nSpeech transcript (no word timestamps):\n" + text
    coverage = " ".join(notes)
    answer = ask(query, coverage + speech, images)
    if answer.strip().upper().startswith("NOT_FOUND"):
        raise ToolFailure("no_finding", "No finding in this interval. Try another interval or mode.")
    # Keep the actual coverage visible to the planner even if the answer omits it.
    return coverage + "\n" + answer
