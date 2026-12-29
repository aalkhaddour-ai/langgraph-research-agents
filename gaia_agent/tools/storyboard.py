"""Use public video preview sheets as sparse visual evidence, independently of playback."""

import json
import re
from io import BytesIO
from urllib.parse import urlsplit
from zipfile import ZipFile, ZipInfo

from PIL import Image

from ..benchmark.integrity import SourceViolation, check_search, check_source
from ..memory import Artifact, EvidenceStore, LoadResult
from .failures import ToolFailure
from .sources import _video_id, _youtube_output
from .webpage import download

MAX_SHEETS = 4
MAX_PIXELS = 4_000_000
LIMITS = (
    "Sparse YouTube storyboard samples only, without audio. Times are approximate. "
    "These thumbnails may miss events and cannot verify exhaustive claims."
)


def _check_url(url: str, video_id: str) -> None:
    """Keep the original sheet and every redirect on the same video's preview path."""
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https" or parsed.netloc.lower() != "i.ytimg.com" or parsed.fragment
        or not re.fullmatch(rf"/sb/{video_id}/(?:[\w-]+/)*[\w-]+(?:\.(?:jpe?g|webp))?",
                            parsed.path, re.ASCII)
    ):
        raise ToolFailure("access_denied", "Unsupported storyboard destination.")


def _usable(fmt: dict) -> bool:
    """Bound the number of cells, pixels and timeline values before any download."""
    if fmt.get("protocol") != "mhtml" or not fmt.get("fragments"):
        return False
    sizes = [fmt.get(k) for k in ("width", "height", "columns", "rows")]
    if any(type(n) is not int or not 1 <= n <= 4096 for n in sizes):
        return False
    width, height, columns, rows = sizes
    fps = fmt.get("fps")
    durations = [piece.get("duration") for piece in fmt["fragments"]]
    return (
        columns * rows <= 100 and max(width * columns, height * rows) <= 4096
        and width * height * columns * rows <= MAX_PIXELS
        and type(fps) in (float, int) and 0.00001 <= fps <= 60
        and all(type(d) in (float, int) and 0 < d <= 86400 for d in durations)
    )


def _sheet(url: str, video_id: str, fmt: dict, count: int) -> tuple[bytes, int]:
    """Decode a bounded, static image and re-encode only pixels, stripping metadata."""
    _check_url(url, video_id)
    data, _, mime = download(
        url, limit=2_000_000, timeout=15, check_url=lambda target: _check_url(target, video_id)
    )
    if mime.partition(";")[0].lower() not in {"image/jpeg", "image/webp"}:
        raise ToolFailure("unsupported_format", "Expected a JPEG or WebP preview sheet.")
    cols = fmt["columns"]
    # YouTube may omit whole rows of unused cells from the final image.
    used_rows = (count + cols - 1) // cols
    sizes = {(cols * fmt["width"], rows * fmt["height"]) for rows in (fmt["rows"], used_rows)}
    with Image.open(BytesIO(data), formats=("JPEG", "WEBP")) as image:
        if image.size not in sizes or getattr(image, "is_animated", False):
            raise ToolFailure("invalid_response", "Preview dimensions differ from the grid.")
        clean = Image.new("RGB", image.size)
        clean.paste(image.convert("RGB"))
        output = BytesIO()
        clean.save(output, "JPEG", quality=92)
        return output.getvalue(), image.height // fmt["height"]


def _load(video_id: str) -> bytes:
    """Cache only cleaned sheets and their timing, never the temporary signed links."""
    try:
        info = json.loads(_youtube_output(video_id, storyboard=True))
        status = info["status"]
        if status["id"] != video_id or status["availability"] != "public" or status.get("is_live"):
            raise ToolFailure("access_denied", "Expected a public, recorded video.")
        options = [fmt for fmt in info["formats"] if _usable(fmt)]
        if not options:
            raise ToolFailure("storyboard_unavailable", "No supported public preview sheets.")
        fmt = max(options, key=lambda f: f["width"] * f["height"])
        rows, cols, fps = fmt["rows"], fmt["columns"], fmt["fps"]
        pieces = fmt["fragments"]
        # Spread a small image budget over the timeline, including the last sheet.
        selected = {round(i * (len(pieces) - 1) / (MAX_SHEETS - 1)) for i in range(MAX_SHEETS)}
        notes = [
            LIMITS, "Read left to right, then top to bottom. "
            f"Allow approximately {1 / fps:.3f}s per thumbnail.",
        ]
        result = BytesIO()
        start = 0.0
        with ZipFile(result, "w") as archive:
            for index, piece in enumerate(pieces):
                end = start + piece["duration"]
                if index in selected:
                    count = rows * cols
                    if index == len(pieces) - 1:
                        count = min(count, max(1, round(piece["duration"] * fps)))
                    image, actual_rows = _sheet(piece["url"], video_id, fmt, count)
                    archive.writestr(ZipInfo(f"{index}.jpg"), image)
                    notes.append(f"Sheet {index + 1} of {len(pieces)} spans {start:.3f}–{end:.3f}s. "
                                 f"Grid has {actual_rows} rows and {cols} columns. "
                                 f"Use the first {count} cells only.")
                start = end
            archive.writestr(ZipInfo("coverage.txt"), "\n".join(notes).encode())
        return result.getvalue()
    except (SourceViolation, ToolFailure):
        raise
    except (ValueError, KeyError, TypeError, AttributeError, OSError, SyntaxError,
            RecursionError, Image.DecompressionBombError):
        raise ToolFailure("storyboard_unavailable", "Could not read the public previews.") from None


def read_storyboard(
    store: EvidenceStore, source: str, query: str, ask
) -> tuple[str, Artifact]:
    """Inspect one video's preview sheets or reuse the storyboard artifact by ID."""
    if not isinstance(query, str) or not query.strip():
        raise ToolFailure("invalid_query", "Provide a visual question.")
    if source.startswith("file_"):
        try:
            file = store.get(source)
        except ValueError:
            raise ToolFailure("storyboard_unavailable", "Unknown storyboard ID.") from None
        if not file.source or json.loads(file.parameters).get("variant") != "storyboard":
            raise ToolFailure("unsupported_format", "Expected a stored storyboard ID.")
        check_source(file.source)
    else:
        check_source(source)
        store.loaders.resolve(source)
        video_id = _video_id(source)
        if not video_id:
            raise ToolFailure("unsupported_format", "Provide a public YouTube URL.")
        file = store.acquire(
            f"https://www.youtube.com/watch?v={video_id}", lambda: LoadResult(data=_load(video_id)),
            name=f"storyboards/{video_id}.zip", mime="application/zip", variant="storyboard",
        )
    with ZipFile(BytesIO(store.read(file.id))) as archive:
        notes = archive.read("coverage.txt").decode()
        images = [("image/jpeg", archive.read(n)) for n in archive.namelist() if n.endswith(".jpg")]
    check_search(notes)
    answer = ask(query, notes, images)
    check_search(answer)
    return f"{notes}\n{answer}", file
