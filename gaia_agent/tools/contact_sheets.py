"""Pack local FFmpeg samples into timestamped JPEGs for the notebook and video reader."""

from io import BytesIO
from math import ceil
from collections.abc import Mapping

from PIL import Image, ImageDraw

# Frame height -> width, columns, rows, caption height. Both grids fit in 1280 px.
_LAYOUTS = {180: (320, 4, 4, 28), 360: (640, 2, 3, 40)}


def sheet_labels(frames, height):
    """Pair every image with its actual times in reading order."""
    _, columns, rows, _ = _LAYOUTS[height]
    capacity = rows * columns
    times = [f"{t:.3f}s" for t in sorted(frames)]
    return ["Tile times in order: " + ", ".join(times[i:i + capacity])
            for i in range(0, len(times), capacity)]


def contact_sheets(frames: Mapping[float, bytes], *, height: int = 180) -> list[bytes]:
    """Lay out actual presentation times left to right, then top to bottom.

    Use 180 for a 16-frame overview or 360 for six larger views per page.
    Center each frame at its original aspect ratio. Captions sit below the
    picture so they leave subtitles and objects at the edges visible.
    """
    if type(height) is not int or height not in _LAYOUTS:
        raise ValueError("Choose a frame height of 180 or 360.")
    width, columns, rows, caption = _LAYOUTS[height]
    capacity = columns * rows
    stride = height + caption
    samples = sorted(frames)
    sheets = []
    for start in range(0, len(samples), capacity):
        page = samples[start:start + capacity]
        # Drop unused rows and columns on a short final sheet.
        used_rows = ceil(len(page) / columns)
        used_columns = ceil(len(page) / used_rows)
        sheet = Image.new("RGB", (used_columns * width, used_rows * stride), "#11151b")
        draw = ImageDraw.Draw(sheet)
        for index, seconds in enumerate(page):
            row, col = divmod(index, used_columns)
            cx, top = col * width + width // 2, row * stride
            with Image.open(BytesIO(frames[seconds]), formats=("JPEG",)) as frame:
                # Leave a gutter so adjacent shots cannot read as a single wide scene.
                frame.thumbnail((width - 10, height), Image.Resampling.LANCZOS)
                sheet.paste(frame, (cx - frame.width // 2, top + (height - frame.height) // 2))
            draw.text((cx, top + height + caption // 2), f"{seconds:.3f} s",
                      anchor="mm", fill="white", font_size=caption - 8)
        output = BytesIO()
        sheet.save(output, "JPEG", quality=90)
        sheets.append(output.getvalue())
    return sheets
