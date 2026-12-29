"""Convert one course attachment to a content block for the OpenAI Responses API."""

import base64
from pathlib import Path

from openai import OpenAI

from .course import Task, get_file
from ..tracing.expenses import transcription


def attachment_input(task: Task, client: OpenAI) -> dict:
    """Download only the current file. Keep its bytes in memory for this question."""
    suffix = Path(task.file_name).suffix.lower()
    data = get_file(task)

    if suffix in {".py", ".txt"}:
        # A Python attachment is untrusted source code. Read it without running it.
        text = data.decode("utf-8-sig")
        return {"type": "input_text", "text": f"Attached file ({suffix}):\n{text}"}
    if suffix == ".mp3":
        # The chat model accepts text and images. Transcribe the audio first.
        transcript = transcription(client, "gpt-4o-mini-transcribe", ("audio.mp3", data, "audio/mpeg"))
        return {"type": "input_text", "text": f"Audio transcript:\n{transcript}"}

    # Data URLs carry binary files in the request without a separate upload.
    encoded = base64.b64encode(data).decode("ascii")
    if suffix == ".png":
        return {
            "type": "input_image",
            "image_url": f"data:image/png;base64,{encoded}",
            "detail": "high",
        }
    if suffix == ".xlsx":
        mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        return {
            "type": "input_file",
            "filename": "workbook.xlsx",
            "file_data": f"data:{mime};base64,{encoded}",
        }
    raise ValueError(f"Unsupported attachment type: {suffix}")
