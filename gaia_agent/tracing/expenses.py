"""Append one private usage receipt per local OpenAI call. Never log request bodies.

Standard USD list prices per million tokens, checked against
https://developers.openai.com/api/docs/models/gpt-5.4-mini ,
https://developers.openai.com/api/docs/models/gpt-5.4-nano ,
https://developers.openai.com/api/docs/models/gpt-5.6-luna ,
https://developers.openai.com/api/docs/models/gpt-5.6-terra ,
https://developers.openai.com/api/docs/models/gpt-6.2-sol and
https://developers.openai.com/api/docs/models/gpt-4o-mini-transcribe .
Tool fees are from https://developers.openai.com/api/docs/pricing .
These estimates exclude discounts, tax and any unrevealed tool usage.
"""

import json
import os
import re
import warnings
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Literal

from openai import OpenAIError

LOG = Path(__file__).resolve().parents[2] / "results" / "expenses.jsonl"
OPENAI_HOST = "api.openai.com"
PER_REQUEST_RATE_MODELS = frozenset({"gpt-5.6-luna", "gpt-5.6-terra", "gpt-6.2-sol"})
# USD per million regular input, cached input and output tokens respectively.
TEXT_RATES = {
    "gpt-5.4-mini": (Decimal(".75"), Decimal(".075"), Decimal("4.50")),
    "gpt-5.4-nano": (Decimal(".20"), Decimal(".02"), Decimal("1.25")),
    "gpt-5.6-luna": (Decimal(".20"), Decimal(".02"), Decimal("1.20")),
    "gpt-5.6-terra": (Decimal("2"), Decimal(".20"), Decimal("12")),
    "gpt-6.2-sol": (Decimal("2"), Decimal(".10"), Decimal("10")),
}


def append(row: dict) -> None:
    """One append per receipt, including partial responses. A disk error cannot lose the answer."""
    if os.getenv("SPACE_ID") or os.getenv("GAIA_SPEND_LOG") == "off":
        return
    try:
        LOG.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        receipt = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **row}
        data = (json.dumps(receipt, separators=(",", ":"), allow_nan=False) + "\n").encode()
        flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(LOG, flags, 0o600)
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            # Keep a partial last line from swallowing the next valid receipt.
            if os.fstat(fd).st_size:
                os.lseek(fd, -1, os.SEEK_END)
                if os.read(fd, 1) != b"\n":
                    data = b"\n" + data
            if os.write(fd, data) != len(data):
                raise OSError
        finally:
            os.close(fd)
    except (OSError, ValueError, TypeError):
        warnings.warn("Could not save an expense receipt.", RuntimeWarning, stacklevel=2)


def _cache_write_cost(model, inputs, outputs, cached, writes, details):
    """Price one request before combining receipts. Cache reads and writes never overlap.

    The default cache lifetime is 30 minutes. Some responses report both
    lifetimes explicitly. See https://developers.openai.com/api/docs/guides/prompt-caching .
    """
    if writes is None or cached + writes > inputs or not isinstance(details, dict):
        return None
    short = details.get("ttl_30m_tokens", writes)
    long = details.get("ttl_12h_tokens", 0)
    if any(type(n) is not int or n < 0 for n in (short, long)) or short + long != writes:
        return None
    regular, discounted, generated = TEXT_RATES[model]
    # Long-context pricing applies to the whole request, never to a trial total.
    if inputs > 272_000:
        regular, discounted, generated = regular * 2, discounted * 2, generated * Decimal("1.5")
    ordinary = inputs - cached - writes
    return (regular * (ordinary + Decimal("1.25") * short + Decimal("2.5") * long)
            + discounted * cached + generated * outputs)


def receipt(model: str, usage: dict, *, searches=0, status=200, tier="default", official=True) -> dict:
    """Only numeric usage and known model IDs can reach the ledger.

    Cached tokens are a subset of input. Reasoning tokens already count as
    output. Missing prices and missing usage stay unknown, never silently zero.
    """
    def count(value):
        return value if type(value) is int and value >= 0 else None

    model = model if isinstance(model, str) else ""
    usage = usage if isinstance(usage, dict) else {}
    searches, status = count(searches), count(status)
    name = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model or "")
    counts = usage.get("input_token_details") or usage.get("input_tokens_details") or {}
    counts = counts if isinstance(counts, dict) else {}
    inputs, outputs = count(usage.get("input_tokens")), count(usage.get("output_tokens"))
    cached, audio = count(counts.get("cached_tokens", 0)), count(counts.get("audio_tokens", 0))
    writes = count(counts.get("cache_write_tokens", 0))
    cost = None
    if name not in TEXT_RATES and name != "gpt-4o-mini-transcribe":
        name = "unpriced"
    if (official and tier in (None, "auto", "default") and isinstance(inputs, int) and isinstance(outputs, int)
            and None not in (cached, audio, searches) and 0 <= cached <= inputs and 0 <= audio <= inputs):
        if name in PER_REQUEST_RATE_MODELS:
            details = counts.get("cache_write_tokens_details", {})
            cost = _cache_write_cost(name, inputs, outputs, cached, writes, details)
        elif name in TEXT_RATES:
            regular, discounted, generated = TEXT_RATES[name]
            cost = (inputs - cached) * regular + cached * discounted + outputs * generated
        elif name == "gpt-4o-mini-transcribe" and "audio_tokens" in counts:
            cost = (inputs - audio) * Decimal("1.25") + audio * 3 + outputs * 5
    return dict(provider="openai" if official else "custom", model=name, status=status,
                input_tokens=inputs, cached_tokens=cached, cache_write_tokens=writes,
                audio_tokens=audio, output_tokens=outputs, searches=searches,
                estimated_usd=float(cost / 1_000_000 + Decimal(".01") * searches) if cost is not None else None)


def _failure(row: dict, operation: Literal["responses", "transcription"], response, code) -> None:
    """Keep only fixed diagnostics. A 503 alone does not establish overload."""
    row["operation"] = operation
    if row["provider"] != "openai":
        return
    if code == "server_is_overloaded":
        row["error_code"] = "server_is_overloaded"
    retry = getattr(response, "headers", {}).get("x-should-retry")
    if retry in ("true", "false"):
        row["should_retry"] = retry == "true"


def response_receipt(body: dict, *, status: int, official: bool) -> dict:
    """Meter the returned model and provider tool fees identically in trials and local runs."""
    calls = [item for item in body.get("output") or [] if item.get("type") == "web_search_call"]
    searches = len(calls) if all(item.get("status") == "completed" for item in calls) else None
    return receipt(body.get("model"), body.get("usage") or {}, searches=searches,
                   status=status, tier=body.get("service_tier"), official=official)


def on_response(response) -> None:
    """Meter each returned Responses API reply, including failures and retries."""
    url = response.request.url
    if not url.path.endswith("/responses"):
        return
    official = url.host == OPENAI_HOST
    body = None
    try:
        response.read()
        body = response.json()
        row = response_receipt(body, status=response.status_code, official=official)
    except (ValueError, TypeError, AttributeError):
        row = receipt("", {}, status=response.status_code, official=official)
    if response.status_code >= 400:
        error = body.get("error") if isinstance(body, dict) else None
        _failure(row, "responses", response, error.get("code") if isinstance(error, dict) else None)
    append(row)


def transcription(client, model: str, file) -> str:
    """Transcription responses may omit the model ID, so use the actual requested model."""
    official = getattr(getattr(client, "base_url", None), "host", None) == OPENAI_HOST
    try:
        result = client.audio.transcriptions.create(model=model, file=file)
    except OpenAIError as error:
        row = receipt(model, {}, status=getattr(error, "status_code", None), official=official)
        _failure(row, "transcription", getattr(error, "response", None), getattr(error, "code", None))
        append(row)
        raise
    usage = getattr(result, "usage", None)
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    append(receipt(model, usage if isinstance(usage, dict) else {}, official=official))
    return result.text


def summary(path: Path | None = None) -> dict:
    """Total priced calls only and display any missing data alongside the estimate."""
    path = path or LOG
    total, calls, unknown = Decimal(0), 0, 0
    if path.is_file() and not path.is_symlink():
        with path.open(encoding="utf-8") as ledger:
            for line in ledger:
                calls += 1
                try:
                    amount = json.loads(line).get("estimated_usd")
                except (ValueError, AttributeError):
                    amount = None  # A partially written receipt is unpriced.
                if type(amount) in (float, int) and 0 <= amount < float("inf"):
                    total += Decimal(str(amount))
                else:
                    unknown += 1
    return dict(calls=calls, unpriced=unknown, estimated_usd=float(total))


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2))
