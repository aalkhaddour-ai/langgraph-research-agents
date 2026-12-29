"""Search Brave or Tavily through fixed endpoints with per-request accounting."""

import json
from typing import Literal

import httpx
from bs4 import BeautifulSoup
from pydantic import SecretStr

from . import rate_limits
from .failures import ToolFailure
from ..tracing import expenses
from ..budget import admit_search

_ENDPOINTS = {
    "brave": "https://api.search.brave.com/res/v1/web/search",
    "tavily": "https://api.tavily.com/search",
}


def _quota_wait(headers) -> int:
    """Wait for every exhausted Brave quota, including optional organization limits.

    The three headers align by position. A zero monthly limit is unlimited.
    https://api-dashboard.search.brave.com/documentation/guides/rate-limiting
    """
    columns = [headers.get("X-RateLimit-" + name, "").split(",")
               for name in ("Limit", "Remaining", "Reset")]
    wait = 0
    for row in zip(*columns):
        fields = [value.strip() for value in row]
        if all(v.isascii() and v.isdigit() and len(v) <= 12 for v in fields):
            limit, remaining, reset = map(int, fields)
            if limit > 0 and remaining == 0:
                wait = max(wait, reset)
    return wait


QUOTA_STATUSES = {"tavily": {432, 433}, "brave": {402}}


def _failure_code(response, *, provider: str):
    """Distinguish rejected subscriptions from unrelated request validation errors."""
    status = response.status_code
    if status in QUOTA_STATUSES[provider]:
        return "search_quota"
    if status in (400, 422, 429) and provider == "brave":
        # Brave reports a deleted key as 422 and missing plan access as 400.
        data = bytearray()
        for chunk in response.iter_bytes(8192):
            data.extend(chunk)
            if len(data) > 16384:
                return "http_error"
        try:
            code = json.loads(data)["error"]["code"]
            if status == 429 and code == "QUOTA_LIMITED":
                return "search_quota"
            if code in ("SUBSCRIPTION_TOKEN_INVALID", "OPTION_NOT_IN_PLAN"):
                return "search_auth"
        except (ValueError, KeyError, TypeError, RecursionError):
            pass
    return {401: "search_auth", 403: "search_auth", 429: "rate_limited"}.get(status, "http_error")


def indexed_hits(query: str, key: SecretStr, *, provider: Literal["brave", "tavily"]) -> list[tuple[str, str, str]]:
    """Return title, URL and text for each hit. Never send credentials to a caller-supplied host."""
    endpoint = _ENDPOINTS[provider]
    tavily = provider == "tavily"
    token = key.get_secret_value()
    if not token or token in query or not token.isascii() or not token.isprintable():
        raise ToolFailure("search_auth", "Check the search credential and query.")
    # A deferred request never reached the provider and should not produce a receipt.
    remaining = rate_limits.wait(endpoint, 8)
    status = None
    budget = admit_search()
    record_request = True
    try:
        options = (dict(json={"query": query, "search_depth": "basic", "max_results": 10,
                              "include_answer": False, "include_raw_content": False},
                        headers={"Authorization": "Bearer " + token}) if tavily else
                   dict(params={"q": query, "count": 10, "text_decorations": "false"},
                        headers={"X-Subscription-Token": token, "Accept": "application/json"}))
        with httpx.stream("POST" if tavily else "GET", endpoint, **options,
                          timeout=remaining, follow_redirects=False, trust_env=False) as response:
            status = response.status_code
            pause = rate_limits.note(endpoint, status, response.headers,
                                     quota_wait=_quota_wait(response.headers))
            if status != 200:
                code = _failure_code(response, provider=provider)
                raise ToolFailure(code, f"{provider.title()} Search returned HTTP {status}.",
                                  http_status=status, retryable=code != "search_quota" and (status >= 500 or status in (408, 429)),
                                  retry_after=pause)
            data = bytearray()
            for chunk in response.iter_bytes(65536):
                data.extend(chunk)
                if len(data) > 1_000_000:
                    raise ToolFailure("size_limit", "Search response too large.", http_status=status)
        body = json.loads(data)
        # No web section is a valid empty search response.
        rows = body["results"] if tavily else body.get("web", {"results": []})["results"]
        if not isinstance(rows, list) or "error" in body:
            raise ValueError
        results = []
        for row in rows:
            description = BeautifulSoup(row.get("content" if tavily else "description") or "", "html.parser").get_text(" ")
            hit = row["title"], row["url"], description
            if any(not isinstance(value, str) or token in value for value in hit):
                raise ValueError
            results.append(hit)
        return results
    except ToolFailure as failure:
        # A surrounding batch meter can refuse the send before opening a
        # socket. A network failure without a status still counts as a send.
        if failure.code == "search_allowance" and status is None:
            record_request = False
            if budget is not None:
                budget.reject_search_before_dispatch()
        raise
    except (httpx.HTTPError, OSError):
        raise ToolFailure("network_error", f"{provider.title()} Search unavailable.",
                          retryable=True, http_status=status) from None
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise ToolFailure("invalid_response", "Invalid web search response.", http_status=status) from None
    finally:
        if record_request:
            expenses.append(dict(provider=provider, model=provider + "-web-search", status=status,
                                 searches=1, estimated_usd=None))
