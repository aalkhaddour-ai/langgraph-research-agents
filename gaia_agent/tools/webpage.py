"""Bounded public HTTP downloads and readable page text for the graph's reader."""

import re
import socket
from collections import Counter
from collections.abc import Callable
from email.message import Message
from html.parser import HTMLParser
from io import StringIO
from ipaddress import IPv6Address, ip_address
from time import monotonic
from urllib.parse import unquote, urljoin, urlsplit

import urllib3
from langchain_core.tools import tool

from ..benchmark.integrity import check_search, check_source
from ..memory.authority import check_caller_url
from . import rate_limits
from .failures import ToolFailure

MAX_BYTES = 50_000_000  # Local HTML and text, even when Content-Length is missing.
MAX_CHARS = 60_000  # Model input per page. Label partial coverage explicitly.
PAGE_TYPES = {"text/html", "application/xhtml+xml", "text/plain"}


def _connection(url: str):
    """Resolve each destination once, then connect to a checked IP with the original Host."""
    try:
        page = urlsplit(url)
        port = {"https": 443, "http": 80}.get(page.scheme)
        host = (page.hostname or "").encode("idna").decode("ascii")
        if (
            not port or not host or page.username is not None or page.port not in (None, port)
            or "%" in host or "\\" in host or len(url) > 4096
        ):
            raise ValueError
    except ValueError:
        raise ValueError("Provide a public HTTP(S) URL without credentials or custom ports.") from None

    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    ips = [ip_address(entry[4][0]) for entry in addresses]
    if not ips:
        raise ValueError("No public address found for the webpage.")
    for ip in ips:
        special = isinstance(ip, IPv6Address) and (ip.sixtofour or ip.teredo or ip.is_site_local)
        if not ip.is_global or ip.is_multicast or ip.is_reserved or special:
            raise ValueError("Only public webpage addresses are allowed.")

    # Pin the TCP destination so a second DNS lookup cannot switch to a private address.
    address = str(min(ips, key=lambda ip: ip.version))  # Prefer IPv4 when both are available.
    headers = {
        "Host": f"[{host}]" if ":" in host else host,
        "User-Agent": "LangGraphCourseReader/1.0",
        "Accept-Encoding": "identity",
    }
    if page.scheme == "https":
        pool = urllib3.HTTPSConnectionPool(
            address, headers=headers, server_hostname=host, assert_hostname=host,
            cert_reqs="CERT_REQUIRED",
        )
    else:
        pool = urllib3.HTTPConnectionPool(address, headers=headers)
    # Query strings select a revision, e.g. Wikipedia's oldid. Fragments stay local.
    path = (page.path or "/") + ("?" + page.query if page.query else "")
    return pool, path


def _read_bytes(response, limit: int, deadline: float) -> bytes:
    """Read an uncompressed body within the same budget even without Content-Length."""
    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
        raise ValueError("The page requires an unsupported compression format.")
    if response.length_remaining is not None and response.length_remaining > limit:
        raise ToolFailure("size_limit", "Download too large.")
    data = bytearray()
    while chunk := response.read1(65536, decode_content=False):
        if len(data) + len(chunk) > limit:
            raise ToolFailure("size_limit", "Download too large.")
        if monotonic() > deadline:
            raise ToolFailure("timeout", "Download timed out.", retryable=True)
        data.extend(chunk)
    if not data:
        raise ValueError("Empty download.")
    return bytes(data)


class _PageReader(HTMLParser):
    """Keep the text and optionally score links as they pass, without building a DOM."""

    _SKIP = {"script", "style", "noscript", "template", "svg", "nav", "footer"}
    _VOID = set("area base br col embed hr img input link meta param source track wbr".split())
    _BLOCK = set("title h1 h2 h3 h4 h5 h6 p li br div caption tr".split())

    def __init__(self, on_link: Callable[[str, str], None] | None):
        super().__init__()
        self.on_link = on_link
        self.href = self.label = ""
        self.text = StringIO()
        self.separator = ""
        self.hidden = ""
        self.depth = 0
        self.rows = []  # Cell counts for open rows, including nested tables.

    def handle_starttag(self, tag, attrs):
        if self.depth:
            self.depth += tag == self.hidden
            return
        if tag in self._SKIP or any(key == "hidden" for key, _ in attrs):
            if tag not in self._VOID:
                self.hidden, self.depth = tag, 1
            return
        if tag in self._BLOCK and not self.rows:
            self.separator = "\n"
        if tag == "tr":
            self.rows.append(0)
        elif tag in ("td", "th") and self.rows:
            if self.rows[-1]:
                self.handle_data("|")  # Retain empty cells as adjacent separators.
            self.rows[-1] += 1
        elif tag == "a" and self.on_link:
            self.href, self.label = (dict(attrs).get("href") or "").strip(), ""

    def handle_endtag(self, tag):
        if self.depth:
            self.depth -= tag == self.hidden
            return
        if tag == "tr" and self.rows:
            self.rows.pop()
        if tag in self._BLOCK and not self.rows:
            self.separator = "\n"
        if tag == "a" and self.href:
            self.on_link(self.href, self.label)
            self.href = ""

    def handle_data(self, data):
        if self.depth:
            return
        # Iterate lines, avoiding lists of every line or word in a large archive.
        for line in re.finditer(r"[^\r\n]+", data):
            if line.start() and not self.rows:
                self.separator = "\n"
            value = re.sub(r"\s{2,}|[^\S ]", " ", line[0]).strip()
            if value:
                if self.text.tell():
                    self.text.write(self.separator)
                self.text.write(value)
                self.separator = " "
                if self.href and len(self.label) < 120:
                    self.label = (self.label + " " + value[:120]).strip()[:120]
        if not self.rows and data.endswith(("\n", "\r")):
            self.separator = "\n"


def _readable(data: bytes, mime: str, on_link=None) -> str:
    """Decode bounded inputs and discard scripts and invisible content before use."""
    headers = Message()
    headers["Content-Type"] = mime
    kind = headers.get_content_type()
    if kind not in PAGE_TYPES:
        raise ValueError("The page must be HTML or plain text.")
    if len(data) > MAX_BYTES:
        raise ValueError("Page too large. Try a more specific page.")
    try:
        text = data.decode(headers.get_content_charset("utf-8"), errors="replace")
    except (LookupError, UnicodeError):
        raise ValueError("Could not decode the webpage.") from None
    reader = _PageReader(on_link)
    if kind == "text/plain":
        reader.handle_data(text)  # Keep literal markup in plain text.
    else:
        try:
            reader.feed(text)
            reader.close()
        except AssertionError:  # HTMLParser rejects malformed marked sections this way.
            raise ValueError("Malformed HTML in the webpage.") from None
    return reader.text.getvalue()


def extract_page_text(data: bytes, mime: str) -> str:
    """Keep all readable text for reuse and screen it before choosing any passage."""
    clean = _readable(data, mime)
    if not clean:
        raise ValueError("No readable text on this page.")
    check_search(clean)
    return clean


def page_text(data: bytes, mime: str) -> str:
    """Require a complete page when no query is available for passage selection."""
    clean = extract_page_text(data, mime)
    if len(clean) > MAX_CHARS:
        raise ValueError("Too much text for one lookup. Try a more specific page.")
    return clean


def _terms(text: str) -> set[str]:
    """Count distinct words and numbers, ignoring common question words."""
    words = set(re.findall(r"[^\W_]+", text.casefold()))
    return words.difference("a an and are for from how in is of on the to was what which who".split())


def select_passages(text: str, query: str, *, max_chars: int | None = None) -> str:
    """Keep neighboring blocks in page order. Multi-source readers can request a smaller budget."""
    check_search(text)  # Cached pages must pass the same check as fresh downloads.
    limit = min(MAX_CHARS, max_chars) if max_chars is not None else MAX_CHARS
    if len(text) <= limit:
        return text
    notice = "[Incomplete page. Selected passages only.]\n"
    separator = "\n[…]\n"
    budget = limit - len(notice)
    if budget < 16:
        raise ValueError("Text limit too small for a labeled passage.")
    width = min(2400, max(1, budget // 4))
    blocks = []
    start = 0
    while start < len(text):
        end = start + width
        # Prefer row and paragraph boundaries. Single long lines still make progress.
        if end < len(text):
            for boundary in ("\n", " "):
                cut = text.rfind(boundary, start + width // 2, end)
                if cut >= 0:
                    end = cut + 1
                    break
        blocks.append((start, min(end, len(text))))  # Avoid a second full copy of the page.
        start = end

    terms = _terms(query)
    matches = [_terms(text[start:end]) & terms for start, end in blocks]
    # A name appearing once is more useful than a word repeated in every section.
    frequency = Counter(term for group in matches for term in group)
    scores = [sum(1 / frequency[t] for t in sorted(group)) for group in matches]
    chosen = set()
    for i in sorted(range(len(blocks)), key=scores.__getitem__, reverse=True):
        if not scores[i] and chosen:
            break
        # The preceding block often contains the heading or table's column names.
        for j in (i, i - 1, i + 1):
            if 0 <= j < len(blocks) and j not in chosen:
                start, end = blocks[j]
                cost = end - start + len(separator)
                if cost <= budget:
                    chosen.add(j)
                    budget -= cost
        if budget < width // 2:
            break
    result = notice
    previous = None
    for i in sorted(chosen):
        if previous is not None and i != previous + 1:
            result += separator
        start, end = blocks[i]
        result += text[start:end]
        previous = i
    return result


def _public_link(url: str) -> bool:
    """Conservatively filter suggested URLs. Actual downloads still recheck every address."""
    if len(url) > 512 or re.search(r"[\s\\#]", url):
        return False
    try:
        check_source(url)
        check_caller_url(url)
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        if (parts.scheme not in ("https", "http") or parts.username is not None
                or parts.port is not None or "." not in host
                or host.endswith((".local", ".localhost", ".internal", ".lan"))):
            return False
        # Keep signed URLs and credentials out of the model's context.
        if re.search(r"@|token|sig(?:nature)?=|credential|auth=|password|key=|expires=|x-amz-|x-goog-",
                     unquote(parts.query), re.I):
            return False
        try:
            address = ip_address(host)
        except ValueError:
            return bool(re.fullmatch(r"[a-z0-9.-]+\.[a-z]{2,}", host))
        return address.is_global and not address.is_multicast
    except ValueError:  # Includes sources rejected by the benchmark integrity check.
        return False


def related_links(data: bytes, mime: str, url: str, query: str) -> str:
    """List at most ten public-looking references from HTML without fetching any of them."""
    check_source(url)
    check_caller_url(url)
    terms = _terms(query)
    links = {}

    def offer(href: str, label: str):
        if len(href) > 512:
            return
        try:
            link = urljoin(url, href)
        except ValueError:
            return
        if link == url or link in links or not _public_link(link):
            return
        score = len(terms & _terms(label + " " + link))
        links[link] = (score, label)
        # Retain the earliest ten on ties, even for an index with millions of links.
        if len(links) > 10:
            del links[min(reversed(links), key=lambda key: links[key][0])]

    check_search(_readable(data, mime, offer))
    ranked = sorted(links, key=lambda link: links[link][0], reverse=True)
    return "\n".join(f"{i}. {links[link][1]} {link}" for i, link in enumerate(ranked, 1))


def download(
    url: str, *, limit: int, timeout: int, text_only: bool = False,
    check_url: Callable[[str], None] | None = None,
    before_send: Callable[[], None] | None = None,
) -> tuple[bytes, str, str]:
    """Check every redirect and return the body, suggested name and content type."""
    deadline = monotonic() + timeout
    try:
        for _ in range(5):
            # Validate the initial URL and every redirect before even resolving the host.
            check_source(url)
            check_caller_url(url)
            if check_url:
                check_url(url)
            pool, path = _connection(url)
            remaining = rate_limits.wait(url, deadline - monotonic())
            # Discovery pays for each actual send, including redirects. Known
            # page reads share this transport without charging search units.
            if before_send:
                before_send()
            with pool, pool.urlopen(
                "GET", path, redirect=False, retries=False, preload_content=False,
                timeout=urllib3.Timeout(total=remaining, connect=4, read=5),
            ) as response:
                if location := response.get_redirect_location():
                    url = urljoin(url, location)
                    continue
                if response.status != 200:
                    status = response.status
                    codes = {401: "access_denied", 403: "access_denied", 404: "not_found",
                             410: "not_found", 429: "rate_limited"}
                    transient = status in (408, 429) or 500 <= status < 600
                    code = codes.get(status, "network_error" if transient else "http_error")
                    raise ToolFailure(code, f"Webpage returned HTTP {status}.",
                                      retryable=transient, http_status=status,
                                      retry_after=rate_limits.note(url, status, response.headers))
                mime = response.headers.get("Content-Type", "application/octet-stream")
                kind = mime.partition(";")[0].strip().lower()
                if text_only and kind not in PAGE_TYPES:
                    raise ValueError("The page must be HTML or plain text.")
                if kind in PAGE_TYPES:
                    limit = min(limit, MAX_BYTES)
                headers = Message()
                headers["Content-Disposition"] = response.headers.get("Content-Disposition", "")
                name = headers.get_filename() or unquote(urlsplit(url).path.rsplit("/", 1)[-1])
                return _read_bytes(response, limit, deadline), name, mime
    except (OSError, urllib3.exceptions.HTTPError) as exc:
        timeout = isinstance(exc, (TimeoutError, urllib3.exceptions.TimeoutError))
        raise ToolFailure("timeout" if timeout else "network_error",
                          "Could not retrieve or decode the webpage.", retryable=True) from None
    raise ValueError("Too many redirects while retrieving the webpage.")


def fetch_page(url: str, query: str | None = None) -> str:
    """Download locally, then select labeled excerpts only for a focused lookup."""
    data, _, mime = download(url, limit=MAX_BYTES, timeout=15, text_only=True)
    if query is None:
        return page_text(data, mime)
    return select_passages(extract_page_text(data, mime), query)


@tool
def retrieve_webpage(url: str, query: str) -> str:
    """Retrieve a specific public HTTP(S) page for a question.

    Give the full URL and a focused query. A separate reader will find the answer
    and supporting evidence in the returned page text.
    """
    if not query.strip():
        raise ValueError("Provide a question to look up on the webpage.")
    return fetch_page(url, query)
