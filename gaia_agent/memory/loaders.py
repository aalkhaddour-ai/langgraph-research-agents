"""Resolve and authorize a source before the evidence catalog is consulted."""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urldefrag, urlsplit

from ..benchmark.integrity import check_source


@dataclass(frozen=True, kw_only=True)
class LoadResult:
    """All acquisition handlers return bytes and optional file metadata."""

    data: bytes
    name: str | None = None
    mime: str | None = None
    retrieved_at: str | None = None  # Preserve the acquisition time of a previously saved source.

    def __post_init__(self):
        if not isinstance(self.data, bytes):
            raise TypeError("A loader must supply bytes.")
        for value in (self.name, self.mime):
            if value is not None and (not isinstance(value, str) or not value.isprintable()):
                raise ValueError("Invalid loader metadata.")
        if self.retrieved_at is not None and (
                not isinstance(self.retrieved_at, str) or datetime.fromisoformat(self.retrieved_at).tzinfo is None):
            raise ValueError("Source acquisition time must include a time zone.")


def _identity(source: str) -> str:
    return source


def _allow(source: str) -> bool:
    return True


@dataclass(frozen=True, kw_only=True)
class SourceLoader:
    """A trusted handler. Change its nonsecret version when acquisition semantics change."""

    name: str
    supports: Callable[[str], bool]
    load: Callable[[str, str | None], LoadResult]
    authorize: Callable[[str], bool] = _allow
    normalize: Callable[[str], str] = _identity
    version: str = "1"

    def resolve(self, source: str) -> str:
        """Check the original spelling and the destination of any normalization."""
        if not self.supports(source) or not self.authorize(source):
            raise PermissionError("This source is unavailable to the current loader.")
        normalized = self.normalize(source)
        if normalized != source and (not self.supports(normalized) or not self.authorize(normalized)):
            raise PermissionError("The normalized source is unavailable to the current loader.")
        return normalized


Loader = SourceLoader | Callable[[], LoadResult]


def _normalize_url(source: str) -> str:
    from ..tools.tracks import youtube_url

    return youtube_url(source) or urldefrag(source).url


def _public_url(source: str) -> bool:
    check_source(source)
    parts = urlsplit(source)
    host = parts.hostname or ""
    if (not host or parts.username is not None or len(source) > 4096 or "%" in host or "\\" in host
            or parts.port not in (None, 443 if parts.scheme == "https" else 80)):
        raise ValueError("Use a public HTTP(S) URL without credentials or custom ports.")
    # Screen literals before cache reuse. Only the transport resolves hostnames,
    # pins its destination address and checks redirects on a real download.
    try:
        address = ip_address(host)
    except ValueError:
        if host.rstrip(".") == "localhost" or host.rstrip(".").endswith(".localhost"):
            raise ValueError("Use a public source.")
    else:
        if not address.is_global or address.is_multicast or address.is_reserved:
            raise ValueError("Use a public source.")
    return True


def _download(source: str, variant: str | None) -> LoadResult:
    from ..tools import sources

    if variant in ("visual", "audio") and sources._video_id(source):
        data, name, mime = sources.fetch_youtube(source, variant)
    else:
        data, name, mime = sources.fetch_url(source)
    return LoadResult(data=data, name=name, mime=mime)


PUBLIC = SourceLoader(name="public", supports=lambda source: urlsplit(source).scheme in {"http", "https"},
                      authorize=_public_url, normalize=_normalize_url, load=_download)


def local_files(files: Mapping[str, Path]) -> SourceLoader:
    """Authorize exact logical names. A model-provided string is never used as a path."""
    paths = {alias: path.resolve(strict=True) for alias, path in files.items()}

    def authorized(source):
        path = paths.get(source)
        return path is not None and path.is_file() and path.resolve() == path

    def read(source, variant):
        path = paths[source]
        return LoadResult(data=path.read_bytes(), name=path.name)

    return SourceLoader(name="local", supports=paths.__contains__, load=read, authorize=authorized)


class LoaderRegistry:
    """A per-application registry. More specific handlers precede the default."""

    def __init__(self, *, default: SourceLoader | None = PUBLIC):
        self.default = default
        self._handlers: dict[str, SourceLoader] = {}
        # An acquisition override grants no authority to discover other sources.
        # Keep the callable out of persistent metadata and the general registry.
        self._overrides: dict[tuple[str, str, str], SourceLoader] = {}

    def register(self, handler: SourceLoader) -> None:
        self._handlers[handler.name] = handler

    def _handler(self, source: str) -> SourceLoader | None:
        handler = next((item for item in self._handlers.values() if item.supports(source)), self.default)
        return handler if handler and handler.supports(source) else None

    def policy(self, source: str) -> str | None:
        """Remember which configured handler authorized a custom source."""
        handler = self._handler(source)
        return handler.name if handler and handler is not PUBLIC else None

    def bind_override(self, source: str, loader: SourceLoader) -> tuple[str, str]:
        """Retain the per-call authorization check for this exact source and version."""
        identity = loader.name, loader.version
        self._overrides[source, *identity] = loader
        return identity

    def recheck(self, source: str, *, policy: str | None = None,
                override: tuple[str, str] | None = None) -> None:
        """Reapply current policy to catalog IDs, including sources cached before revocation."""
        handler = self._handler(source)
        if policy and (not handler or handler.name != policy):
            raise PermissionError("This source is no longer authorized by its loader.")
        if handler:
            handler.resolve(source)
        elif PUBLIC.supports(source):
            raise PermissionError("Public downloads are disabled.")
        if override is not None:
            current = self._overrides.get((source, *override))
            if current is None and handler and (handler.name, handler.version) == override:
                current = handler
            if current is None or current.resolve(source) != source:
                raise PermissionError("This source requires its acquisition override.")
        # Older catalogs give these projections a private URI instead of a
        # public URL with a variant. They retain the same source restriction.
        projection = re.fullmatch(r"youtube-(?:metadata|publisher|captions)://([\w-]{11})(?:/[^/]*)?", source)
        if projection:
            self.resolve(f"https://www.youtube.com/watch?v={projection[1]}")

    def resolve(self, source: str, override: Loader | None = None) -> tuple[SourceLoader, str]:
        """Only trusted host code can supply a per-call handler or retrieval function."""
        handler = self._handler(source)
        if handler:
            # A trusted transport override must still respect the application's policy.
            normalized = handler.resolve(source)
            if isinstance(override, SourceLoader):
                return override, override.resolve(normalized)
            if override is not None:
                handler = replace(handler, load=lambda value, variant: override())
            return handler, normalized
        if PUBLIC.supports(source):
            raise PermissionError("Public downloads are disabled.")
        if isinstance(override, SourceLoader):
            return override, override.resolve(source)
        if override is not None:
            # A host-provided attachment, caption or other private source has no
            # model-facing handler. The caller grants access to this one URI.
            private = SourceLoader(name="attachment", supports=lambda value: value == source,
                                   load=lambda value, variant: override())
            return private, source
        raise ValueError("Use a registered source or a stored file ID.")
