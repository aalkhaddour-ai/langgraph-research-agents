"""Expose the universal file service as small, independently callable LangChain tools."""

import json
from collections.abc import Callable

from langchain_core.tools import tool

from ..memory import Artifact, EvidenceStore


READ_BYTES = 2048


def transform(store: EvidenceStore, parent_id: str, operation: str, params: dict,
              name: str, produce: Callable[[], bytes], *, mime: str | None = None,
              producer_version: str = "1") -> Artifact:
    """Process a cache miss once, without holding the store-wide lock."""
    key = dict(parent_id=parent_id, operation=operation, params=params, name=name,
               mime=mime, producer_version=producer_version)
    with store.transformation_lock(**key):
        if result := store.lookup_derived(**key):
            return result
        data = produce()
        return store.save_derived(**key, data=data)


def store_tools(store: EvidenceStore):
    """Bind all file operations to the same private namespace. No host paths are accepted."""

    def require_source(file_id: str) -> None:
        if store.source_kind(file_id) == "internal":
            raise ValueError("Use get_evidence with the observation ID.")

    @tool
    def acquire_resource(source: str) -> str:
        """Get a public URL or a file ID. Reuse an existing download whenever possible."""
        return json.dumps(store.acquire(source).summary())

    @tool
    def list_artifacts(parent_id: str = "", prefix: str = "") -> str:
        """List file IDs and labels. Filter by parent file or a folder prefix."""
        if parent_id:
            require_source(parent_id)
        files = store.list_artifacts(parent_id or None, prefix=prefix)
        return json.dumps([a.summary() for a in files])

    @tool
    def inspect_file(file_id: str) -> str:
        """Show size, label, content type, digest, source, parent and processing settings."""
        require_source(file_id)
        artifact = store.get(file_id)
        return json.dumps(dict(artifact.summary(), source=artifact.source,
                               digest=artifact.digest, parameters=artifact.parameters))

    @tool
    def read_file(file_id: str, offset: int = 0) -> str:
        """Preview up to 2 KiB at a byte offset as UTF-8 or hex. Never execute a file."""
        if offset < 0:
            raise ValueError("Use a nonnegative byte offset.")
        require_source(file_id)
        data = store.read(file_id)[offset:offset + READ_BYTES]
        try:
            if b"\0" not in data:
                return data.decode("utf-8")
        except UnicodeDecodeError:
            pass
        return "hex: " + data.hex()

    return {t.name: t for t in (acquire_resource, list_artifacts, inspect_file, read_file)}
