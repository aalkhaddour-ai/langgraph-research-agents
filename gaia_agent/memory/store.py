"""A read-through file store. File names are labels, never paths on the host."""

import hashlib
import json
import mimetypes
import os
import sqlite3
import tempfile
import threading
import weakref
from contextlib import closing
from dataclasses import astuple, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from .loaders import Loader, LoaderRegistry, LoadResult, SourceLoader

MAX_FILE_SIZE = 100 * 1024 * 1024
SourcePolicy = tuple[str | None, str | None, tuple[str, str] | None]


def _digest(data: bytes) -> str:
    """Identify identical bytes independently of file names or extensions."""
    return hashlib.sha256(data).hexdigest()


def _source_key(source: str, variant: str | None) -> str:
    """Keep the original cache key for ordinary downloads and legacy catalogs."""
    if variant is None:
        return "source:" + source
    return "variant:" + json.dumps([source, variant])


@dataclass(frozen=True)
class Artifact:
    """An immutable file version. Multiple references can share one copy of the bytes."""

    id: str
    name: str
    mime: str
    size: int
    digest: str
    source: str | None
    parent_id: str | None
    operation: str | None
    parameters: str
    retrieved_at: str | None = None

    def summary(self) -> dict:
        """Show the agent a reference it can use without copying the file into a prompt."""
        details = dict(id=self.id, name=self.name, mime=self.mime, size=self.size,
                       parent_id=self.parent_id, operation=self.operation)
        if self.retrieved_at is not None:
            details["retrieved_at"] = self.retrieved_at
        return details


class EvidenceStore:
    """Store arbitrary bytes and index sources, derived files and versions in SQLite.

    Omit root for a fresh temporary store, optionally under temp_parent.
    An explicit root opens a persistent store for manual imports and exports.
    Only trusted Python code supplies bytes or a custom loader. Model calls can name
    public URLs or existing IDs, never paths to read from the user's computer.
    """

    def __init__(self, root: str | Path | None = None, *, temp_parent: str | Path | None = None,
                 loaders: LoaderRegistry | None = None):
        if root is not None and temp_parent is not None:
            raise ValueError("Choose a persistent root or a temporary parent directory.")
        if root is None:
            if temp_parent is not None:
                Path(temp_parent).mkdir(mode=0o700, parents=True, exist_ok=True)
            temp = tempfile.TemporaryDirectory(prefix="gaia-", dir=temp_parent)
            root = temp.name
            # Keep temporary files alive while the notebook holds this run's store.
            weakref.finalize(self, temp.cleanup)
        self.root = Path(root).resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._files = self.root / "files"
        self._files.mkdir(mode=0o700, exist_ok=True)
        self._db = self.root / "index.sqlite3"
        self.loaders = loaders or LoaderRegistry()
        self._lock = threading.RLock()
        self._inflight = weakref.WeakValueDictionary()
        self.inputs_by_id: dict[str, list[dict]] = {}
        self._detached: dict[str, SourcePolicy] = {}
        with closing(sqlite3.connect(self._db)) as db, db:
            db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS files (
                    id TEXT PRIMARY KEY, name TEXT, mime TEXT, size INTEGER, digest TEXT,
                    source TEXT, parent_id TEXT, operation TEXT, parameters TEXT, retrieved_at TEXT
                );
                CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, id TEXT);
            """)
            # Migrate older catalogs without inventing retrieval dates for existing rows.
            if "retrieved_at" not in {row[1] for row in db.execute("PRAGMA table_info(files)")}:
                db.execute("ALTER TABLE files ADD COLUMN retrieved_at TEXT")

    def authorized(self, file_ids, *, temp_parent=None) -> "EvidenceStore":
        """Snapshot only selected versions and cache keys in a private, writable catalog.

        A supplied derivative keeps its parent ID. Unselected ancestors, siblings
        and precomputed derivatives remain outside the run, including cache probes.
        The source catalog is unchanged even if the run refreshes a download.
        """
        view = EvidenceStore(temp_parent=temp_parent, loaders=self.loaders)
        selected = dict.fromkeys(file_ids)
        with closing(sqlite3.connect(self._db)) as source, closing(sqlite3.connect(view._db)) as target, target:
            for file_id in selected:
                file = self.get(file_id)
                origin = self.origin(file_id)  # Screen hidden ancestors before crossing the boundary.
                if file.operation == "workflow_result":
                    raise ValueError("An internal result is not an input attachment.")
                if file.parent_id and file.parent_id not in selected:
                    view._detached[file_id] = self._source_policy(origin)
                destination = view._files / file.digest
                if destination.parent != view._files:
                    raise ValueError("Invalid stored digest.")
                if not destination.exists():
                    destination.write_bytes(self.read(file_id))
                target.execute("INSERT INTO files VALUES (?,?,?,?,?,?,?,?,?,?)", astuple(file))
                aliases = source.execute("SELECT key,id FROM cache WHERE id = ?", (file_id,))
                target.executemany("INSERT INTO cache(key,id) VALUES (?,?)", aliases)
        return view

    def resolve_name(self, name: str) -> str:
        """Resolve a file label only within this catalog. Never interpret a host path."""
        matches = [file.id for file in self.list_artifacts()
                   if file.name == name or PurePosixPath(file.name).name == name]
        if len(matches) > 1:
            raise ValueError("Ambiguous filename. Specify an artifact ID.")
        if not matches:
            raise ValueError("Unknown input filename. Specify an artifact ID.")
        return matches[0]

    def source_kind(self, file_id: str) -> str:
        """Task role and provenance are separate even for caller-supplied derivatives."""
        file = self.get(file_id)
        if file_id in self.inputs_by_id:
            return "supplied"
        if file.operation == "workflow_result":
            return "internal"
        return "derived" if file.parent_id else "acquired"

    def _source_policy(self, file: Artifact) -> SourcePolicy:
        if file.id in self._detached:
            return self._detached[file.id]
        settings = json.loads(file.parameters or "{}") if file.source else {}
        override = settings.get("loader_override")
        return file.source, settings.get("source_loader"), tuple(override) if override else None

    def _lineage(self, file_id: str) -> tuple[Artifact, Artifact]:
        """Validate the entire visible chain, including source policy on a detached input."""
        with closing(sqlite3.connect(self._db)) as db:
            lineage = {}
            while True:
                if file_id in lineage:
                    raise ValueError("Cycle in file provenance.")
                row = db.execute("SELECT * FROM files WHERE id = ?", (file_id,)).fetchone()
                if row is None:
                    raise ValueError("Unknown file ID. Use list_artifacts to find available files.")
                file = lineage[file_id] = Artifact(*row)
                if not file.parent_id or file.id in self._detached:
                    break
                file_id = file.parent_id
        source, policy, override = self._source_policy(file)
        if source:
            self.loaders.recheck(source, policy=policy, override=override)
        return next(iter(lineage.values())), file

    def get(self, file_id: str) -> Artifact:
        """Resolve only a catalog ID. Untrusted input never becomes a filesystem path."""
        return self._lineage(file_id)[0]

    def origin(self, file_id: str) -> Artifact:
        """Return the earliest authorized source, stopping before a hidden ancestor."""
        return self._lineage(file_id)[1]

    def list_artifacts(self, parent_id: str | None = None, *, prefix: str = "") -> list[Artifact]:
        """List all files, children of one file, or a label prefix such as 'images/'."""
        if parent_id:
            self.get(parent_id)
        with closing(sqlite3.connect(self._db)) as db:
            rows = db.execute("SELECT * FROM files WHERE ? IS NULL OR parent_id = ? ORDER BY rowid",
                              (parent_id, parent_id))
            visible = []
            for row in rows:
                file = Artifact(*row)
                if file.operation == "workflow_result" or not file.name.startswith(prefix):
                    continue
                try:
                    if file.source or file.parent_id:
                        self.origin(file.id)
                except (PermissionError, ValueError):
                    continue
                visible.append(file)
            return visible

    def read(self, file_id: str) -> bytes:
        """Read a file exactly as stored, without interpreting or executing its contents."""
        file = self.get(file_id)
        path = self._files / file.digest
        if not path.is_file() or path.is_symlink() or path.parent != self._files:
            raise ValueError("Stored file is missing.")
        data = path.read_bytes()
        if _digest(data) != file.digest:
            raise ValueError("Stored file failed its integrity check.")
        return data

    def save_result(self, text: str) -> Artifact:
        """Preserve raw reader output separately from the visible source inventory."""
        data = text.encode("utf-8")
        return self._save("results/" + _digest(data) + ".txt", data, "text/plain", operation="workflow_result")

    def put(self, name: str, data: bytes | str, *, mime: str | None = None) -> Artifact:
        """Import trusted caller-supplied bytes or UTF-8 text. File format is unrestricted."""
        if isinstance(data, str):
            data = data.encode("utf-8")
            mime = mime or mimetypes.guess_type(name)[0] or "text/plain"
        return self._save(name, data, mime)

    def _save(self, name, data, mime, *, source=None, parent=None, operation=None,
              parameters="{}", key=None, retrieved_at=None) -> Artifact:
        """Write one content-addressed blob, then commit its metadata and cache alias."""
        path = PurePosixPath(name)
        if (not path.name or path.is_absolute() or ".." in path.parts or "\\" in name
                or len(name) > 512 or not name.isprintable()):
            raise ValueError("Use a relative, printable file label.")
        if not isinstance(data, bytes) or len(data) > MAX_FILE_SIZE:
            raise ValueError("Expected bytes up to 100 MiB.")
        mime = mime or mimetypes.guess_type(name)[0] or "application/octet-stream"
        digest = _digest(data)
        values = (name, mime, len(data), digest, source, parent, operation, parameters)
        file_id = "file_" + _digest(json.dumps(values).encode())[:24]
        # A fresh download can confirm an unchanged version. Time is not part of its ID.
        if source is not None and retrieved_at is None:
            retrieved_at = datetime.now(timezone.utc).isoformat()
        with self._lock, closing(sqlite3.connect(self._db)) as db, db:
            dest = self._files / digest
            if dest.is_symlink() or not dest.exists() or _digest(dest.read_bytes()) != digest:
                with tempfile.NamedTemporaryFile(dir=self._files, delete=False) as tmp:
                    tmp.write(data)
                os.replace(tmp.name, dest)
            db.execute("""
                INSERT INTO files VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET retrieved_at = excluded.retrieved_at
            """, (file_id, *values, retrieved_at))
            if key:
                db.execute("INSERT OR REPLACE INTO cache VALUES (?,?)", (key, file_id))
        return Artifact(file_id, *values, retrieved_at)

    def _cached(self, key: str) -> Artifact | None:
        """Look up a resource without touching the network or running a transformation."""
        with closing(sqlite3.connect(self._db)) as db:
            row = db.execute("SELECT id FROM cache WHERE key = ?", (key,)).fetchone()
        if row:
            file = self.get(row[0])
            path = self._files / file.digest
            if path.is_file() and not path.is_symlink() and _digest(path.read_bytes()) == file.digest:
                return file
        return None

    def _operation_lock(self, key: str):
        """Share ongoing work for the same key without serializing unrelated readers."""
        with self._lock:
            return self._inflight.setdefault(key, threading.RLock())

    def _resolve(self, source: str, variant: str | None, loader: Loader | None):
        handler, source = self.loaders.resolve(source, loader)
        self.loaders.recheck(source)
        key = _source_key(source, variant)
        # Preserve the original HTTP and host-supplied attachment cache identities.
        if isinstance(loader, SourceLoader):
            identity = self.loaders.bind_override(source, handler)
            key = json.dumps(["override", *identity, key])
        elif handler.name not in ("public", "attachment") or handler.version != "1":
            key = json.dumps([handler.name, handler.version, key])
        return handler, source, key

    def cached_source(self, source: str, *, variant: str | None = None,
                      loader: Loader | None = None) -> Artifact | None:
        """Authorize a cache probe exactly as for retrieval, without downloading on a miss."""
        _, _, key = self._resolve(source, variant, loader)
        return self._cached(key)

    def acquire(self, source: str, loader: Loader | None = None, *,
                name: str | None = None, mime: str | None = None, refresh: bool = False,
                variant: str | None = None) -> Artifact:
        """Authorize and normalize a source before reuse or acquisition by its handler."""
        if source.startswith("file_") and loader is None:
            if self.source_kind(source) == "internal":
                raise ValueError("Use get_evidence with the observation ID.")
            return self.get(source)
        handler, source, key = self._resolve(source, variant, loader)
        with self._operation_lock(key):
            if not refresh and (hit := self._cached(key)):
                return hit
            policy = self.loaders.policy(source)
            result = handler.load(source, variant)
            if not isinstance(result, LoadResult):
                raise TypeError("Every source loader must return LoadResult.")
            override = (handler.name, handler.version) if isinstance(loader, SourceLoader) else None
            self.loaders.recheck(source, policy=policy, override=override)
            parameters = {"variant": variant} if variant is not None else {}
            if override:
                parameters["loader_override"] = override
            if policy:
                parameters["source_loader"] = policy
            return self._save(result.name or name or "download", result.data, result.mime or mime,
                              source=source, key=key, parameters=json.dumps(parameters),
                              retrieved_at=result.retrieved_at)

    def _derivation(self, parent_id, operation, params, name, mime, producer_version):
        self.get(parent_id)
        if not isinstance(params, dict) or not operation or not producer_version:
            raise ValueError("Specify the transformation, parameters and producer version.")
        metadata = params if producer_version == "1" else dict(parameters=params, producer_version=producer_version)
        parameters = json.dumps(metadata, sort_keys=True, allow_nan=False)
        key = json.dumps([parent_id, operation, parameters, name, mime, producer_version])
        return parameters, key

    def transformation_lock(self, parent_id, operation, params, name, *, mime=None, producer_version="1"):
        """Coordinate one execution-layer lookup, transformation and save."""
        _, key = self._derivation(parent_id, operation, params, name, mime, producer_version)
        return self._operation_lock(key)

    def lookup_derived(self, parent_id: str, operation: str, params: dict, name: str, *,
                       mime: str | None = None, producer_version: str = "1") -> Artifact | None:
        """Look up only a matching transformation of this exact parent version."""
        _, key = self._derivation(parent_id, operation, params, name, mime, producer_version)
        return self._cached(key)

    def save_derived(self, parent_id: str, operation: str, params: dict, name: str, data: bytes, *,
                     mime: str | None = None, producer_version: str = "1") -> Artifact:
        """Persist finished bytes and lineage. Processing belongs to the calling tool."""
        parameters, key = self._derivation(parent_id, operation, params, name, mime, producer_version)
        return self._save(name, data, mime, parent=parent_id, operation=operation,
                          parameters=parameters, key=key)
