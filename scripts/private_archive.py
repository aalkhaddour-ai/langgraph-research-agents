"""Transfer the local evaluation library between authorized machines.

Use GnuPG symmetric encryption with a random, separately stored passphrase.
The archive has an explicit allowlist. It never walks the project, raw trial
folders, credentials, or home directory. Restoration does not execute content.
"""

import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import stat
import subprocess
import tarfile
import tempfile

from gaia_agent.benchmark.datasets import child, checksum, verify
from scripts.local_data import PRIVATE, summarize

PROJECT = PRIVATE.parents[1]
DEFAULT_KEY = Path.home() / ".config/langgraph-research-agents/gaia-portable.key"
DEFAULT_ARCHIVE = PROJECT / "releases/gaia-private.tar.gz.gpg"
DATA = Path("datasets/private")
OPTIONAL = ("releases/walkthrough/index.html", "releases/course/manifest.json",
            "releases/course/preview.json", "releases/course/reviewed-run.json",
            "releases/course/source.zip")
MANIFEST = "transfer.json"
MAX_BYTES = 4 * 1024**3


def key_file(path, create):
    """Reuse an owner-only file, or create one exclusively outside the worktree."""
    path = path.expanduser()
    if (path.is_symlink() or path.name == ".env" or path.resolve().is_relative_to(PROJECT)
            or path.resolve().name == ".env"):
        raise ValueError("Use a separate, regular key file outside this checkout")
    if create and not path.exists():
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as stream:
            stream.write(secrets.token_urlsafe(48) + "\n")
    info = path.stat()
    if (not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.getuid()
            or info.st_size < 48 or info.st_nlink != 1):
        raise ValueError("Expected a private transfer key owned by this user with mode 0600")
    return path


def crypt(source, target, key, *, decrypt=False):
    """Pass the secret by descriptor. Never put it in argv, logs or environment."""
    with tempfile.TemporaryDirectory() as home, key.open("rb") as secret:
        command = ["gpg", "--no-options", "--homedir", home, "--batch", "--no-symkey-cache",
                   "--pinentry-mode", "loopback", "--passphrase-fd", str(secret.fileno()),
                   "--output", str(target)]
        command.extend(["--decrypt"] if decrypt else
                       ["--compress-algo", "none", "--cipher-algo", "AES256", "--symmetric"])
        result = subprocess.run([*command, "--", str(source)], stdin=subprocess.DEVNULL,
                                capture_output=True, pass_fds=(secret.fileno(),))
        if result.returncode:
            raise ValueError("GnuPG failed. Check the key, archive, free space and GnuPG installation.")


def build_tar(project, output):
    """Only copy verified dataset members and the five named, private review files."""
    root = project / DATA
    verify(root)
    names = [str(DATA / line.split("  ", 1)[1])
             for line in (root / "checksums.sha256").read_text().splitlines()]
    names.extend([str(DATA / "checksums.sha256"), *OPTIONAL])
    inventory = {name: checksum(child(project, name)) for name in names}
    with tarfile.open(output, "w:gz", compresslevel=3, dereference=True) as tar:
        for name in names:
            tar.add(child(project, name), arcname=name, recursive=False)
        index = output.parent / MANIFEST
        index.write_text(json.dumps(dict(version=1, files=inventory), sort_keys=True))
        tar.add(index, arcname=MANIFEST)


def unpack(source, destination):
    """Extract regular files only, then reconcile every hash before publishing a directory."""
    seen, size = set(), 0
    with tarfile.open(source, "r:gz") as tar:
        for item in tar:
            name = item.name
            path = child(destination, name)
            size += item.size
            if (not item.isfile() or item.size < 0 or name in seen or name != str(Path(name))
                    or not (name.startswith("datasets/private/") or name in (*OPTIONAL, MANIFEST))
                    or size > MAX_BYTES or len(seen) >= 50000):
                raise ValueError("Unsafe transfer member")
            seen.add(name)
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with tar.extractfile(item) as src, path.open("xb") as dst:
                os.fchmod(dst.fileno(), 0o600)
                shutil.copyfileobj(src, dst)
    manifest = json.loads((destination / MANIFEST).read_bytes())
    if (manifest["version"] != 1 or not set(OPTIONAL) <= seen
            or set(manifest["files"]) != seen - {MANIFEST}
            or any(checksum(child(destination, name)) != value for name, value in manifest["files"].items())):
        raise ValueError("Transfer inventory mismatch")
    return verify(destination / DATA)


def package(archive, key, *, project=PROJECT):
    """Create the encrypted file and a transport checksum. Never replace an existing file."""
    sidecar = archive.with_suffix(archive.suffix + ".sha256")
    if any(p.exists() or p.is_symlink() for p in (archive, sidecar)):
        raise FileExistsError("Choose a new archive name")
    archive.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = key_file(key, True)
    with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        plain, encrypted = Path(tmp) / "data.tgz", Path(tmp) / "data.gpg"
        build_tar(project, plain)
        crypt(plain, encrypted, key)
        encrypted.chmod(0o600)
        os.link(encrypted, archive)
    with sidecar.open("x") as stream:
        stream.write(f"{checksum(archive)}  {archive.name}\n")


def restore(archive, key, destination=None, *, score=True):
    """With no destination, perform a complete restore in temporary private storage."""
    key = key_file(key, False)
    sidecar = archive.with_suffix(archive.suffix + ".sha256")
    if (archive.is_symlink() or archive.name == ".env" or sidecar.is_symlink()
            or sidecar.read_text().split()[0] != checksum(archive)):
        raise ValueError("Transfer checksum mismatch")
    if destination:
        if destination.exists() or destination.is_symlink():
            raise FileExistsError("Choose a fresh restoration directory")
        destination.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=destination.parent if destination else None) as tmp:
        plain, stage = Path(tmp) / "data.tgz", Path(tmp) / "checked"
        crypt(archive, plain, key, decrypt=True)
        stage.mkdir(mode=0o700)
        count = unpack(plain, stage)
        if score:
            summarize(stage / DATA)
        if destination:
            stage.rename(destination)
        return count


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pack", "verify", "restore"))
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--key", type=Path, default=DEFAULT_KEY)
    parser.add_argument("--to", type=Path, help="New folder to create for a restore")
    args = parser.parse_args()
    if (args.command == "restore") != bool(args.to):
        parser.error("Use --to only with restore, and always supply a new directory")
    if args.command == "pack":
        package(args.archive, args.key)
        print("Created", args.archive, "and its checksum. Keep the key separately at", args.key)
    else:
        print(restore(args.archive, args.key, args.to), "verified dataset files")


if __name__ == "__main__":
    main()
