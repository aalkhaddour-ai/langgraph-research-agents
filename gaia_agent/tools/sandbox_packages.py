"""Prepare reviewed Python wheels for offline use inside disposable containers.

Run this module once during setup. The agent can only select a predefined bundle.
No model-supplied path, URL or package specifier reaches a downloader or pip.
"""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from ..config import RESULTS_DIR
from .failures import ToolFailure

CACHE = RESULTS_DIR / "wheels"
BUNDLES = {"pypdf": ("pypdf",), "openpyxl": ("openpyxl", "et_xmlfile", "defusedxml")}
# PyPI wheel digests are pinned here, independently of download-time metadata.
WHEELS = {
    "pypdf": ("6.21.4", "33e4fb41ca352810eb4e9838aa0d82d6888a5f8bf682f43e99cce5faa666255c"),
    "openpyxl": ("3.1.5", "5282c12b107bffeef825f4617dc029afaf41d0ea60823bbb665ef3079dc79de2"),
    "et_xmlfile": ("2.0.0", "7a91720bc756843502c3b7504c77b8fe44217c85c537d85037f0f536151b2caa"),
    "defusedxml": ("0.7.1", "a352e7e428770286cc899e2542b6cdaedb2b4953ff269a210103ec58f6198a61"),
}


def _wheel(name: str, *, prepare=False) -> tuple[str, bytes]:
    """Resolve a fixed file name, then verify its bytes on every use."""
    version, digest = WHEELS[name]
    tag = "py2.py3" if name in ("openpyxl", "defusedxml") else "py3"
    filename = f"{name}-{version}-{tag}-none-any.whl"
    path = CACHE / filename
    if path.is_symlink():
        raise ToolFailure("invalid_dependency", "Refusing a linked wheel.")
    if prepare:
        with urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=10) as response:
            files = json.load(response)["urls"]
        url = next(f["url"] for f in files if f["filename"] == filename)
        if not url.startswith("https://files.pythonhosted.org/packages/"):
            raise ValueError("Unexpected wheel host.")
        with urlopen(url, timeout=15) as response:
            data = response.read(2_000_000)
    elif path.is_file() and path.stat().st_size <= 2_000_000:
        data = path.read_bytes()
    else:
        raise ToolFailure("dependency_missing", "Optional sandbox wheels have not been prepared.")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ToolFailure("invalid_dependency", "Sandbox wheel failed verification.")
    if prepare:
        path.write_bytes(data)
    return filename, data


def wheels(bundle: str) -> dict[str, bytes]:
    """Only serve verified local wheels. There is no network fallback at runtime."""
    if bundle not in BUNDLES:
        raise ToolFailure("unsupported_package", "Unknown sandbox package.", capabilities=BUNDLES)
    return dict(_wheel(name) for name in BUNDLES[bundle])


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    for package in WHEELS:
        print("Verified", _wheel(package, prepare=True)[0])
