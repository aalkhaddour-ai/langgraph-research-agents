"""Trusted setup scripts for native tools in the disposable Python workspace.

The networked resolver uses the base image's APT and Debian archive keyring.
The execution container only unpacks data members, without maintainer scripts,
root permissions, host mounts or a network. Programs requiring an actual system
installation may be unavailable even after a successful extraction.
"""

import re

# Keep these names distinct from PyPI requirements, including in the replay cache.
REQUIREMENT = re.compile(r"deb:[a-z0-9][a-z0-9.+-]{1,99}(?:==[0-9][A-Za-z0-9.:+~-]{0,99})?")

DOWNLOAD = r"""
import os, pathlib, subprocess, sys, tarfile, urllib.parse
os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
pathlib.Path("sources.list").write_text(
    "deb [signed-by=/usr/share/keyrings/debian-archive-keyring.gpg] "
    "https://deb.debian.org/debian bookworm main\n")
for folder in ("lists", "archives"):
    pathlib.Path(folder).mkdir()
options = ["-o"+item for item in (
    "Dir::State::lists=/work/lists", "Dir::Cache=/work",
    "Dir::Etc::sourcelist=/work/sources.list", "Dir::Etc::sourceparts=-",
    "Acquire::Languages=none", "Acquire::Retries=1", "Acquire::https::Timeout=10",
    "APT::Sandbox::User=nobody", "Debug::NoLocking=1")]

def apt(*args):
    subprocess.run(["apt-get", *options, *args], stdout=subprocess.DEVNULL, check=True)

apt("update")
# Request exact package versions. Reject virtual names and pattern matches.
pins = {}
for spec in sys.argv[1:]:
    name, _, version = spec.removeprefix("deb:").partition("==")
    info = subprocess.check_output(["apt-cache", *options, "policy", name], text=True)
    if not info.startswith(name + ":\n"):
        sys.exit(1)
    pins[name] = version or info.split("Candidate: ", 1)[1].split()[0]
apt("--download-only", "--no-install-recommends", "--no-remove", "--assume-yes",
    "install", *(name + "=" + version for name, version in pins.items()))
files = sorted(pathlib.Path("archives").glob("*.deb"))
if sum(f.stat().st_size for f in files) > 96 * 1024**2:
    sys.exit(1)
for f in files:
    name, version, _ = f.name.split("_")
    pins[name] = urllib.parse.unquote(version)
if len(pins) > 32:
    sys.exit(1)
print(" ".join("deb:" + name + "==" + version for name, version in pins.items()), flush=True)
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as archive:
    for f in files:
        archive.add(f, arcname=f.name)
"""

# Only task processes and probes see the extra directories. Package setup still
# resolves its own executables from the clean base image.
PATHS = """
import os, sys, sysconfig
sys.path.extend(["/work", "/site"])
os.environ["PATH"] += ":/usr/games:/site/bin:" + ":".join(
    "/site/native/" + folder for folder in ("usr/bin", "usr/games", "usr/sbin", "bin", "sbin"))
os.environ["PYTHONPATH"] = "/site"
arch = sysconfig.get_config_var("MULTIARCH")
os.environ["LD_LIBRARY_PATH"] = ":".join(
    base + suffix for base in ("/site/native/usr/lib", "/site/native/lib") for suffix in ("", "/" + arch))
"""

# Probe top-level module names without importing application code. Do not start
# arbitrary binaries to guess a version. The package pins record exact versions.
PROBE = PATHS + """
import importlib.util, json, shutil
request = json.load(sys.stdin)
print(json.dumps({
    "commands": {name: shutil.which(name) for name in request["commands"]},
    "modules": {name: importlib.util.find_spec(name) is not None for name in request["modules"]},
}))
"""
