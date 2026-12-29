"""Private yt-dlp worker. The parent supplies one canonical ID and an empty directory.

Keep extraction, format selection and transfer in one session so yt-dlp retains
the player context, HTTP headers and range requests. Never print the inventory,
signed links or remote titles. Only a fixed output file crosses this boundary.
"""

import re
import resource
import shutil
import sys
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from yt_dlp import YoutubeDL
from yt_dlp.networking._requests import RequestsRH
from yt_dlp.networking.exceptions import RequestError


def _public_socket(event, args):
    """Check the actual TCP peer, including after a redirect or DNS change."""
    if event == "socket.connect":
        endpoint = args[1]
        if isinstance(endpoint, tuple) and endpoint[1] == 443:
            ip = ip_address(endpoint[0])
            if ip.is_global and not (ip.is_multicast or ip.is_reserved):
                return
        raise PermissionError("Access denied to non-public destination")


def _check_playback(url):
    """Only direct HTTPS media on a Google video host may supply the recording."""
    dest = urlsplit(url)
    if (dest.scheme != "https" or dest.path != "/videoplayback" or dest.fragment
            or not re.fullmatch(r"(?:[a-z0-9-]+\.)+googlevideo\.com", dest.netloc, re.I)):
        raise RequestError("Access denied to unsupported media destination")


def _check_response(response, **options):
    """Requests runs response hooks before following a redirect, including each hop."""
    if urlsplit(response.url).path == "/videoplayback":
        if response.is_redirect:
            _check_playback(urljoin(response.url, response.headers["Location"]))
        elif response.ok and not response.headers.get("Content-Type", "").startswith(("audio/", "video/")):
            raise RequestError("Invalid media response")


class _PlaybackRH(RequestsRH):
    """Preserve yt-dlp's native HTTP transport and check its playback redirects."""

    def _create_instance(self, *args, **kwargs):
        session = super()._create_instance(*args, **kwargs)
        session.hooks["response"].append(_check_response)
        return session


class _Downloader(YoutubeDL):
    """Use one checked request handler for the extractor and the downloader."""

    def build_request_director(self, handlers, preferences=None):
        return super().build_request_director([_PlaybackRH])

    def dl(self, name, info, **kwargs):
        _check_playback(info["url"])
        if info.get("has_drm"):
            raise RequestError("Access denied to protected video")
        return super().dl(name, info, **kwargs)


def _format(mode, height, limit, merge, smaller):
    """Prefer a dedicated track. Apply the same bounds to every fallback."""
    size = f"[filesize<=?{limit}][filesize_approx<=?{limit}]"
    common = "[protocol=https][ext~='^(mp4|m4a|webm)$']" + size
    video = common + (f"[height<={height}]" if height else "")
    pick = "w" if smaller else "b"
    # "best" alone can also select a silent stream for a video-only inventory.
    combined = pick + video + "[vcodec!=none][acodec!=none]"
    if mode == "audio":
        return f"{pick}a{common}/{combined}"
    if mode == "visual":
        return f"{pick}v{video}/{combined}"
    return f"{pick}v*{video}+{pick}a{common}/{combined}" if merge else combined


def download(video_id, mode, height, limit, smaller):
    """Download only a published, public recording into the temporary working directory."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]{11}", video_id) or mode not in ("visual", "audio", "both"):
        raise ValueError("Invalid video request")

    def public_only(info, *, incomplete):
        if info.get("id") != video_id or info.get("is_live") or info.get("availability") != "public":
            raise PermissionError("Access denied to restricted video")

    runtime = {name: {"path": path} for name in ("deno", "node") if (path := shutil.which(name))}
    options = {
        "format": _format(mode, height, limit, shutil.which("ffmpeg"), smaller),
        "format_sort": ["res", "ext:mp4:m4a"], "merge_output_format": "mp4/mkv",
        "outtmpl": "clip.%(ext)s", "match_filter": public_only, "noplaylist": True,
        "allowed_extractors": ["youtube"], "geo_bypass": False,
        "max_filesize": limit, "cachedir": False, "js_runtimes": runtime,
        "socket_timeout": 8, "retries": 0, "extractor_retries": 0,
        "quiet": True, "noprogress": True, "no_warnings": True, "check_formats": False,
        "fixup": "never", "remote_components": set(),
        # Only mux local audio and video files. Reject playlists and network inputs.
        "postprocessor_args": {"merger+ffmpeg_i": [
            "-protocol_whitelist", "file", "-format_whitelist", "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm",
        ]},
    }
    with _Downloader(options) as client:
        info = client.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
    # A size limit can stop yt-dlp without raising DownloadError. Never return partial tracks.
    if not info or not Path(f"clip.{info['ext']}").is_file():
        raise ValueError("File too large or incomplete")
    print("audio" if info.get("vcodec") == "none" else "video")


if __name__ == "__main__":
    _, key, mode, height, limit, quality = sys.argv
    # Also bound unknown lengths, intermediate files and the merged result.
    resource.setrlimit(resource.RLIMIT_FSIZE, (int(limit), int(limit)))
    sys.addaudithook(_public_socket)
    try:
        download(key, mode, int(height), int(limit), quality == "small")
    except Exception as error:
        # Keep worker tracebacks out of the parent process's diagnostic classifier.
        sys.exit(str(error))
