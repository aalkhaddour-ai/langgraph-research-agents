"""Use synthetic public DNS, response bodies and video metadata. Never fetch a URL."""

import json
import subprocess
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from urllib3 import HTTPResponse

from gaia_agent.tools import _youtube, sources, webpage
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.sources import _youtube_output, fetch_url, fetch_youtube, page_text

VIDEO = "aBcDef_-123"
WATCH = f"https://www.youtube.com/watch?v={VIDEO}"


def stream(label, **options):
    """Provide an offline inventory for the real yt-dlp format selector."""
    data = dict(protocol="https", ext="mp4", height=360, vcodec="avc1", acodec="aac",
                format_id=label, format=label, url="https://media.googlevideo.com/videoplayback")
    return {**data, **options}


def completed(command, *, cwd, data=b"video", kind=b"video", ext="mp4", **kwargs):
    """Model the worker's fixed filename and short track marker."""
    Path(cwd, f"clip.{ext}").write_bytes(data)
    return subprocess.CompletedProcess(command, 0, stdout=kind, stderr=b"")


def response(data=b"", mime="text/html", status=200, **headers):
    """Return an unread stream so byte limits are exercised while reading."""
    return HTTPResponse(
        body=BytesIO(data), preload_content=False, status=status,
        headers={"Content-Type": mime, **headers},
    )


class SourceTests(unittest.TestCase):
    """Check acquisition separately from any cache, media parser or model."""

    def setUp(self):
        """Replace network and metadata resolution before handling any input."""
        self.dns = self.enterContext(patch.object(webpage.socket, "getaddrinfo"))
        self.dns.return_value = [(None, None, None, None, ("93.184.216.34", 443))]
        self.https = self.enterContext(patch.object(webpage.urllib3, "HTTPSConnectionPool"))
        self.http = self.enterContext(patch.object(webpage.urllib3, "HTTPConnectionPool"))
        self.resolve = self.enterContext(patch.object(subprocess, "run"))
        self.resolve.return_value.stdout = b"{}"
        self.resolve.return_value.stderr = b""
        self.enterContext(patch.object(sources.shutil, "which", return_value="/usr/bin/node"))
        self.enterContext(patch.object(sources, "find_spec", return_value=True))

    def test_html_retains_original_bytes_and_charset(self):
        """One download can serve both the raw asset and the text reader."""
        raw = "<nav>menu</nav><p>Café</p>".encode("latin-1")
        kind = "text/html; charset=iso-8859-1"
        self.https.return_value.urlopen.return_value = response(raw, kind)
        data, name, mime = fetch_url("https://example.org/a%20page.html?id=7")
        self.assertEqual((data, name, mime), (raw, "a page.html", kind))
        self.assertEqual(page_text(data, mime), "Café")
        self.resolve.assert_not_called()

    def test_direct_media_keeps_binary_data_without_trusting_file_paths(self):
        """A remote filename must never include a directory."""
        data = b"\x00\xff\x01"
        self.http.return_value.urlopen.return_value = response(
            data, "audio/mpeg", **{"Content-Disposition": 'attachment; filename="../../clip.mp3"'}
        )
        self.assertEqual(fetch_url("http://example.org/download"), (data, "clip.mp3", "audio/mpeg"))
        self.resolve.assert_not_called()

    def test_byte_limits_apply_with_and_without_lengths(self):
        """HTML is smaller than the media budget and cannot claim a false length."""
        with patch.object(webpage, "MAX_BYTES", 4), patch.object(sources, "MAX_BYTES", 8):
            for body in (
                response(b"12345"),
                response(b"123456789", "video/mp4"),
                response(b"", "video/mp4", **{"Content-Length": "9"}),
            ):
                self.https.return_value.urlopen.return_value = body
                with self.assertRaisesRegex(ValueError, "too large"):
                    fetch_url("https://example.org/asset")

    def test_private_redirect_is_rejected(self):
        """Binary acquisition must check redirects just as the page tool does."""
        self.dns.side_effect = [self.dns.return_value, [(None, None, None, None, ("127.0.0.1", 80))]]
        self.https.return_value.urlopen.return_value = response(status=302, Location="http://local")
        with self.assertRaisesRegex(ValueError, "public"):
            fetch_url("https://example.org/asset")
        self.http.assert_not_called()

    def test_public_video_links_resolve_only_the_canonical_id(self):
        """One isolated worker transfers the recording. The page client stays idle."""
        self.resolve.side_effect = completed
        for url in (WATCH + "&list=extra", f"https://youtu.be/{VIDEO}?si=extra",
                    f"https://youtube.com/shorts/{VIDEO}", f"https://www.youtube.com/embed/{VIDEO}"):
            self.assertEqual(fetch_url(url), (b"video", f"{VIDEO}.mp4", "video/mp4"))
            command = self.resolve.call_args.args[0]
            self.assertEqual(command[-5:], [VIDEO, "both", "720", "100000000", "best"])
            self.assertIn("-I", command)
            self.assertEqual(Path(command[3]).name, "_youtube.py")
            options = self.resolve.call_args.kwargs
            self.assertFalse(Path(options["cwd"]).exists())
            self.assertEqual(options["env"]["HOME"], options["cwd"])
            self.assertEqual(set(options["env"]), {"PATH", "HOME", "TMPDIR", "LANG", "YTDLP_NO_PLUGINS"})
            self.assertEqual(options["env"]["YTDLP_NO_PLUGINS"], "1")
        self.https.assert_not_called()

    def test_rejects_nonvideo_targets_and_credentials(self):
        """Prevent passing a playlist, credentials or arbitrary data to the adapter."""
        for url in (
            "https://youtube.com/playlist?list=123",
            "https://user@youtu.be/aBcDef_-123",
            "https://youtube.com/watch?v=aBcDef_-123&v=12345678901",
            "https://youtu.be/invalid",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                fetch_url(url)
        self.resolve.assert_not_called()
        self.dns.assert_not_called()

    def test_failed_or_redirected_video_never_returns_fallback_html(self):
        """Reject foreign redirects, HTML responses, partial files and wrong tracks."""
        url = stream("clip")["url"]
        redirect = Mock(url=url, is_redirect=True, headers={
            "Location": "https://media.googlevideo.com.example.org/videoplayback"
        })
        with self.assertRaisesRegex(_youtube.RequestError, "destination"):
            _youtube._check_response(redirect)
        with self.assertRaisesRegex(_youtube.RequestError, "Invalid media"):
            _youtube._check_response(Mock(url=url, is_redirect=False, ok=True,
                                          headers={"Content-Type": "text/html"}))
        for kind, ext in ((b"video", "mp4.part"), (b"audio", "webm")):
            self.resolve.side_effect = lambda *a, **kw: completed(*a, **kw, kind=kind, ext=ext)
            with self.assertRaises(ToolFailure) as error:
                fetch_youtube(WATCH, "visual")
            self.assertEqual(error.exception.code, "invalid_response")

    def test_selects_only_compatible_tracks(self):
        """Exercise yt-dlp's actual selectors, including FFmpeg and low-quality fallbacks."""
        formats = [
            stream("combined"), stream("audio", vcodec="none", ext="m4a"),
            stream("sd", acodec="none"), stream("hd", height=720, acodec="none"),
            stream("large", filesize=10**9, acodec="none"), stream("4k", height=2160, acodec="none"),
            stream("unsafe", protocol="http"), stream("playlist", protocol="m3u8_native"),
        ]
        with _youtube._Downloader({"quiet": True, "check_formats": False}, auto_init=False) as client:
            for mode, merge, smaller, expected in (
                ("visual", True, False, "hd"), ("visual", True, True, "sd"),
                ("audio", True, False, "audio"), ("both", True, False, "hd+audio"),
                ("both", False, False, "combined"),
            ):
                spec = _youtube._format(mode, 720, sources.MAX_BYTES, merge, smaller)
                select = client.build_format_selector(spec)
                match, = client._select_formats(formats, select)
                self.assertEqual(match["format_id"], expected)
                if mode == "both":
                    self.assertFalse(client._select_formats([stream("silent", acodec="none")], select))

    def test_worker_transfers_only_one_matching_public_recording(self):
        """Check the native session and its filter before permitting a byte transfer."""
        with patch.object(_youtube, "_Downloader") as worker:
            client = worker.return_value.__enter__.return_value
            client.extract_info.return_value = None
            with self.assertRaisesRegex(ValueError, "incomplete"):
                _youtube.download(VIDEO, "visual", 720, sources.MAX_BYTES, False)
            client.extract_info.assert_called_once_with(WATCH, download=True)
            opts = worker.call_args.args[0]
            self.assertTrue(opts["noplaylist"])
            self.assertFalse(opts["geo_bypass"])
            self.assertFalse(opts["remote_components"])
            self.assertEqual(opts["allowed_extractors"], ["youtube"])
            allowed = opts["match_filter"]
            info = dict(id=VIDEO, availability="public", is_live=False)
            self.assertIsNone(allowed(info, incomplete=False))
            for change in (dict(id="other"), dict(availability="private"), dict(is_live=True)):
                with self.assertRaises(PermissionError):
                    allowed(info | change, incomplete=False)

    def test_track_kind_controls_mime_and_safe_file_name(self):
        """WebM can contain audio, video, or both."""
        for mode, ext, tag, mime in (
            ("audio", "webm", b"audio", "audio/webm"), ("audio", "m4a", b"audio", "audio/mp4"),
            ("visual", "webm", b"video", "video/webm"), ("both", "mkv", b"video", "video/x-matroska"),
        ):
            self.resolve.side_effect = lambda *a, **kw: completed(*a, **kw, kind=tag, ext=ext)
            self.assertEqual(fetch_youtube(WATCH, mode, quality=None), (b"video", f"{VIDEO}.{ext}", mime))
            self.assertEqual(self.resolve.call_args.args[0][-4:-2], [mode, "0"])

    def test_combined_requires_both_tracks(self):
        """Expose a typed failure so a caller can request two separate files."""
        self.resolve.side_effect = subprocess.CalledProcessError(
            1, "ignored", stderr=b"Requested format is not available")
        with self.assertRaises(ToolFailure) as error:
            fetch_url(WATCH)
        self.assertEqual(error.exception.code, "format_unavailable")
        self.resolve.assert_called_once()

    def test_unknown_sizes_fall_back_to_lower_quality(self):
        """Never read a file over the byte limit, even if the worker accepted it."""
        def download(command, **kw):
            return completed(command, data=b"12345" if command[-1] == "best" else b"OK", **kw)

        self.resolve.side_effect = download
        with patch.object(sources, "MAX_BYTES", 4):
            self.assertEqual(fetch_url(WATCH)[0], b"OK")
        self.assertEqual([call.args[0][-1] for call in self.resolve.call_args_list], ["best", "small"])

    def test_only_one_retry_for_temporary_failures(self):
        """Keep one shared retry and sanitize both stages of the failure."""
        self.resolve.side_effect = [subprocess.TimeoutExpired("private", 20),
                                    subprocess.CalledProcessError(1, "ignored", stderr=b"HTTP Error 503")]
        with self.assertRaises(ToolFailure) as error:
            fetch_url(WATCH)
        self.assertEqual(error.exception.code, "network_error")
        self.assertTrue(error.exception.retryable)
        self.assertNotIn("private", str(error.exception))
        self.assertEqual(self.resolve.call_count, 2)

    def test_dependency_and_access_errors_do_not_leak_diagnostics(self):
        """Never pass through extractor stderr or retry an explicit refusal."""
        with patch.object(sources, "find_spec", return_value=None):
            with self.assertRaises(ToolFailure) as error:
                fetch_url(WATCH)
            self.assertEqual(error.exception.code, "dependency_missing")
            self.resolve.assert_not_called()
        self.resolve.side_effect = subprocess.CalledProcessError(
            1, "ignored", stderr=b"Sign in to confirm your age. private-url",
        )
        with self.assertRaises(ToolFailure) as error:
            fetch_url(WATCH)
        self.assertEqual(error.exception.code, "access_denied")
        self.assertNotIn("private-url", str(error.exception))
        self.resolve.assert_called_once()
        self.dns.assert_not_called()

    def test_bad_stream_urls_and_access_restrictions_stop_immediately(self):
        """A lower quality is useful for size limits, never for bypassing a restriction."""
        for uri in ("http://media.googlevideo.com/videoplayback",
                    "https://user@media.googlevideo.com/videoplayback",
                    "https://media.googlevideo.com/unrelated"):
            with self.assertRaises(_youtube.RequestError):
                _youtube._check_playback(uri)
        _youtube._public_socket("socket.connect", (None, ("93.184.216.34", 443)))
        for peer in (("127.0.0.1", 443), ("::1", 443), ("93.184.216.34", 80)):
            with self.assertRaises(PermissionError):
                _youtube._public_socket("socket.connect", (None, peer))
        self.dns.assert_not_called()

        for status, code in ((403, "access_denied"), (429, "rate_limited")):
            self.resolve.reset_mock()
            self.resolve.side_effect = subprocess.CalledProcessError(
                1, "ignored", stderr=f"HTTP Error {status}: private-url".encode())
            with self.assertRaises(ToolFailure) as error:
                fetch_url(WATCH)
            self.assertEqual(error.exception.code, code)
            self.assertFalse(error.exception.retryable)
            self.assertNotIn("private-url", str(error.exception))
            self.resolve.assert_called_once()

    def test_captions_mode_requests_only_caption_inventory(self):
        """No media or timed-text downloads happen while listing available languages."""
        obj = dict(id=VIDEO, availability="public", is_live=False, subtitles={}, automatic_captions={})
        self.resolve.return_value.stdout = json.dumps(obj).encode()
        self.assertEqual(json.loads(_youtube_output(VIDEO, captions=True)), obj)
        command = self.resolve.call_args.args[0]
        self.assertEqual(command[command.index("--print") + 1],
                         "%(.{id,availability,is_live,subtitles,automatic_captions})j")
        self.assertIn("--simulate", command)
        self.dns.assert_not_called()

    def test_playback_dependencies_are_optional_for_public_information(self):
        """A missing runtime must leave alternative sources available to try."""
        with patch.object(sources.shutil, "which", return_value=None):
            for kind in ("metadata", "captions", "storyboard"):
                _youtube_output(VIDEO, **{kind: True})
                command = self.resolve.call_args.args[0]
                self.assertIn("--no-js-runtimes", command)
                self.assertNotIn("--js-runtimes", command)
                self.assertIn("--no-remote-components", command)

    def test_unknown_extractor_error_does_not_assert_an_access_denial(self):
        """An unknown error should not suggest an authentication problem."""
        self.resolve.side_effect = subprocess.CalledProcessError(1, "ignored", stderr=b"private-url")
        with self.assertRaises(ToolFailure) as error:
            fetch_url(WATCH)
        self.assertEqual(error.exception.code, "extractor_error")
        self.assertNotIn("private-url", str(error.exception))
