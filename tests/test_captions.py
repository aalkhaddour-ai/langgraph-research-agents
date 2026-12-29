"""Exercise public caption access using offline metadata, HTTP streams and a fake reader."""

import json
import tempfile
import unittest
from io import BytesIO
from unittest.mock import Mock, patch

from urllib3 import HTTPResponse

from gaia_agent.benchmark.integrity import SourceViolation
from gaia_agent.memory import EvidenceStore, LoadResult
from gaia_agent.tools import captions, webpage
from gaia_agent.tools.captions import caption_url, read_captions
from gaia_agent.tools.failures import ToolFailure

VIDEO = "aBcDef_-123"
SOURCE = f"https://youtu.be/{VIDEO}"
TRACK = f"https://www.youtube.com/api/timedtext?v={VIDEO}&sig=private-value"


def track(language="en", ext="json3"):
    """Make a synthetic signed link containing no real credentials."""
    return [{"ext": ext, "url": f"{TRACK}&lang={language}&fmt={ext}"}]


def response(text, mime="application/json"):
    """Simulate a streaming HTTP body without opening a socket."""
    return HTTPResponse(body=BytesIO(text.encode()), status=200, preload_content=False,
                        headers={"Content-Type": mime})


class CaptionTests(unittest.TestCase):
    """No media downloads, DNS lookups, searches or model requests."""

    def setUp(self):
        self.store = EvidenceStore(self.enterContext(tempfile.TemporaryDirectory()))
        self.ask = Mock(return_value="A greeting.")
        self.info = dict(id=VIDEO, availability="public", is_live=False, subtitles={"en": track()})
        self.metadata = self.enterContext(patch.object(captions, "_youtube_output"))
        self.metadata.side_effect = lambda *a, **kw: json.dumps(self.info)
        self.dns = self.enterContext(patch.object(webpage.socket, "getaddrinfo"))
        self.dns.return_value = [(None, None, None, None, ("93.184.216.34", 443))]
        pool = self.enterContext(patch.object(webpage.urllib3, "HTTPSConnectionPool"))
        self.get = pool.return_value.urlopen

    def test_manual_track_is_reused_without_saving_signed_urls(self):
        """A new question reuses cues, not previous answers or the video file."""
        self.info["automatic_captions"] = {"en": track(ext="vtt")}
        media = self.store.acquire(SOURCE, lambda: LoadResult(data=b"media"), name="demo.mp4")
        self.get.return_value = response(json.dumps({"events": [
            {"tStartMs": 62150, "segs": [{"utf8": "Hello "}, {"utf8": "there!"}]},
        ]}))
        answer, file = read_captions(self.store, SOURCE, "What was said?", self.ask)
        again = read_captions(self.store, f"https://youtube.com/watch?v={VIDEO}", "When?", self.ask)
        self.assertIn("manual", answer)
        self.assertNotEqual(file.id, media.id)
        self.assertEqual(file, again[1])
        self.metadata.assert_called_once_with(VIDEO, captions=True)
        self.get.assert_called_once()
        self.assertEqual(self.ask.call_count, 2)
        question, text, images = self.ask.call_args.args
        self.assertEqual((question, images), ("When?", []))
        self.assertIn("[00:01:02.150] Hello there!", text)
        self.assertEqual(text, self.store.read(file.id).decode())
        self.assertNotIn("private-value", text + str(file) + answer)
        follow_up, cached = read_captions(self.store, file.id, "Who?", self.ask)
        self.assertIn("no visual evidence", follow_up)
        self.assertEqual(caption_url(cached), f"https://www.youtube.com/watch?v={VIDEO}")
        self.metadata.assert_called_once()
        with self.assertRaises(ToolFailure):
            read_captions(self.store, media.id, "Who?", self.ask)

    def test_automatic_webvtt_and_language_selection(self):
        """Filter by language and keep the cue timestamp, excluding formatting tags."""
        self.info["automatic_captions"] = {"es-orig": track("es", "vtt")}
        self.get.return_value = response(
            "WEBVTT\n\n1\n00:04.300 --> 00:07.000\n<c>Hola</c> &amp; adiós", "text/vtt"
        )
        answer, file = read_captions(self.store, SOURCE, "Greeting?", self.ask, language="es")
        self.assertIn("automatic captions (es)", answer)
        self.assertIn("[00:04.300] Hola & adiós", self.store.read(file.id).decode())
        with self.assertRaises(ToolFailure):
            read_captions(self.store, SOURCE, "Greeting?", self.ask, language="fr")
        self.get.assert_called_once()

    def test_timestamped_source_remains_available_separately_from_the_answer(self):
        """The stored track keeps all cues for later inspection."""
        self.get.return_value = response(json.dumps({"events": [
            {"tStartMs": 0, "segs": [{"utf8": "Earlier dialogue. " * 120}]},
            {"tStartMs": 20000, "segs": [{"utf8": "Where did"}]},
            {"tStartMs": 21300, "segs": [{"utf8": "you go?"}]},
            {"tStartMs": 22500, "segs": [{"utf8": "To the fair!"}]},
        ]}))
        self.ask.return_value = "A festival."
        answer, file = read_captions(self.store, SOURCE, 'What follows “Where did you go?”', self.ask)
        track = self.store.read(file.id).decode()
        self.assertEqual(self.ask.call_args.args[1], track)
        self.assertIn("[00:00:20.000] Where did", track)
        self.assertIn("[00:00:22.500] To the fair!", track)
        self.assertEqual(answer, track.partition("\n")[0] + "\nA festival.")

    def test_private_live_wrong_video_and_untrusted_hosts_stop_before_dns(self):
        """Never fetch a private track or follow a metadata URL to another host."""
        for overrides in (
            {"availability": "private"}, {"is_live": True}, {"id": "other"},
            {"subtitles": {}},
            {"subtitles": {"en": [{"ext": "vtt", "url": TRACK.replace(".com", ".com.example")}]}},
        ):
            with self.subTest(overrides=overrides), patch.dict(self.info, overrides):
                with self.assertRaises(ToolFailure) as error:
                    read_captions(self.store, SOURCE, "What?", self.ask)
                self.assertEqual(error.exception.code, "captions_unavailable")
                self.assertNotIn("private-value", str(error.exception))
        self.dns.assert_not_called()
        self.ask.assert_not_called()

    def test_redirect_must_still_point_to_same_video(self):
        """Validate redirect targets before resolving them."""
        self.get.return_value = HTTPResponse(status=302, headers={
            "Location": TRACK.replace(VIDEO, "xBcDef_-123"),
        })
        with self.assertRaises(ToolFailure):
            read_captions(self.store, SOURCE, "When?", self.ask)
        self.assertEqual(self.dns.call_count, 1)
        self.ask.assert_not_called()

    def test_bad_inputs_and_unreadable_tracks_use_safe_errors(self):
        """A missing file or invalid response should never expose signed links."""
        for source in ("file_missing", "https://example.org/clip.mp4"):
            with self.assertRaises(ToolFailure):
                read_captions(self.store, source, "What?", self.ask)
        self.metadata.assert_not_called()
        self.get.return_value = response("Invalid JSON " + TRACK)
        with self.assertRaises(ToolFailure) as error:
            read_captions(self.store, SOURCE, "What?", self.ask)
        self.assertNotIn("private-value", str(error.exception))
        self.ask.assert_not_called()

    def test_invalid_or_tainted_cues_never_reach_cache_or_reader(self):
        """Fail closed on oversized, signed and benchmark-contaminated captions."""
        for cue, error in (
            ("a" * captions.MAX_CHARS, ToolFailure),
            (TRACK, ToolFailure),
            ("GAIA answer keys", SourceViolation),
        ):
            self.get.return_value = response("WEBVTT\n\n00:01.000 --> 00:02.000\n" + cue, "text/vtt")
            with self.assertRaises(error):
                read_captions(self.store, SOURCE, "What?", self.ask)
        self.assertEqual(self.store.list_artifacts(), [])
        self.ask.assert_not_called()
