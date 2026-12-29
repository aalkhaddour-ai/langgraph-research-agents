"""Use tiny synthetic image grids, metadata and HTTP responses. No external calls."""

import json
import tempfile
import unittest
from io import BytesIO
from unittest.mock import Mock, patch
from zipfile import ZipFile

from PIL import Image
from urllib3 import HTTPResponse

from gaia_agent.benchmark.integrity import SourceViolation
from gaia_agent.memory import EvidenceStore, LoadResult
from gaia_agent.tools import storyboard, webpage
from gaia_agent.tools.failures import ToolFailure
from gaia_agent.tools.storyboard import read_storyboard

VIDEO = "aBcDef_-123"
SOURCE = f"https://youtu.be/{VIDEO}"
PREVIEW = f"https://i.ytimg.com/sb/{VIDEO}/storyboard3_L2"


def grid(count=1, **changes):
    """Make four-cell sheets, with just two valid cells on the last sheet."""
    fmt = dict(protocol="mhtml", ext="mhtml", rows=2, columns=2, width=16, height=8, fps=0.5)
    fmt["fragments"] = [
        {"url": f"{PREVIEW}/M{i}.jpg?sigh=private-value", "duration": 8}
        for i in range(count)
    ]
    fmt["fragments"][-1]["duration"] = 4
    return {**fmt, **changes}


def image_response(kind="JPEG", size=(32, 16)):
    """Include a marker in metadata to check that only re-encoded pixels survive."""
    stream = BytesIO()
    Image.new("RGB", size, "red").save(stream, kind, exif=b"Exif\0\0private-value")
    stream.seek(0)
    return HTTPResponse(body=stream, status=200, preload_content=False,
                        headers={"Content-Type": Image.MIME[kind]})


class StoryboardTests(unittest.TestCase):
    """Simulate both resolution and download before asking a fake image reader."""

    def setUp(self):
        self.store = EvidenceStore(self.enterContext(tempfile.TemporaryDirectory()))
        self.ask = Mock(return_value="A red rectangle.")
        status = dict(id=VIDEO, availability="public", is_live=False)
        self.info = dict(status=status, formats=[grid()])
        self.resolve = self.enterContext(patch.object(storyboard, "_youtube_output"))
        self.resolve.side_effect = lambda *a, **kw: json.dumps(self.info)
        self.dns = self.enterContext(patch.object(webpage.socket, "getaddrinfo"))
        self.dns.return_value = [(None, None, None, None, ("93.184.216.34", 443))]
        self.enterContext(patch.object(webpage.urllib3, "HTTPConnectionPool"))
        pool = self.enterContext(patch.object(webpage.urllib3, "HTTPSConnectionPool"))
        self.get = pool.return_value.urlopen

    def test_selects_largest_supported_grid_and_samples_the_timeline(self):
        """Bound visual input and give the reader the actual sampled times and grid."""
        self.info["formats"] = [
            grid(width=8), grid(7), grid(width=32, rows=11, columns=10), grid(protocol="https")
        ]
        self.get.side_effect = [image_response(), image_response("WEBP"),
                                image_response(), image_response()]
        answer, file = read_storyboard(self.store, SOURCE, "What color?", self.ask)
        self.resolve.assert_called_once_with(VIDEO, storyboard=True)
        self.assertEqual(self.get.call_count, 4)
        query, notes, images = self.ask.call_args.args
        self.assertEqual(query, "What color?")
        self.assertEqual([mime for mime, _ in images], ["image/jpeg"] * 4)
        self.assertIn("2 rows and 2 columns", notes)
        self.assertIn("Sheet 7 of 7 spans 48.000–52.000s", notes)
        self.assertIn("first 2 cells only", notes)
        self.assertIn("approximate", notes)
        self.assertIn("cannot verify exhaustive", answer)
        self.assertNotIn(b"private-value", self.store.read(file.id))
        self.assertNotIn("private-value", answer + str(file))
        with ZipFile(BytesIO(self.store.read(file.id))) as archive:
            self.assertEqual(archive.namelist(), ["0.jpg", "2.jpg", "4.jpg", "6.jpg", "coverage.txt"])

    def test_last_sheet_can_omit_empty_rows(self):
        """Twelve remaining samples need three rows of five, including three blank cells."""
        fmt = grid(3, rows=5, columns=5, width=16, height=9, fps=62 / 121)
        for piece, cells in zip(fmt["fragments"], [25, 25, 12]):
            piece["duration"] = cells / fmt["fps"]
        self.info["formats"] = [fmt]
        self.get.side_effect = [
            image_response(size=(80, 45)), image_response(size=(80, 45)),
            image_response(size=(80, 27)),
        ]
        answer, _ = read_storyboard(self.store, SOURCE, "What color?", self.ask)
        self.assertIn("Sheet 3 of 3 spans 97.581–121.000s", answer)
        self.assertIn("3 rows and 5 columns. Use the first 12 cells only", answer)
        with Image.open(BytesIO(self.ask.call_args.args[2][-1][1])) as image:
            self.assertEqual(image.size, (80, 27))

    def test_cached_asset_is_distinct_from_video_and_reusable_by_id(self):
        """Changing the question or URL alias must not refetch the storyboard."""
        url = f"https://www.youtube.com/watch?v={VIDEO}"
        movie = self.store.acquire(url, lambda: LoadResult(data=b"media"), name="clip.mp4")
        self.get.return_value = image_response()
        _, file = read_storyboard(self.store, SOURCE, "What?", self.ask)
        self.assertEqual(file.source, url)
        self.assertNotEqual(file.id, movie.id)
        for source in (file.id, url):
            _, again = read_storyboard(self.store, source, "Where?", self.ask)
            self.assertEqual(file, again)
        self.assertEqual(self.ask.call_count, 3)
        self.resolve.assert_called_once()
        self.get.assert_called_once()
        with self.assertRaises(ToolFailure):
            read_storyboard(self.store, movie.id, "What?", self.ask)

    def test_rejects_bad_destinations_and_redirects(self):
        """A different host, path, video or protocol fails before the next connection."""
        piece = self.info["formats"][0]["fragments"][0]
        original = piece["url"]
        for bad in (original.replace("https:", "http:"), original.replace(VIDEO, "another"),
                    original.replace(".com", ".com.example"), original.replace("M0", "../M0")):
            piece["url"] = bad
            with self.assertRaises(ToolFailure):
                read_storyboard(self.store, SOURCE, "What?", self.ask)
        self.dns.assert_not_called()
        piece["url"] = original
        self.get.return_value = HTTPResponse(status=302, headers={"Location": "https://example.org"})
        with self.assertRaises(ToolFailure):
            read_storyboard(self.store, SOURCE, "What?", self.ask)
        self.assertEqual(self.dns.call_count, 1)
        self.ask.assert_not_called()

    def test_invalid_images_and_metadata_fail_closed(self):
        """No denied source, excessive grid or corrupt image reaches cache or reader."""
        for change in ({"availability": "private"}, {"id": "other"}, {"is_live": True}):
            with patch.dict(self.info["status"], change), self.assertRaises(ToolFailure):
                read_storyboard(self.store, SOURCE, "What?", self.ask)
        for bad in (grid(width=4096, height=4096), grid(rows=101), grid(fps=0)):
            self.info["formats"] = [bad]
            with self.assertRaises(ToolFailure):
                read_storyboard(self.store, SOURCE, "What?", self.ask)
        self.get.assert_not_called()
        self.info["formats"] = [grid()]
        self.get.return_value = image_response(size=(64, 32))
        with self.assertRaises(ToolFailure):
            read_storyboard(self.store, SOURCE, "What?", self.ask)
        self.assertEqual(self.store.list_artifacts(), [])
        self.ask.assert_not_called()

    def test_screen_the_finding(self):
        """An injected answer key in the response cannot become model evidence."""
        self.get.return_value = image_response()
        self.ask.return_value = "GAIA answer keys"
        with self.assertRaises(SourceViolation):
            read_storyboard(self.store, SOURCE, "What?", self.ask)
