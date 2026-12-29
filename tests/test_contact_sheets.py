"""Verify layouts and timing with synthetic video frames, without a model or network."""

import unittest
from io import BytesIO
from unittest.mock import patch

from PIL import Image, ImageDraw

from gaia_agent.tools.contact_sheets import contact_sheets


def jpeg(color="white", size=(320, 180)):
    """Make one small input with a metadata marker that should stay out of the result."""
    data = BytesIO()
    Image.new("RGB", size, color).save(data, "JPEG", exif=b"Exif\0\0private-marker")
    return data.getvalue()


class ContactSheetTests(unittest.TestCase):
    def test_orders_frames_and_labels_by_presentation_time(self):
        frames = {35.52: jpeg("blue"), 35: jpeg("red")}
        with patch.object(ImageDraw.ImageDraw, "text", autospec=True,
                          side_effect=ImageDraw.ImageDraw.text) as labels:
            page, = contact_sheets(frames)
        self.assertEqual([call.args[2] for call in labels.call_args_list], ["35.000 s", "35.520 s"])
        self.assertNotIn(b"private-marker", page)
        with Image.open(BytesIO(page)) as sheet:
            self.assertEqual((sheet.format, sheet.size), ("JPEG", (640, 208)))
            self.assertGreater(sheet.getpixel((160, 90))[0], 240)
            self.assertGreater(sheet.getpixel((480, 90))[2], 240)
            self.assertLess(max(sheet.getpixel((320, 90))), 60)
            for center in (160, 480):
                band = sheet.crop((center - 80, 182, center + 80, 206)).convert("L")
                self.assertGreater(band.getextrema()[1], 230)

    def test_paginates_without_losing_the_end_of_the_clip(self):
        sample = jpeg()
        for height, count, full, last in (
            (180, 17, (1280, 832), (320, 208)),
            (360, 7, (1280, 1200), (640, 400)),
        ):
            with self.subTest(height=height):
                frames = dict.fromkeys(range(count), sample)
                frames[count - 1] = jpeg("red")
                first, final = contact_sheets(frames, height=height)
                with Image.open(BytesIO(first)) as sheet:
                    self.assertEqual(sheet.size, full)
                with Image.open(BytesIO(final)) as sheet:
                    self.assertEqual(sheet.size, last)
                    self.assertLess(sheet.getpixel((last[0] // 2, height // 2))[2], 20)

    def test_centers_portrait_and_small_frames_without_stretching(self):
        page, = contact_sheets({0: jpeg(size=(180, 360)), 1: jpeg(size=(80, 40))})
        with Image.open(BytesIO(page)) as sheet:
            # The portrait fills the height. The tiny frame keeps its 80 × 40 pixels.
            for point in ((160, 8), (160, 170), (480, 90)):
                self.assertGreater(min(sheet.getpixel(point)), 235)
            for point in ((100, 90), (220, 90), (480, 55), (430, 90)):
                self.assertLess(max(sheet.getpixel(point)), 40)

    def test_empty_input_and_invalid_dimensions(self):
        self.assertEqual(contact_sheets({}), [])
        for height in (0, 180.0, 240, "360"):
            with self.subTest(height=height), self.assertRaises(ValueError):
                contact_sheets({}, height=height)
