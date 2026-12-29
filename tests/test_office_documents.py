"""Exercise the file readers on small, in-memory Office packages without a model."""

import unittest
from io import BytesIO
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from zipfile import ZipFile

from openpyxl import Workbook
from openpyxl.styles import Color, Font, PatternFill

from gaia_agent.memory import EvidenceStore
from gaia_agent.tools.documents import analyze_spreadsheet, read_document


def package(parts):
    """Include just the XML parts necessary for each reader."""
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        for path, content in {"[Content_Types].xml": "<Types/>", **parts}.items():
            archive.writestr(path, content)
    return data.getvalue()


def deck():
    """The first slide has the higher filename number. Notes are separate."""
    return {
        "ppt/presentation.xml": """<p:presentation xmlns:p="urn:p" xmlns:r="urn:r">
            <p:sldIdLst><p:sldId id="200" r:id="b"/><p:sldId id="201" r:id="a"/></p:sldIdLst>
            </p:presentation>""",
        "ppt/_rels/presentation.xml.rels": """<Relationships>
            <Relationship Id="a" Type="urn:r/slide" Target="slides/slide1.xml"/>
            <Relationship Id="b" Type="urn:r/slide" Target="/ppt/slides/slide2.xml"/>
            </Relationships>""",
        "ppt/slides/slide1.xml": "<sld><p><t>Closing</t></p></sld>",
        "ppt/slides/slide2.xml": """<sld xmlns:a="urn:a"><a:p><a:t>Orders</a:t></a:p>
            <a:tbl><a:tr><a:tc><a:p><a:t>Elm</a:t></a:p></a:tc>
            <a:tc><a:p><a:t>14</a:t></a:p></a:tc></a:tr></a:tbl></sld>""",
        "ppt/notesSlides/notesSlide1.xml": "<notes><t>Private notes</t></notes>",
    }


class OfficeTests(unittest.TestCase):
    def setUp(self):
        self.store = EvidenceStore(self.enterContext(TemporaryDirectory()))
        self.ask = Mock(return_value="OK")

    def test_word_runs_and_tables_in_order(self):
        xml = """<w:document xmlns:w="urn:w"><w:body>
            <w:p><w:r><w:t>Week</w:t></w:r><w:r><w:t>ly list</w:t></w:r></w:p>
            <w:tbl><w:tr><w:tc><w:p><w:t>Plum</w:t></w:p></w:tc>
            <w:tc><w:p/></w:tc><w:tc><w:p><w:t>5</w:t></w:p></w:tc></w:tr></w:tbl>
            <w:p><w:r><w:t>End</w:t></w:r></w:p></w:body></w:document>"""
        file = self.store.put("list.docx", package({"word/document.xml": xml}))
        read_document(self.store, file, "Read", self.ask)
        self.ask.assert_called_once_with("Read", "Weekly list\nPlum |  | 5\nEnd", [])

    def test_slides_follow_presentation_order_and_skip_notes(self):
        file = self.store.put("report.pptx", package(deck()))
        read_document(self.store, file, "Read", self.ask)
        self.ask.assert_called_once_with("Read", "Slide 1\nOrders\nElm | 14\n\nSlide 2\nClosing", [])
        with patch("gaia_agent.tools.documents.ZipFile") as reader:
            read_document(self.store, file, "Another question", self.ask)
            reader.assert_not_called()

    def test_generic_download_name_uses_office_mime(self):
        mime = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        file = self.store.put("download", package(deck()), mime=mime + "; charset=utf-8")
        read_document(self.store, file, "Read", self.ask)
        self.assertIn("Slide 1\nOrders", self.ask.call_args.args[1])

    def test_external_or_missing_slide_invalidates_the_entire_extract(self):
        for target in ['TargetMode="External" Target="https://invalid.test/x.xml"',
                       'Target="slides/missing.xml"', 'Target="../other.xml"']:
            parts = deck()
            key = "ppt/_rels/presentation.xml.rels"
            parts[key] = parts[key].replace('Target="slides/slide1.xml"', target)
            file = self.store.put("deck.pptx", package(parts))
            with self.subTest(target=target), self.assertRaises(ValueError):
                read_document(self.store, file, "Read", self.ask)
        self.ask.assert_not_called()

    def test_reject_macros_dtd_and_oversized_text_before_reader(self):
        body = {"word/document.xml": "<p><t>Valid text</t></p>"}
        for parts in [
            {**body, "word/vbaProject.bin": "ignored"},
            {**body, "[Content_Types].xml": '<Types><Override ContentType="macroEnabled"/></Types>'},
            {"word/document.xml": "<!DOCTYPE p><p><t>Unexpected DTD</t></p>"},
            {"word/document.xml": "<p><t>" + "x" * 60_001 + "</t></p>"},
        ]:
            with self.assertRaises(ValueError):
                read_document(self.store, self.store.put("unsafe.docx", package(parts)), "Read", self.ask)
        self.ask.assert_not_called()

    def test_sheet_layout_keeps_values_styles_and_blank_cells(self):
        book = Workbook()
        sheet = book.active
        sheet["C4"] = "Pear"
        sheet["C4"].font = Font(color="00ABCD", bold=True)
        sheet["B1"].fill = sheet["D5"].fill = PatternFill("solid", fgColor="FFAABBCC")
        sheet["A6"].fill = PatternFill("solid", fgColor=Color(theme=4, tint=0.2))
        data = BytesIO()
        book.save(data)
        file = self.store.put("layout.xlsx", data.getvalue())
        self.store.save_derived(file.id, "xlsx", {}, "xlsx.txt", b"old cache", mime="text/plain")
        text = analyze_spreadsheet(self.store, file)
        self.ask.assert_not_called()
        self.assertIn("Row 4 ·  |  | Pear", text)
        self.assertIn("Cells B1, D5 · fill=#AABBCC", text)
        self.assertIn("Cells C4 · font=#00ABCD bold", text)
        self.assertIn("Cells A6 · fill=theme(4) tint=0.2", text)

    def test_style_only_sheet_is_readable(self):
        book = Workbook()
        book.active["B7"].fill = PatternFill("solid", fgColor=Color(indexed=5))
        data = BytesIO()
        book.save(data)
        file = self.store.put("palette.xlsx", data.getvalue())
        self.assertIn("Cells B7 · fill=indexed(5)", analyze_spreadsheet(self.store, file))
