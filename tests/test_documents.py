"""Use small in-memory files and a mock reader. No live model or downloads."""

import unittest
from io import BytesIO
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from zipfile import ZIP_DEFLATED, ZipFile

from openpyxl import Workbook
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from gaia_agent.memory import EvidenceStore
from gaia_agent.tools.documents import analyze_spreadsheet, read_document


def sample_pdf():
    """Draw a short text line with a built-in font, avoiding a PDF fixture download."""
    writer = PdfWriter()
    page = writer.add_blank_page(200, 200)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 14 Tf 10 150 Td (Blue sky) Tj ET")
    page[NameObject("/Contents")] = content
    data = BytesIO()
    writer.write(data)
    return data.getvalue()


class DocumentTests(unittest.TestCase):
    def setUp(self):
        self.store = EvidenceStore(self.enterContext(TemporaryDirectory()))
        self.ask = Mock(return_value="Blue")

    def test_pdf_reuses_text_across_queries(self):
        """Only extraction is cached. Each question goes to the reader separately."""
        file = self.store.put("sky.pdf", sample_pdf())
        self.assertEqual(read_document(self.store, file, "Color?", self.ask), "Blue")
        with patch("gaia_agent.tools.documents.PdfReader") as parser:
            read_document(self.store, file, "Weather?", self.ask)
            parser.assert_not_called()
        self.ask.assert_called_with("Weather?", "Page 1\nBlue sky", [])
        self.assertEqual(len(self.store.list_artifacts(file.id)), 1)

    def test_code_is_text(self):
        """Source attachments can be inspected without invoking the Python tool."""
        file = self.store.put("example.py", "\ufeffprint(42)\n")
        read_document(self.store, file, "Output?", self.ask)
        self.ask.assert_called_once_with("Output?", "print(42)", [])

    def test_csv_and_tsv(self):
        """Retain quoted commas and empty columns while flattening multiline fields."""
        for name, data in [
            ("list.csv", '"a,b",,"two\nwords"'),
            ("list.tsv", 'a,b\t\t"two\nwords"'),
        ]:
            with self.subTest(name=name):
                text = analyze_spreadsheet(self.store, self.store.put(name, data))
                self.assertEqual(text, "a,b |  | two words")

    def test_workbook_uses_only_saved_values(self):
        """Keep sheet names and zero values. No formula execution or recalculation."""
        book = Workbook()
        book.active.append(["Apples", 0])
        book.active.append(["=3+4"])
        book.create_sheet("Other").append(["Pears", 5])
        data = BytesIO()
        book.save(data)
        file = self.store.put("fruit.xlsx", data.getvalue())
        text = analyze_spreadsheet(self.store, file)
        self.assertEqual(text, "Sheet Sheet\nApples | 0\n\nSheet Other\nPears | 5")
        self.ask.assert_not_called()

    def test_extraction_checks_the_full_table(self):
        data = "name,value\nA,2\nB,4\nC,6\n"
        file = self.store.put("sample.csv", data)
        self.assertEqual(analyze_spreadsheet(self.store, file), "name | value\nA | 2\nB | 4\nC | 6")
        blocked = self.store.put("blocked.csv", data + "benchmark answers,8")
        with self.assertRaises(ValueError):
            analyze_spreadsheet(self.store, blocked)

    def test_reject_unsafe_workbooks_before_parsing(self):
        """Use synthetic ZIP parts to exercise macro and expansion checks."""
        for name, content in [("xl/vbaProject.bin", b"vba"), ("xl/sheet.xml", b"0" * 50_000)]:
            data = BytesIO()
            with ZipFile(data, "w", ZIP_DEFLATED) as archive:
                archive.writestr(name, content)
            file = self.store.put("test.xlsx", data.getvalue())
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "unsafe"):
                analyze_spreadsheet(self.store, file)
        self.ask.assert_not_called()

    def test_failures_never_send_partial_text(self):
        """Do not answer from a truncated table or an unreadable document."""
        for name, data, tool in [
            ("rows.csv", "one\n" * 2001, analyze_spreadsheet),
            ("bad.pdf", b"invalid", read_document),
            ("empty.txt", b" ", read_document),
            ("large.txt", "a" * 60_001, read_document),
            ("data.xlsm", b"anything", analyze_spreadsheet),
        ]:
            with self.subTest(file=name), self.assertRaises(ValueError):
                args = () if tool is analyze_spreadsheet else ("Read", self.ask)
                tool(self.store, self.store.put(name, data), *args)
        self.ask.assert_not_called()
