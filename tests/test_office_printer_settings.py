"""Printer metadata may accompany saved worksheet values but must never reach the reader."""

import unittest
from io import BytesIO
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import openpyxl

from gaia_agent.tools import documents


MANIFEST = "[Content_Types].xml"
PART = "xl/printerSettings/printerSettings27.bin"
LINKS = "xl/worksheets/_rels/sheet1.xml.rels"
MIME = b"application/vnd.openxmlformats-officedocument.spreadsheetml.printerSettings"
DEFAULT = b'<Default Extension="bin" ContentType="' + MIME + b'"/>'
OVERRIDE = b'<Override PartName="/xl/printerSettings/printerSettings27.bin" ContentType="' + MIME + b'"/>'
TARGET = b"../printerSettings/printerSettings27.bin"
LINK_TYPE = b"http://schemas.openxmlformats.org/officeDocument/2006/relationships/printerSettings"
LINK = b'<Relationship Id="rId3" Type="' + LINK_TYPE + b'" Target="' + TARGET + b'"/>'


def package(parts):
    data = BytesIO()
    with ZipFile(data, "w", ZIP_DEFLATED) as archive:
        for path, content in parts.items():
            archive.writestr(path, content)
    return data.getvalue()


class WorkbookPrinterSettingsTests(unittest.TestCase):
    @staticmethod
    def workbook_parts(*, two_sheets=False):
        book = openpyxl.Workbook()
        book.active.append(["Dahlia", 24])
        book.active.page_setup.id = "rId3"
        if two_sheets:
            other = book.create_sheet("Returns")
            other.append(["Tulip", 1])
            other.page_setup.id = "rId3"
        stream = BytesIO()
        book.save(stream)
        with ZipFile(stream) as archive:
            parts = {path: archive.read(path) for path in archive.namelist()}
        parts[MANIFEST] = parts[MANIFEST].replace(b"</Types>", DEFAULT + b"</Types>")
        parts[LINKS] = (b'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                        + LINK + b"</Relationships>")
        parts[PART] = b"\x00opaque payload, never expose as text"
        if two_sheets:
            parts[LINKS.replace("sheet1", "sheet2")] = parts[LINKS].replace(b"27.bin", b"6.bin")
            parts[PART.replace("27.bin", "6.bin")] = b"\x00another configuration"
        return parts

    @classmethod
    def setUpClass(cls):
        cls.parts = cls.workbook_parts()

    def check_rejected(self, parts):
        with patch.object(openpyxl, "load_workbook") as reader, self.assertRaises(documents._ReadError):
            documents._xlsx(package(parts))
        reader.assert_not_called()

    def test_skip_printer_bytes_entirely_and_read_saved_cells(self):
        data = package(self.parts)
        original_open = ZipFile.open
        original_load = openpyxl.load_workbook

        def guarded_open(archive, member, *args, **kwargs):
            self.assertNotEqual(getattr(member, "filename", member), PART)
            return original_open(archive, member, *args, **kwargs)

        def guarded_load(stream, **kwargs):
            with ZipFile(stream) as archive:
                self.assertNotIn(PART, archive.namelist())
            return original_load(stream, **kwargs)

        with patch.object(ZipFile, "open", guarded_open), patch.object(openpyxl, "load_workbook", guarded_load):
            self.assertEqual(documents._xlsx(data), "Sheet Sheet\nDahlia | 24")

    def test_explicit_override_and_absolute_internal_target(self):
        parts = dict(self.parts)
        parts[MANIFEST] = parts[MANIFEST].replace(DEFAULT, OVERRIDE)
        parts[LINKS] = parts[LINKS].replace(TARGET, b"/" + PART.encode()).replace(
            b'Id="rId3"', b'Id="rId3" TargetMode="Internal"')
        units = {}
        documents._xlsx(package(parts), units)
        self.assertEqual(units, {"Sheet · Row 1": "Dahlia | 24"})

    def test_multiple_sheets_with_independent_printer_settings(self):
        data = package(self.workbook_parts(two_sheets=True))
        self.assertEqual(documents._xlsx(data), "Sheet Sheet\nDahlia | 24\n\nSheet Returns\nTulip | 1")

    def test_reject_absent_conflicting_or_malicious_content_types(self):
        malicious = OVERRIDE.replace(MIME, b"application/vnd.ms-office.vbaProject")
        for declaration in (b"", malicious, DEFAULT + malicious, DEFAULT + DEFAULT,
                            DEFAULT + malicious.replace(b"27.bin", b"27.BIN"),
                            DEFAULT + b'<Override PartName="/other" ContentType="macroEnabled"/>'):
            with self.subTest(declaration=declaration):
                self.check_rejected({**self.parts, MANIFEST: self.parts[MANIFEST].replace(DEFAULT, declaration)})

    def test_reject_orphaned_aliased_or_external_binary_links(self):
        for link in (b"", LINK + LINK, LINK.replace(LINK_TYPE, b"urn:other/printerSettings"),
                     LINK.replace(b"Target=", b'TargetMode="External" Target='),
                     LINK.replace(TARGET, b"https://invalid.test/" + PART.encode()),
                     LINK.replace(TARGET, b"../extra/" + TARGET),
                     LINK.replace(TARGET, b"../printerSettings/printerSettings28.bin"),
                     LINK + b'<Relationship Id="rId4" Type="urn:activeX" Target="' + TARGET + b'"/>'):
            with self.subTest(link=link):
                self.check_rejected({**self.parts, LINKS: self.parts[LINKS].replace(LINK, link)})
        parts = dict(self.parts)
        parts["xl/worksheets/_rels/sheet8.xml.rels"] = parts.pop(LINKS)
        self.check_rejected(parts)

    def test_whole_archive_still_subject_to_binary_and_expansion_checks(self):
        for path in ("xl/vbaProject.BIN", "xl/embeddings/object.bin", "xl/printerSettings/../other.bin",
                     "xl/printerSettings/printerSettings2.bin"):
            with self.subTest(path=path):
                self.check_rejected({**self.parts, path: b"another binary"})
        self.check_rejected({**self.parts, PART: b"0" * 100_000})

    def test_word_cannot_borrow_the_workbook_exception(self):
        word = {"word/document.xml": b"<p><t>Ordinary document</t></p>"}
        self.assertEqual(documents._office(package({**word, MANIFEST: b"<Types/>"}), ".docx"), "Ordinary document")
        with self.assertRaises(documents._ReadError):
            documents._office(package({**word, **self.parts}), ".docx")
