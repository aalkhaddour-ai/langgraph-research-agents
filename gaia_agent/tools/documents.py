"""Extract bounded evidence once per file, then ask a separate reader a question."""

import csv
import json
import mimetypes
import re
from contextlib import closing
from io import BytesIO, StringIO
from pathlib import PurePosixPath
from urllib.parse import unquote
from xml.etree.ElementTree import Element
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import openpyxl
from defusedxml.ElementTree import fromstring, iterparse
from pypdf import PdfReader, apply_configuration

from .storage import transform
from ..benchmark.integrity import check_search

TABLES = {".xlsx", ".csv", ".tsv"}
OFFICE = {".docx", ".pptx"}
MAX_BYTES = 8 * 1024**2
MAX_CHARS = 60_000
MAX_UNPACKED = 16 * 1024**2


class _ReadError(ValueError):
    """A short error safe to show to the agent, without raw parser details."""


def file_suffix(name: str, mime: str = "") -> str:
    """Public downloads sometimes have a generic label and only a MIME type."""
    suffix = PurePosixPath(name).suffix.lower()
    if suffix in OFFICE or suffix in TABLES:
        return suffix
    inferred = mimetypes.guess_extension((mime or "").partition(";")[0].strip().lower())
    return inferred if inferred in OFFICE or inferred in TABLES else suffix


def _answer(store, artifact, query, ask, operation, extract):
    """Cache only the source text. A new query can reuse it without reparsing."""
    if not query.strip():
        raise ValueError("Provide a question about the file.")
    return ask(query, _extract_text(store, artifact, operation, extract), [])


def _extract_text(store, artifact, operation, extract):
    """Reuse the bounded parser without requiring a question or a model."""
    if artifact.size > MAX_BYTES:
        raise ValueError("File exceeds the 8 MiB limit.")

    def produce():
        try:
            text = extract(store.read(artifact.id)).strip()
        except _ReadError:
            raise
        except Exception:
            # Third-party parsers can include arbitrary file contents in errors.
            raise ValueError("Unable to read this file. Check its format.") from None
        if not text or "\x00" in text:
            raise ValueError("No readable text in this file.")
        if len(text) > MAX_CHARS:
            raise ValueError("Too much text. Provide a smaller file.")
        return text.encode("utf-8")

    # Older spreadsheet extracts omitted cell styles. Never reuse them as layout evidence.
    params = {"layout": 2} if operation == "xlsx" else {}
    result = transform(store, artifact.id, operation, params, f"{operation}.txt", produce, mime="text/plain")
    return store.read(result.id).decode("utf-8")


def _pdf(data: bytes, units=None) -> str:
    """Keep page numbers and bound decoding before sending text to the reader."""
    with apply_configuration(
        jbig2dec_binary=None, page_tree_maximum_entries=200,
        maximum_declared_stream_length=MAX_BYTES,
        stream_decoding_work_maximum_length=MAX_UNPACKED,
        zlib_maximum_output_length=MAX_UNPACKED, lzw_maximum_output_length=MAX_UNPACKED,
        run_length_maximum_output_length=MAX_UNPACKED,
    ):
        reader = PdfReader(BytesIO(data), strict=True)
        if reader.is_encrypted or len(reader.pages) > 100:
            raise _ReadError("Provide a PDF with at most 100 pages and no password.")
        pages = []
        size = 0
        for number, page in enumerate(reader.pages, 1):
            text = page.extract_text().strip()
            size += len(text)
            if size > MAX_CHARS:
                raise _ReadError("Too much PDF text. Provide fewer pages.")
            if units is not None:
                units[f"Page {number}"] = text
            elif text:
                pages.append(f"Page {number}\n{text}")
        return "\n\n".join(pages)


def _index(archive: ZipFile, path: str):
    """Keep package indexes small. Larger document bodies use the streaming parser."""
    if archive.getinfo(path).file_size > 1024**2:
        raise _ReadError("Office file index exceeds the size limit.")
    return fromstring(archive.read(path), forbid_dtd=True)


_PRINTER_PATH = re.compile(r"xl/printerSettings/printerSettings[1-9][0-9]*\.bin")
_PRINTER_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.printerSettings"
_WORKSHEET_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"
_PRINTER_LINK = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/printerSettings"


def _validate_printer_manifest(types: Element, printer_parts: set[str]) -> set[str]:
    """Validate printer content types and identify the declared worksheet parts."""
    content_types = "{http://schemas.openxmlformats.org/package/2006/content-types}"
    invalid = "Unsupported or unsafe workbook printer settings."
    defaults = {}
    overrides = {}
    if types.tag != content_types + "Types":
        raise _ReadError(invalid)
    for entry in types:
        if entry.tag == content_types + "Default":
            key, declarations = entry.get("Extension", "").lower(), defaults
        elif entry.tag == content_types + "Override":
            key, declarations = entry.get("PartName", ""), overrides
            if not key.startswith("/") or (key.lower().endswith(".bin") and key[1:] not in printer_parts):
                raise _ReadError(invalid)
        else:
            raise _ReadError(invalid)
        if not key or key in declarations or not entry.get("ContentType"):
            raise _ReadError(invalid)
        declarations[key] = entry.get("ContentType")
    if "bin" in defaults and defaults["bin"] != _PRINTER_TYPE:
        raise _ReadError(invalid)
    if any(overrides.get("/" + path, defaults.get("bin")) != _PRINTER_TYPE for path in printer_parts):
        raise _ReadError(invalid)
    return {path for path, mime in overrides.items() if mime == _WORKSHEET_TYPE}


def _check_printer_settings(archive: ZipFile, types: Element, printer_parts: set[str]) -> None:
    """Only allow printer metadata linked internally from a declared worksheet."""
    relationships = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    invalid = "Unsupported or unsafe workbook printer settings."
    worksheet_paths = _validate_printer_manifest(types, printer_parts)
    # Accept only canonical package-absolute or worksheet-relative targets.
    targets = {"/" + path: path for path in printer_parts}
    targets.update({"../" + path.removeprefix("xl/"): path for path in printer_parts})
    linked = set()
    names = set(archive.namelist())
    for path in names:
        if not path.lower().endswith(".rels"):
            continue
        links = _index(archive, path)
        identifiers = set()
        for link in links:
            identifier = link.get("Id")
            if not identifier or identifier in identifiers:
                raise _ReadError(invalid)
            identifiers.add(identifier)
            target = link.get("Target", "")
            decoded = unquote(target).split("?", 1)[0].split("#", 1)[0].lower()
            if link.get("Type") != _PRINTER_LINK and not decoded.endswith(".bin"):
                continue
            owner = re.fullmatch(r"xl/worksheets/_rels/(sheet[1-9][0-9]*\.xml)\.rels", path)
            if not owner:
                raise _ReadError(invalid)
            worksheet = "xl/worksheets/" + owner[1]
            if (
                worksheet not in names or "/" + worksheet not in worksheet_paths
                or links.tag != relationships + "Relationships" or link.tag != relationships + "Relationship"
                or link.get("Type") != _PRINTER_LINK or link.get("TargetMode", "Internal") != "Internal"
                or target not in targets
            ):
                raise _ReadError(invalid)
            linked.add(targets[target])
    if linked != printer_parts:
        raise _ReadError(invalid)


def _check_archive(archive: ZipFile, *, workbook: bool = False) -> set[str]:
    """Bound the whole Office package and identify opaque parts to omit before parsing."""
    parts = archive.infolist()
    if len(parts) > 256 or sum(p.file_size for p in parts) > MAX_UNPACKED:
        raise _ReadError("Office file expands beyond the size limit.")
    if len(set(archive.namelist())) != len(parts):
        raise _ReadError("Duplicate Office package entries.")
    printer_parts = set()
    for part in parts:
        if (
            part.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
            or part.flag_bits & 1 or part.file_size > 200 * max(part.compress_size, 1)
            or part.orig_filename != part.filename
        ):
            raise _ReadError("Unsupported or unsafe Office file contents.")
        if part.filename.lower().endswith(".bin"):
            if not workbook or not _PRINTER_PATH.fullmatch(part.filename):
                raise _ReadError("Unsupported or unsafe Office file contents.")
            printer_parts.add(part.filename)
    types = _index(archive, "[Content_Types].xml")
    if any("macroenabled" in part.get("ContentType", "").lower() for part in types):
        raise _ReadError("Macro-enabled Office files are unsupported.")
    if printer_parts:
        _check_printer_settings(archive, types, printer_parts)
    return printer_parts


def _slides(archive: ZipFile) -> list[str]:
    """Resolve the actual deck order. Slide filenames retain their numbers after reordering."""
    deck = _index(archive, "ppt/presentation.xml")
    rels = _index(archive, "ppt/_rels/presentation.xml.rels")
    targets = {r.attrib["Id"]: r.attrib["Target"] for r in rels
               if r.get("TargetMode", "Internal") == "Internal" and r.get("Type", "").endswith("/slide")}
    paths = []
    for slide in deck.findall("./{*}sldIdLst/{*}sldId"):
        # The namespaced relationship ID is distinct from the numeric slide ID.
        key = next(v for k, v in slide.attrib.items() if k.endswith("}id"))
        match = re.fullmatch(r"(?:/ppt/)?(slides/[\w.-]+\.xml)", targets.get(key, ""))
        if not match:
            raise _ReadError("Missing or external slide reference.")
        paths.append("ppt/" + match.group(1))
    if len(paths) > len(archive.namelist()) or len(set(paths)) != len(paths):
        raise _ReadError("Invalid slide sequence.")
    return paths


def _office_text(archive: ZipFile, path: str) -> str:
    """Join split text runs in XML order. Preserve paragraph, cell and row boundaries."""
    pieces = []
    with archive.open(path) as part:
        for _, node in iterparse(part, forbid_dtd=True):
            tag = node.tag.rsplit("}", 1)[-1]
            if tag == "t" and node.text:
                pieces.append(node.text)
            elif tag in ("p", "br", "cr"):
                pieces.append("\n")
            elif tag == "tab" and not node.attrib:
                pieces.append("\t")
            elif tag == "tc":
                if pieces and pieces[-1] == "\n":
                    pieces.pop()
                pieces.append(" | ")
            elif tag == "tr" and pieces and pieces[-1] == " | ":
                pieces[-1] = "\n"
            node.clear()
            if len(pieces) > MAX_CHARS:
                raise _ReadError("Too much document text.")
    return "".join(pieces).strip()


def _office(data: bytes, suffix: str, units=None) -> str:
    """Read only the Word body or slide contents. Skip notes, media and external links."""
    with ZipFile(BytesIO(data)) as archive:
        _check_archive(archive)
        if suffix == ".docx":
            return _office_text(archive, "word/document.xml")
        slides = []
        for number, path in enumerate(_slides(archive), 1):
            text = _office_text(archive, path)
            if units is not None:
                units[f"Slide {number}"] = text
            elif text:
                slides.append(f"Slide {number}\n{text}")
        return "\n\n".join(slides)


def read_document(store, artifact, query, ask) -> str:
    """Extract DOCX, PPTX, PDF or UTF-8 text. Python source stays plain text."""
    suffix = file_suffix(artifact.name, artifact.mime)
    if suffix in OFFICE:
        return _answer(store, artifact, query, ask, suffix[1:], lambda data: _office(data, suffix))
    if suffix == ".pdf" or artifact.mime == "application/pdf":
        return _answer(store, artifact, query, ask, "pdf", _pdf)
    if suffix in {".txt", ".md", ".py", ".json", ".log"} or artifact.mime.startswith("text/"):
        return _answer(store, artifact, query, ask, "text", lambda b: b.decode("utf-8-sig"))
    raise ValueError("Provide a DOCX, PPTX, PDF or UTF-8 text file.")


def _color(color) -> str:
    """Excel ignores the alpha byte for cell colors. Keep unresolved palette references explicit."""
    value = f"#{color.rgb[-6:].upper()}" if color.type == "rgb" else f"{color.type}({color.value})"
    return f"{value} tint={color.tint:g}" if color.tint else value


def _style(cell) -> str:
    """Describe saved fill and font properties without rendering conditional formats."""
    parts = []
    fill = cell.fill
    if isinstance(fill, openpyxl.styles.GradientFill):
        parts.append(f"{fill.type} gradient")
    elif fill.patternType == "solid":
        parts.append(f"fill={_color(fill.fgColor)}")
    elif fill.patternType:
        parts.append(f"{fill.patternType} foreground={_color(fill.fgColor)} background={_color(fill.bgColor)}")
    if cell.style_array.fontId:
        font = cell.font
        if font.color:
            parts.append(f"font={_color(font.color)}")
        parts.extend(key for key in ("bold", "italic", "underline", "strike") if getattr(font, key))
    return " ".join(parts)


def _table(rows, *, excel=False, units=None, prefix="") -> str:
    """Keep column order and blank cells. Reject oversized tables instead of truncating."""
    lines = []
    styles = {}
    size = 0
    for index, row in enumerate(rows, 1):
        if index > 2_000 or len(row) > 128:
            raise _ReadError("Provide a table with at most 2000 rows and 128 columns.")
        values = []
        for cell in row:
            if excel:
                # Read-only worksheets contain EmptyCell placeholders in sparse rows.
                if getattr(cell, "has_style", False) and (style := _style(cell)):
                    styles.setdefault(style, []).append(cell.coordinate)
                    size += len(cell.coordinate) + 2
                cell = cell.value
            text = "" if cell is None else str(cell)
            if len(text) > 4096:
                raise _ReadError("Spreadsheet cell exceeds the text limit.")
            values.append(" ".join(text.split()).replace("|", r"\|"))
        if units is not None or any(values):
            line = " | ".join(values)
            size += len(line) + 1
            if units is not None:
                units[f"{prefix}Row {index}"] = line
            else:
                lines.append((index, line))
        if size > MAX_CHARS:
            raise _ReadError("Too much table text. Provide fewer rows.")
    # Keep ordinary dense tables compact. Label original rows when gaps or styles matter.
    numbered = excel and (styles or lines and lines[-1][0] != len(lines))
    output = [f"Row {i} · {line}" if numbered else line for i, line in lines]
    output.extend(f"Cells {', '.join(cells)} · {style}" for style, cells in styles.items())
    return "\n".join(output)


def _xlsx(data: bytes, units=None) -> str:
    """Check the ZIP before openpyxl reads XML. Never unpack files onto disk."""
    workbook_data = BytesIO(data)
    with ZipFile(workbook_data) as archive:
        printer_parts = _check_archive(archive, workbook=True)
        if printer_parts:
            # The payload is opaque and irrelevant to cells. Never open it, even if
            # the package labels some other binary as a printer configuration.
            workbook_data = BytesIO()
            with ZipFile(workbook_data, "w") as filtered:
                for part in archive.infolist():
                    if part.filename not in printer_parts:
                        filtered.writestr(part.filename, archive.read(part))
    if not openpyxl.DEFUSEDXML:
        raise _ReadError("Enable defusedxml to read workbooks safely.")
    # Read cached values only. Never evaluate formulas or follow external links.
    workbook_data.seek(0)
    book = openpyxl.load_workbook(workbook_data, read_only=True, data_only=True, keep_links=False)
    with closing(book):
        if len(book.worksheets) > 12:
            raise _ReadError("Provide a workbook with at most 12 sheets.")
        sheets = []
        for sheet in book.worksheets:
            sheet.reset_dimensions()  # Ignore stale or exaggerated worksheet dimensions.
            text = _table(sheet.iter_rows(), excel=True, units=units, prefix=f"{sheet.title} · ")
            if text:
                sheets.append(f"Sheet {sheet.title}\n{text}")
        return "\n\n".join(sheets)


def analyze_spreadsheet(store, artifact) -> str:
    """Extract table data only. Screen the complete text before any downstream use."""
    text = _spreadsheet_text(store, artifact)
    check_search(text)
    return text


def _spreadsheet_text(store, artifact) -> str:
    """Present CSV/TSV values or XLSX saved values and static cell styles to the reader."""
    suffix = file_suffix(artifact.name, artifact.mime)
    if suffix == ".xlsx":
        return _extract_text(store, artifact, "xlsx", _xlsx)
    if suffix not in {".csv", ".tsv"}:
        raise ValueError("Provide an XLSX, CSV or TSV file.")

    def extract(data):
        stream = StringIO(data.decode("utf-8-sig"), newline="")
        return _table(csv.reader(stream, delimiter="\t" if suffix == ".tsv" else ",", strict=True))

    return _extract_text(store, artifact, suffix[1:], extract)


def unit_inventory(store, artifact, unit: str) -> str:
    """Extract ordered, numbered units for a planned count, without a model.

    Keep empty units and repeated content. Use the actual parser boundaries
    rather than guessing boundaries from headers in untrusted source text.
    """
    suffix = file_suffix(artifact.name, artifact.mime)

    def extract(data):
        units = {}
        if unit == "slide" and suffix == ".pptx":
            _office(data, suffix, units)
        elif unit == "page" and (suffix == ".pdf" or artifact.mime == "application/pdf"):
            _pdf(data, units)
        elif unit == "row" and suffix == ".xlsx":
            _xlsx(data, units)
        elif unit == "row" and suffix in {".csv", ".tsv"}:
            rows = csv.reader(StringIO(data.decode("utf-8-sig"), newline=""),
                              delimiter="\t" if suffix == ".tsv" else ",", strict=True)
            _table(rows, units=units)
        elif unit == "line" and (suffix in {".txt", ".md", ".py", ".log"} or artifact.mime.startswith("text/")):
            units = {f"Line {i}": line for i, line in enumerate(data.decode("utf-8-sig").splitlines(), 1)}
        else:
            raise _ReadError("This reader cannot enumerate the requested units in this file.")
        if not units or not any(value.strip() for value in units.values()):
            raise _ReadError("No readable unit text. Inspect the original file.")
        return json.dumps(units, ensure_ascii=False)

    return _extract_text(store, artifact, f"inventory-{unit}", extract)
