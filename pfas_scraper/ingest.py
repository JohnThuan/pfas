"""Turn a paper (+ its Supplementary Information) into page-tagged text.

Why text and not page images: these papers all have a text layer, text is
~10x cheaper to send to the LLM than images, and every chunk keeps a
"source + page" tag so each extracted number can be traced back.

Supported inputs: .pdf (pdftotext -layout keeps table columns aligned),
.docx/.doc (pandoc; SI files are usually Word), .xlsx (each sheet as CSV).
"""
from __future__ import annotations

import csv
import html
import io
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    source: str   # "main" or "SI:<filename>"
    page: int     # 1-based page (pdf) or section index (docx/xlsx)
    text: str

    @property
    def tag(self) -> str:
        return f"{self.source} p{self.page}"


@dataclass
class Paper:
    paper_id: str
    main: Path
    si: list[Path] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)   # SI files that could not be read, with reason


def _pdf_pages(path: Path) -> list[str]:
    if shutil.which("pdftotext"):
        out = subprocess.run(["pdftotext", "-layout", str(path), "-"],
                             capture_output=True, text=True, check=True).stdout
        return out.split("\f")
    import pdfplumber  # fallback when poppler isn't installed (e.g. Windows)
    with pdfplumber.open(path) as pdf:
        return [p.extract_text(layout=True) or "" for p in pdf.pages]


_CAPTION = re.compile(r"(?=^[ \t]*Table\s*S?\s?\d+)", re.M | re.I)


def _docx_text(path: Path) -> str:
    """Paragraphs and tables in document order, so captions stay with their table. Cells are tab-separated:
    an empty cell keeps its place, and there is no padding to pay for."""
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    d = docx.Document(str(path))
    parts = []
    for el in d.element.body.iterchildren():
        if el.tag.endswith("}p"):
            parts.append(Paragraph(el, d).text)
        elif el.tag.endswith("}tbl"):
            parts += ["\t".join(" ".join(c.text.split()) for c in r.cells) for r in Table(el, d).rows] + [""]
    return "\n".join(parts)


def _docx_sections(path: Path, max_chars: int = 6000) -> list[str]:
    try:
        text = _docx_text(path)
    except Exception:   # damaged or unusual file
        if not shutil.which("pandoc"):
            raise
        text = subprocess.run(["pandoc", str(path), "-t", "plain", "--columns=220"],
                              capture_output=True, text=True, encoding="utf-8", check=True).stdout
    # Split at table captions ("Table S1.", "Table S1 Name", "Table S1: ...") so each SI table stays in one chunk.
    out, buf = [], ""
    for p in _CAPTION.split(text):
        if len(buf) + len(p) > max_chars and buf:
            out.append(buf)
            buf = ""
        buf += p
    if buf:
        out.append(buf)
    return out


def _xlsx_sheets(path: Path) -> list[str]:
    if path.suffix.lower() == ".xls":
        return _xls_sheets(path)
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out = []
    for ws in wb.worksheets:
        s = io.StringIO()
        w = csv.writer(s)
        for row in ws.iter_rows(values_only=True):
            if any(c is not None for c in row):
                w.writerow(["" if c is None else c for c in row])
        out.append(f"[sheet: {ws.title}]\n{s.getvalue()}")
    return out


def _xls_sheets(path: Path) -> list[str]:
    import xlrd  # legacy .xls; openpyxl only reads .xlsx
    wb = xlrd.open_workbook(str(path))
    out = []
    for ws in wb.sheets():
        s = io.StringIO()
        w = csv.writer(s)
        for i in range(ws.nrows):
            row = ws.row_values(i)
            if any(c not in ("", None) for c in row):
                w.writerow(row)
        out.append(f"[sheet: {ws.name}]\n{s.getvalue()}")
    return out


_XML_TABLE = re.compile(r"<(ce:table|table-wrap)\b(?!-).*?</\1>", re.S)


def _xml_plain(raw: str) -> str:
    raw = re.sub(r"<(ce:)?(para|simple-para|p|section-title|title|label|caption)\b[^>]*>", "\n", raw)
    return re.sub(r"\n\s*\n+", "\n", html.unescape(re.sub(r"<[^>]+>", "", raw)))


def _xml_table(raw: str) -> str:
    """One line per table row, one tab per cell, empty cells included."""
    def row(m):
        cells = re.findall(r"<(?:ce:)?(?:entry|td|th)\b[^>]*?(?:/>|>(.*?)</(?:ce:)?(?:entry|td|th)>)", m.group(0), re.S)
        return "\n" + "\t".join(" ".join(html.unescape(re.sub(r"<[^>]+>", " ", c)).split()) for c in cells) + "\n"
    raw = re.sub(r"<ce:alt-text\b.*?</ce:alt-text>", "", raw, flags=re.S)
    rows = re.sub(r"<(?:ce:)?(row|tr)\b[^>]*>.*?</(?:ce:)?\1>", lambda m: html.escape(row(m)), raw, flags=re.S)
    return re.sub(r"\n[ \n]*\n", "\n", _xml_plain(rows))


def _xml_text(raw: str) -> list[str]:
    """Elsevier (ce:para, entry/row) and JATS from Europe PMC (p, td/th/tr): the text, then each table on its own."""
    start = re.search(r"<(?:ce:title|ce:abstract|article-meta|body)\b", raw)   # skip Elsevier's metadata and raw text dump
    raw = raw[start.start():] if start else raw
    raw = re.sub(r"<(ref-list|back|ce:bibliography)\b.*?</\1>", "", raw, flags=re.S)
    tables = [_xml_table(m.group(0)) for m in _XML_TABLE.finditer(raw)]
    if not tables and re.search(r"<(tr|row)\b", raw):
        tables, raw = [_xml_table(raw)], ""
    out, buf = [], ""
    for line in _xml_plain(_XML_TABLE.sub("", raw)).splitlines(keepends=True):
        if len(buf) + len(line) > 8000 and buf:
            out.append(buf)
            buf = ""
        buf += line
    return [c for c in out + [buf] + tables if c.strip()]


def load_file(path: Path, source: str) -> list[Chunk]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        parts = _pdf_pages(path)
    elif ext in (".docx", ".doc"):
        parts = _docx_sections(path)
    elif ext in (".xlsx", ".xls", ".csv"):
        parts = (_xlsx_sheets(path) if ext != ".csv"
                 else [f"[sheet: {path.stem}]\n{path.read_text(encoding='utf-8', errors='replace')}"])
    elif ext == ".xml":   # Elsevier TDM or Europe PMC (JATS) full text
        parts = _xml_text(path.read_text(encoding="utf-8", errors="ignore"))
    else:
        raise ValueError(f"unsupported file type: {path}")
    return [Chunk(source, i + 1, t) for i, t in enumerate(parts) if t.strip()]


def load_paper(paper_id: str, main: Path, si: list[Path] | None = None) -> Paper:
    p = Paper(paper_id, Path(main), [Path(x) for x in (si or [])])
    p.chunks = load_file(p.main, "main")
    for s in p.si:
        try:
            p.chunks += load_file(s, f"SI:{s.name}")
        except Exception as e:   # one unreadable SI file must not lose the whole paper; `run` flags it
            p.skipped.append(f"{s.name} ({type(e).__name__})")
    return p
