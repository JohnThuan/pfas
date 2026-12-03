"""Turn a paper (+ its Supplementary Information) into page-tagged text.

Why text and not page images: these papers all have a text layer, text is
~10x cheaper to send to the LLM than images, and every chunk keeps a
"source + page" tag so each extracted number can be traced back.

Supported inputs: .pdf (pdftotext -layout keeps table columns aligned),
.docx/.doc (pandoc; SI files are usually Word), .xlsx (each sheet as CSV).
"""
from __future__ import annotations

import csv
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


def _pdf_pages(path: Path) -> list[str]:
    if shutil.which("pdftotext"):
        out = subprocess.run(["pdftotext", "-layout", str(path), "-"],
                             capture_output=True, text=True, check=True).stdout
        return out.split("\f")
    import pdfplumber  # fallback when poppler isn't installed (e.g. Windows)
    with pdfplumber.open(path) as pdf:
        return [p.extract_text(layout=True) or "" for p in pdf.pages]


def _docx_sections(path: Path, max_chars: int = 6000) -> list[str]:
    if shutil.which("pandoc"):
        text = subprocess.run(["pandoc", str(path), "-t", "plain", "--columns=220"],
                              capture_output=True, text=True, check=True).stdout
    else:
        import docx  # python-docx fallback: paragraphs + tables as TSV
        d = docx.Document(str(path))
        parts = [p.text for p in d.paragraphs]
        for t in d.tables:
            parts.append("\n".join("\t".join(c.text for c in r.cells) for r in t.rows))
        text = "\n".join(parts)
    # Split at "Table S" captions so each SI table stays in one chunk.
    pieces = re.split(r"(?=^\s*Table S?\d+[.:])", text, flags=re.M)
    out, buf = [], ""
    for p in pieces:
        if len(buf) + len(p) > max_chars and buf:
            out.append(buf)
            buf = ""
        buf += p
    if buf:
        out.append(buf)
    return out


def _xlsx_sheets(path: Path) -> list[str]:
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


def load_file(path: Path, source: str) -> list[Chunk]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        parts = _pdf_pages(path)
    elif ext in (".docx", ".doc"):
        parts = _docx_sections(path)
    elif ext in (".xlsx", ".xls", ".csv"):
        parts = _xlsx_sheets(path) if ext != ".csv" else [path.read_text()]
    elif ext == ".xml":   # Elsevier TDM full text
        raw = path.read_text(encoding="utf-8", errors="ignore")
        raw = re.sub(r"<(ce:)?(para|section-title|label|caption|entry|row)\b[^>]*>", "\n", raw)
        raw = re.sub(r"</(ce:)?entry>", "\t", raw)
        txt = re.sub(r"<[^>]+>", "", raw)
        txt = re.sub(r"\n\s*\n+", "\n", txt)
        parts = [txt[i:i + 8000] for i in range(0, len(txt), 8000)]
    else:
        raise ValueError(f"unsupported file type: {path}")
    return [Chunk(source, i + 1, t) for i, t in enumerate(parts) if t.strip()]


def load_paper(paper_id: str, main: Path, si: list[Path] | None = None) -> Paper:
    p = Paper(paper_id, Path(main), [Path(x) for x in (si or [])])
    p.chunks = load_file(p.main, "main")
    for s in p.si:
        p.chunks += load_file(s, f"SI:{s.name}")
    return p
