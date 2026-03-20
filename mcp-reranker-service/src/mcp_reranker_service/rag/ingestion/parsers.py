from __future__ import annotations

from io import BytesIO

from docx import Document
from pypdf import PdfReader


def parse_pdf(data: bytes) -> str:
    reader = PdfReader(BytesIO(data))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


def parse_docx(data: bytes) -> str:
    doc = Document(BytesIO(data))
    return "\n".join([p.text for p in doc.paragraphs]).strip()


def detect_and_parse(data: bytes, source_key: str) -> str:
    lower = source_key.lower()
    if lower.endswith(".pdf"):
        return parse_pdf(data)
    if lower.endswith(".docx"):
        return parse_docx(data)
    return data.decode("utf-8", errors="ignore")
