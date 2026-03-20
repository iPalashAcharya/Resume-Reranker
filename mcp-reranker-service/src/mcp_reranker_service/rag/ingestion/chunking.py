from __future__ import annotations


def _infer_section(text: str) -> str:
    lower = text.lower()
    if "experience" in lower:
        return "experience"
    if "project" in lower:
        return "projects"
    if "education" in lower:
        return "education"
    if "skill" in lower:
        return "skills"
    return "general"


def chunk_text(text: str, source_key: str, chunk_size: int = 1800, overlap: int = 250) -> list[dict]:
    if not text:
        return []
    chunks: list[dict] = []
    step = max(chunk_size - overlap, 1)
    for i in range(0, len(text), step):
        piece = text[i : i + chunk_size].strip()
        if not piece:
            continue
        chunks.append({"text": piece, "section": _infer_section(piece), "source_key": source_key})
    return chunks
