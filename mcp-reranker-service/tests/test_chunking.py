from mcp_reranker_service.rag.ingestion.chunking import chunk_text


def test_chunk_text_produces_chunks() -> None:
    text = "Experience in Python and AWS. " * 200
    chunks = chunk_text(text, source_key="resume.pdf")
    assert len(chunks) > 1
    assert all("text" in c and "section" in c for c in chunks)
