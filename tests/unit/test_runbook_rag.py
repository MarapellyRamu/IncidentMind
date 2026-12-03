"""Unit tests for Runbook RAG (Phase 3 Batch 3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from incidentmind.rag.runbook_rag import (
    RetrievalResult,
    RunbookChunk,
    RunbookChunker,
    RunbookDocument,
    RunbookEmbedder,
    RunbookLoader,
    RunbookRAG,
    RunbookRetriever,
)


def _make_document(
    runbook_id: str = "rb-test",
    service: str = "api-gateway",
    content: str = "",
    tags: list[str] | None = None,
) -> RunbookDocument:
    return RunbookDocument(
        runbook_id=runbook_id,
        service=service,
        tags=list(tags or []),
        last_updated="2024-01-01T00:00:00",
        path=Path(f"{runbook_id}.md"),
        title="Test Runbook",
        content=content,
    )


def _make_chunk(
    runbook_id: str = "rb-test",
    section: str = "symptoms",
    chunk_index: int = 0,
    text: str = "test content",
) -> RunbookChunk:
    return RunbookChunk(
        chunk_id=f"{runbook_id}#{section}#{chunk_index}",
        runbook_id=runbook_id,
        service="api-gateway",
        section=section,
        text=text,
        source_file=f"{runbook_id}.md",
        chunk_index=chunk_index,
    )


def embedding_dim_for_chunk(chunk: RunbookChunk) -> int:
    """Helper to get a reasonable embedding dim for a chunk."""
    embedder = RunbookEmbedder()
    embedder.fit([chunk])
    return embedder.embedding_dim


# --- RunbookLoader tests ---


def test_runbook_loader_parses_metadata() -> None:
    loader = RunbookLoader()
    docs = loader.load(Path("data/runbooks"))
    rb001 = next(d for d in docs if d.runbook_id == "rb-001")
    assert rb001.service == "api-gateway"
    assert rb001.tags == ["deployment", "configuration", "capacity"]
    assert rb001.last_updated == "2024-01-01T00:00:00"
    assert rb001.title == "High Latency on API Gateway"


def test_runbook_loader_loads_all_runbooks() -> None:
    loader = RunbookLoader()
    docs = loader.load(Path("data/runbooks"))
    assert len(docs) == 18
    ids = {d.runbook_id for d in docs}
    assert ids == {f"rb-{i:03d}" for i in range(1, 19)}


def test_runbook_loader_missing_directory() -> None:
    loader = RunbookLoader()
    with pytest.raises(ValueError):
        loader.load(Path("data/nonexistent"))


# --- RunbookChunker tests ---


def test_chunker_creates_section_chunks() -> None:
    doc = _make_document(
        content="## Symptoms\nHigh latency detected\n## Causes\nOverloaded server\n## Remediation\nScale up\n"
    )
    chunker = RunbookChunker()
    chunks = chunker.chunk([doc])
    assert len(chunks) == 3
    assert chunks[0].section == "symptoms"
    assert chunks[1].section == "causes"
    assert chunks[2].section == "remediation"


def test_chunker_skips_missing_sections() -> None:
    doc = _make_document(content="## Symptoms\nHigh latency\n")
    chunker = RunbookChunker()
    chunks = chunker.chunk([doc])
    assert len(chunks) == 1
    assert chunks[0].section == "symptoms"


def test_chunker_fallback_content_section() -> None:
    doc = _make_document(content="Just some random text without sections.")
    chunker = RunbookChunker()
    chunks = chunker.chunk([doc])
    assert len(chunks) == 1
    assert chunks[0].section == "content"
    assert chunks[0].text == "Just some random text without sections."


def test_chunker_preserves_metadata() -> None:
    doc = _make_document(
        runbook_id="rb-001",
        service="api-gateway",
        content="## Symptoms\nHigh latency\n",
        tags=["deployment", "configuration"],
    )
    chunker = RunbookChunker()
    chunks = chunker.chunk([doc])
    assert chunks[0].runbook_id == "rb-001"
    assert chunks[0].service == "api-gateway"
    assert chunks[0].source_file == "rb-001.md"
    assert chunks[0].chunk_index == 0


def test_chunker_deterministic_ids() -> None:
    doc = _make_document(
        content="## Symptoms\nHigh latency\n## Causes\nOverloaded\n## Remediation\nScale up\n"
    )
    chunker = RunbookChunker()
    chunks = chunker.chunk([doc])
    assert chunks[0].chunk_id == "rb-test#symptoms#0"
    assert chunks[1].chunk_id == "rb-test#causes#1"
    assert chunks[2].chunk_id == "rb-test#remediation#2"


def test_chunker_section_order() -> None:
    doc = _make_document(
        content="## Remediation\nFix it\n## Symptoms\nBroken\n## Causes\nBad code\n"
    )
    chunker = RunbookChunker()
    chunks = chunker.chunk([doc])
    assert [c.section for c in chunks] == ["symptoms", "causes", "remediation"]


def test_chunker_duplicate_chunk_ids() -> None:
    doc1 = _make_document(runbook_id="rb-dup", content="## Symptoms\nA\n")
    doc2 = _make_document(runbook_id="rb-dup", content="## Symptoms\nB\n")
    chunker = RunbookChunker()
    with pytest.raises(ValueError, match="duplicate chunk ID"):
        chunker.chunk([doc1, doc2])


# --- RunbookEmbedder tests ---


def test_embedder_fits_on_chunks_only() -> None:
    chunks = [_make_chunk(text="high latency errors"), _make_chunk(text="server timeout")]
    embedder = RunbookEmbedder()
    embedder.fit(chunks)
    assert embedder.is_fitted
    assert embedder.embedding_dim > 0


def test_embedder_transform_shape() -> None:
    chunks = [_make_chunk(text="high latency"), _make_chunk(text="server timeout")]
    embedder = RunbookEmbedder()
    embedder.fit(chunks)
    X = embedder.transform(chunks)
    assert X.shape == (2, embedder.embedding_dim)


def test_embedder_embed_query_uses_fitted_vocab() -> None:
    chunks = [_make_chunk(text="high latency errors")]
    embedder = RunbookEmbedder()
    embedder.fit(chunks)
    q1 = embedder.embed_query("high latency")
    q2 = embedder.embed_query("high latency")
    assert np.array_equal(q1, q2)


def test_embedder_empty_chunks() -> None:
    embedder = RunbookEmbedder()
    embedder.fit([])
    assert embedder.is_fitted
    assert embedder.embedding_dim == 0
    assert embedder.embed_query("anything").size == 0


def test_embedder_non_empty_chunks_no_tokens() -> None:
    chunks = [_make_chunk(text=""), _make_chunk(text="")]
    embedder = RunbookEmbedder()
    embedder.fit(chunks)
    assert embedder.is_fitted
    assert not embedder._has_vocabulary
    X = embedder.transform(chunks)
    assert X.shape == (2, 0)
    q = embedder.embed_query("test")
    assert q.size == 0


def test_embedder_non_empty_chunks_with_usable_tokens() -> None:
    chunks = [_make_chunk(text="high latency errors"), _make_chunk(text="server timeout")]
    embedder = RunbookEmbedder()
    embedder.fit(chunks)
    assert embedder._has_vocabulary
    X = embedder.transform(chunks)
    assert X.shape == (2, embedder.embedding_dim)
    q = embedder.embed_query("high latency")
    assert q.size == embedder.embedding_dim


# --- RunbookRetriever tests ---


def test_retriever_returns_relevant_chunks() -> None:
    chunks = [
        _make_chunk(runbook_id="rb-1", section="symptoms", text="high latency errors"),
        _make_chunk(runbook_id="rb-2", section="symptoms", text="disk full error"),
    ]
    embedder = RunbookEmbedder()
    embedder.fit(chunks)
    query_emb = embedder.embed_query("high latency")
    chunk_embs = {c.chunk_id: embedder.get_embedding(c.chunk_id) for c in chunks}
    retriever = RunbookRetriever(top_k=5)
    results = retriever.retrieve(query_emb, chunk_embs, chunks)
    assert len(results) == 1
    assert results[0].chunk.chunk_id == "rb-1#symptoms#0"
    assert results[0].score > 0.0


def test_retriever_no_zero_scores() -> None:
    chunks = [
        _make_chunk(runbook_id="rb-1", section="symptoms", text="unrelated topic"),
        _make_chunk(runbook_id="rb-2", section="symptoms", text="completely different"),
    ]
    embedder = RunbookEmbedder()
    embedder.fit(chunks)
    query_emb = embedder.embed_query("high latency")
    chunk_embs = {c.chunk_id: embedder.get_embedding(c.chunk_id) for c in chunks}
    retriever = RunbookRetriever(top_k=5)
    results = retriever.retrieve(query_emb, chunk_embs, chunks)
    assert all(r.score > 0.0 for r in results)


def test_retriever_top_k_limits() -> None:
    chunks = [
        _make_chunk(runbook_id="rb-1", section="symptoms", text="high latency errors"),
        _make_chunk(runbook_id="rb-2", section="symptoms", text="high latency timeouts"),
        _make_chunk(runbook_id="rb-3", section="symptoms", text="server timeout"),
    ]
    embedder = RunbookEmbedder()
    embedder.fit(chunks)
    query_emb = embedder.embed_query("high latency")
    chunk_embs = {c.chunk_id: embedder.get_embedding(c.chunk_id) for c in chunks}
    retriever = RunbookRetriever(top_k=2)
    results = retriever.retrieve(query_emb, chunk_embs, chunks)
    assert len(results) == 2


def test_retriever_invalid_top_k_bool() -> None:
    with pytest.raises(ValueError):
        RunbookRetriever(top_k=True)


def test_retriever_invalid_top_k_zero() -> None:
    with pytest.raises(ValueError):
        RunbookRetriever(top_k=0)


def test_retriever_invalid_top_k_negative() -> None:
    with pytest.raises(ValueError):
        RunbookRetriever(top_k=-1)


def test_retriever_empty_query_returns_empty() -> None:
    chunks = [_make_chunk(text="high latency")]
    embedder = RunbookEmbedder()
    embedder.fit(chunks)
    chunk_embs = {c.chunk_id: embedder.get_embedding(c.chunk_id) for c in chunks}
    retriever = RunbookRetriever(top_k=5)
    results = retriever.retrieve(np.zeros(embedder.embedding_dim), chunk_embs, chunks)
    assert results == []


def test_retriever_zero_vector_query_returns_empty() -> None:
    chunks = [_make_chunk(text="high latency")]
    embedder = RunbookEmbedder()
    embedder.fit(chunks)
    chunk_embs = {c.chunk_id: embedder.get_embedding(c.chunk_id) for c in chunks}
    retriever = RunbookRetriever(top_k=5)
    results = retriever.retrieve(np.zeros(embedder.embedding_dim), chunk_embs, chunks)
    assert results == []


def test_retriever_missing_embeddings_with_empty_dict() -> None:
    chunks = [_make_chunk(text="high latency")]
    retriever = RunbookRetriever(top_k=5)
    query_emb = np.zeros(embedding_dim_for_chunk(chunks[0]))
    with pytest.raises(ValueError, match="missing embeddings"):
        retriever.retrieve(query_emb, {}, chunks)


def test_retriever_non_finite_score() -> None:
    chunks = [_make_chunk(text="high latency")]
    embedder = RunbookEmbedder()
    embedder.fit(chunks)
    chunk_embs = {c.chunk_id: embedder.get_embedding(c.chunk_id) for c in chunks}
    retriever = RunbookRetriever(top_k=5)
    bad_query = np.full(embedder.embedding_dim, np.nan)
    with pytest.raises(ValueError, match="non-finite"):
        retriever.retrieve(bad_query, chunk_embs, chunks)


def test_retriever_embedding_dimension_mismatch() -> None:
    chunks = [_make_chunk(text="high latency")]
    embedder = RunbookEmbedder()
    embedder.fit(chunks)
    chunk_embs = {c.chunk_id: embedder.get_embedding(c.chunk_id) for c in chunks}
    retriever = RunbookRetriever(top_k=5)
    bad_query = np.zeros(embedder.embedding_dim + 1)
    with pytest.raises(ValueError, match="dimension mismatch"):
        retriever.retrieve(bad_query, chunk_embs, chunks)


def test_retriever_non_finite_embeddings() -> None:
    chunks = [_make_chunk(text="high latency")]
    embedder = RunbookEmbedder()
    embedder.fit(chunks)
    chunk_embs = {c.chunk_id: np.full(embedder.embedding_dim, np.inf) for c in chunks}
    retriever = RunbookRetriever(top_k=5)
    query_emb = embedder.embed_query("high latency")
    with pytest.raises(ValueError, match="non-finite"):
        retriever.retrieve(query_emb, chunk_embs, chunks)


def test_retriever_duplicate_chunk_ids() -> None:
    chunks = [
        _make_chunk(runbook_id="rb-1", chunk_index=0, text="high latency"),
        _make_chunk(runbook_id="rb-1", chunk_index=0, text="different text"),
    ]
    embedder = RunbookEmbedder()
    embedder.fit(chunks)
    query_emb = embedder.embed_query("high latency")
    chunk_embs = {c.chunk_id: embedder.get_embedding(c.chunk_id) for c in chunks}
    retriever = RunbookRetriever(top_k=5)
    with pytest.raises(ValueError, match="duplicate chunk IDs"):
        retriever.retrieve(query_emb, chunk_embs, chunks)


def test_retriever_deterministic_ordering() -> None:
    chunks = [
        _make_chunk(runbook_id="rb-1", section="symptoms", text="high latency errors"),
        _make_chunk(runbook_id="rb-2", section="symptoms", text="high latency errors"),
    ]
    embedder = RunbookEmbedder()
    embedder.fit(chunks)
    query_emb = embedder.embed_query("high latency")
    chunk_embs = {c.chunk_id: embedder.get_embedding(c.chunk_id) for c in chunks}
    retriever = RunbookRetriever(top_k=5)
    results1 = retriever.retrieve(query_emb, chunk_embs, chunks)
    results2 = retriever.retrieve(query_emb, chunk_embs, chunks)
    assert [r.chunk.chunk_id for r in results1] == [r.chunk.chunk_id for r in results2]


# --- RunbookRAG tests ---


def test_rag_index_replaces_state() -> None:
    rag = RunbookRAG()
    n1 = rag.index(Path("data/runbooks"))
    n2 = rag.index(Path("data/runbooks"))
    assert n1 == n2
    assert n1 == len(rag._chunks)


def test_rag_empty_index_returns_empty() -> None:
    rag = RunbookRAG()
    assert rag.query("anything") == []


def test_rag_preserves_source_filename() -> None:
    rag = RunbookRAG()
    rag.index(Path("data/runbooks"))
    results = rag.query("high latency api gateway")
    for r in results:
        assert r.chunk.source_file.endswith(".md")


def test_rag_source_files_unchanged() -> None:
    path = Path("data/runbooks/rb-001.md")
    original = path.read_text(encoding="utf-8")
    rag = RunbookRAG()
    rag.index(Path("data/runbooks"))
    rag.query("high latency")
    assert path.read_text(encoding="utf-8") == original


def test_rag_full_pipeline() -> None:
    rag = RunbookRAG()
    n = rag.index(Path("data/runbooks"))
    assert n == len(rag._chunks)
    results = rag.query("high latency api gateway")
    assert len(results) > 0
    assert all(r.score > 0.0 for r in results)
    assert all(r.chunk.source_file.endswith(".md") for r in results)
    assert all(isinstance(r.chunk, RunbookChunk) for r in results)
    assert all(isinstance(r, RetrievalResult) for r in results)
