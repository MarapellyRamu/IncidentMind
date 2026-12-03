"""Runbook RAG: local TF-IDF based retrieval over incident runbooks."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-untyped]

from incidentmind.config import settings

EXPECTED_SECTIONS = ["symptoms", "causes", "remediation"]


@dataclass(frozen=True)
class RunbookDocument:
    runbook_id: str
    service: str
    tags: list[str]
    last_updated: str
    path: Path
    title: str
    content: str


@dataclass(frozen=True)
class RunbookChunk:
    chunk_id: str
    runbook_id: str
    service: str
    section: str
    text: str
    source_file: str
    chunk_index: int


@dataclass(frozen=True)
class RetrievalResult:
    chunk: RunbookChunk
    score: float


class RunbookLoader:
    """Loads and parses Markdown runbook files."""

    def load(self, runbook_dir: Path | None = None) -> list[RunbookDocument]:
        if runbook_dir is None:
            runbook_dir = settings.data_dir / "runbooks"
        if not runbook_dir.exists():
            raise ValueError(f"runbook directory does not exist: {runbook_dir}")
        if not runbook_dir.is_dir():
            raise ValueError(f"runbook path is not a directory: {runbook_dir}")

        documents: list[RunbookDocument] = []
        md_files = sorted(runbook_dir.glob("*.md"))
        for path in md_files:
            documents.append(self._parse_file(path))
        return documents

    def _parse_file(self, path: Path) -> RunbookDocument:
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()

        title = ""
        content_start = 0
        for i, line in enumerate(lines):
            if line.startswith("# "):
                title = line[2:].strip()
                content_start = i + 1
                break

        runbook_id = ""
        service = ""
        tags: list[str] = []
        last_updated = ""
        frontmatter_end = content_start
        for i in range(content_start, len(lines)):
            line = lines[i]
            match = re.match(r"\*\*([A-Za-z ]+)\*\*: (.*)", line)
            if match:
                key = match.group(1).strip()
                value = match.group(2).strip()
                if key == "Runbook ID":
                    runbook_id = value
                elif key == "Service":
                    service = value
                elif key == "Tags":
                    tags = [t.strip() for t in value.split(",") if t.strip()]
                elif key == "Last Updated":
                    last_updated = value
                frontmatter_end = i + 1
            else:
                break

        if not runbook_id:
            raise ValueError(f"missing Runbook ID in {path}")
        if not service:
            raise ValueError(f"missing Service in {path}")

        content = "\n".join(lines[frontmatter_end:]).strip()

        return RunbookDocument(
            runbook_id=runbook_id,
            service=service,
            tags=tags,
            last_updated=last_updated,
            path=path,
            title=title,
            content=content,
        )


class RunbookChunker:
    """Splits runbook documents into section-based chunks."""

    def chunk(self, documents: list[RunbookDocument]) -> list[RunbookChunk]:
        chunks: list[RunbookChunk] = []
        seen_ids: set[str] = set()

        for doc in documents:
            sections = self._extract_sections(doc.content)

            chunk_index = 0
            found_expected = False
            for section in EXPECTED_SECTIONS:
                if section in sections and sections[section].strip():
                    chunk_id = f"{doc.runbook_id}#{section}#{chunk_index}"
                    if chunk_id in seen_ids:
                        raise ValueError(f"duplicate chunk ID: {chunk_id}")
                    seen_ids.add(chunk_id)
                    chunks.append(
                        RunbookChunk(
                            chunk_id=chunk_id,
                            runbook_id=doc.runbook_id,
                            service=doc.service,
                            section=section,
                            text=sections[section].strip(),
                            source_file=doc.path.name,
                            chunk_index=chunk_index,
                        )
                    )
                    chunk_index += 1
                    found_expected = True

            if not found_expected:
                fallback_text = doc.content.strip()
                if fallback_text:
                    chunk_id = f"{doc.runbook_id}#content#{chunk_index}"
                    if chunk_id in seen_ids:
                        raise ValueError(f"duplicate chunk ID: {chunk_id}")
                    seen_ids.add(chunk_id)
                    chunks.append(
                        RunbookChunk(
                            chunk_id=chunk_id,
                            runbook_id=doc.runbook_id,
                            service=doc.service,
                            section="content",
                            text=fallback_text,
                            source_file=doc.path.name,
                            chunk_index=chunk_index,
                        )
                    )

        return chunks

    def _extract_sections(self, content: str) -> dict[str, str]:
        sections: dict[str, str] = {}
        current_section: str | None = None
        current_lines: list[str] = []

        for line in content.splitlines():
            if line.startswith("## "):
                if current_section is not None:
                    sections[current_section] = "\n".join(current_lines)
                current_section = line[3:].strip().lower()
                current_lines = []
            else:
                if current_section is not None:
                    current_lines.append(line)

        if current_section is not None:
            sections[current_section] = "\n".join(current_lines)

        return sections


class RunbookEmbedder:
    """TF-IDF based embedder for runbook chunks."""

    def __init__(self) -> None:
        self._vectorizer: TfidfVectorizer | None = None
        self._fitted = False
        self._has_vocabulary = False
        self._chunk_ids: list[str] = []
        self._embeddings: np.ndarray = np.zeros((0, 0))

    def fit(self, chunks: list[RunbookChunk]) -> RunbookEmbedder:
        self._chunk_ids = [c.chunk_id for c in chunks]
        self._fitted = True

        if not chunks:
            self._has_vocabulary = False
            self._embeddings = np.zeros((0, 0))
            self._vectorizer = TfidfVectorizer()
            return self

        texts = [c.text for c in chunks]
        try:
            self._vectorizer = TfidfVectorizer()
            self._embeddings = self._vectorizer.fit_transform(texts).toarray()
            self._has_vocabulary = (
                self._vectorizer.vocabulary_ is not None
                and len(self._vectorizer.vocabulary_) > 0
            )
        except ValueError:
            # Empty vocabulary: all texts are empty or contain no usable tokens.
            self._has_vocabulary = False
            self._embeddings = np.zeros((len(chunks), 0))
        return self

    def transform(self, chunks: list[RunbookChunk]) -> np.ndarray:
        if not self._fitted or self._vectorizer is None:
            raise ValueError("RunbookEmbedder is not fitted")
        if not chunks:
            return np.zeros((0, self.embedding_dim))
        if not self._has_vocabulary:
            return np.zeros((len(chunks), 0))
        texts = [c.text for c in chunks]
        return self._vectorizer.transform(texts).toarray()

    def embed_query(self, query: str) -> np.ndarray:
        if not self._fitted or self._vectorizer is None:
            return np.zeros(0)
        if not self._has_vocabulary:
            return np.zeros(0)
        query_vec = self._vectorizer.transform([query]).toarray()[0]
        return query_vec

    def get_embedding(self, chunk_id: str) -> np.ndarray | None:
        if chunk_id not in self._chunk_ids:
            return None
        idx = self._chunk_ids.index(chunk_id)
        return self._embeddings[idx]

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def embedding_dim(self) -> int:
        if self._embeddings.ndim == 2:
            return self._embeddings.shape[1]
        return 0


class RunbookRetriever:
    """Retrieves relevant chunks using cosine similarity."""

    def __init__(self, top_k: int = 5) -> None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be an integer")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self.top_k = top_k

    def retrieve(
        self,
        query_embedding: np.ndarray,
        chunk_embeddings: dict[str, np.ndarray],
        chunks: list[RunbookChunk],
    ) -> list[RetrievalResult]:
        if not chunks:
            return []

        # Validate duplicate chunk IDs
        chunk_ids = [c.chunk_id for c in chunks]
        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("duplicate chunk IDs in chunks")

        # Validate missing embeddings
        missing = [c.chunk_id for c in chunks if c.chunk_id not in chunk_embeddings]
        if missing:
            raise ValueError(f"missing embeddings for chunks: {missing}")

        # Validate query embedding for NaN/infinity
        if not np.all(np.isfinite(query_embedding)):
            raise ValueError("query embedding contains non-finite values")

        # Validate embedding dimensions before zero-norm check
        if query_embedding.ndim != 1:
            raise ValueError(
                f"query embedding must be 1-dimensional, got {query_embedding.ndim} dimensions"
            )
        for chunk in chunks:
            chunk_vec = chunk_embeddings[chunk.chunk_id]
            if chunk_vec.shape != query_embedding.shape:
                raise ValueError(
                    f"embedding dimension mismatch for chunk {chunk.chunk_id}: "
                    f"expected {query_embedding.shape}, got {chunk_vec.shape}"
                )

        query_norm = float(np.linalg.norm(query_embedding))
        if query_norm == 0.0:
            return []

        results: list[RetrievalResult] = []
        for chunk in chunks:
            chunk_id = chunk.chunk_id
            chunk_vec = chunk_embeddings[chunk_id]

            # Validate chunk embedding for NaN/infinity
            if not np.all(np.isfinite(chunk_vec)):
                raise ValueError(
                    f"chunk embedding contains non-finite values: {chunk_id}"
                )

            chunk_norm = float(np.linalg.norm(chunk_vec))
            if chunk_norm == 0.0:
                continue

            score = float(
                np.dot(query_embedding, chunk_vec) / (query_norm * chunk_norm)
            )
            if not math.isfinite(score):
                raise ValueError(f"non-finite similarity score for chunk {chunk_id}")
            if score <= 0.0:
                continue
            results.append(RetrievalResult(chunk=chunk, score=score))

        results.sort(key=lambda r: (-r.score, r.chunk.chunk_id))
        return results[: self.top_k]


class RunbookRAG:
    """End-to-end runbook RAG pipeline."""

    def __init__(self, top_k: int = 5) -> None:
        self.top_k = top_k
        self._loader = RunbookLoader()
        self._chunker = RunbookChunker()
        self._embedder = RunbookEmbedder()
        self._retriever = RunbookRetriever(top_k=top_k)
        self._chunks: list[RunbookChunk] = []
        self._indexed = False

    def index(self, runbook_dir: Path | None = None) -> int:
        documents = self._loader.load(runbook_dir)
        chunks = self._chunker.chunk(documents)
        self._embedder.fit(chunks)
        self._chunks = chunks
        self._indexed = True
        return len(chunks)

    def query(self, query: str) -> list[RetrievalResult]:
        if not self._indexed or not self._chunks:
            return []

        query_embedding = self._embedder.embed_query(query)
        if query_embedding.size == 0:
            return []

        # Check embedding dimensions before zero-query-vector early return
        for chunk in self._chunks:
            emb = self._embedder.get_embedding(chunk.chunk_id)
            if emb is not None and emb.shape != query_embedding.shape:
                raise ValueError(
                    f"embedding dimension mismatch for chunk {chunk.chunk_id}: "
                    f"expected {query_embedding.shape}, got {emb.shape}"
                )

        if float(np.linalg.norm(query_embedding)) == 0.0:
            return []

        chunk_embeddings: dict[str, np.ndarray] = {}
        for chunk in self._chunks:
            emb = self._embedder.get_embedding(chunk.chunk_id)
            if emb is not None:
                chunk_embeddings[chunk.chunk_id] = emb

        return self._retriever.retrieve(query_embedding, chunk_embeddings, self._chunks)
