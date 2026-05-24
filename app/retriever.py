"""
RAG retriever for Finn.

Uses ChromaDB as the vector store and sentence-transformers for embeddings.
Both are free, open source, and run locally — no external API calls for
retrieval, which is important for keeping wellness queries private.

Production swap-out points:
- ChromaDB → Pinecone, Weaviate, or pgvector when scale > ~1M docs
- sentence-transformers → a domain-tuned health embedding model
- Add re-ranking layer (Cohere rerank, or local cross-encoder) for v1
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from app.config import config

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """A single retrieved chunk with provenance and relevance score."""
    text: str
    source: str
    score: float  # cosine similarity, higher is better


class KnowledgeBaseRetriever:
    """Wraps ChromaDB + local embeddings for KB retrieval."""

    COLLECTION_NAME = "finn_kb"

    def __init__(self) -> None:
        self._client = chromadb.PersistentClient(
            path=config.chroma_path,
            settings=Settings(anonymized_telemetry=False),
        )
        self._embedder = SentenceTransformer(config.embedding_model)
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def ingest_directory(self, kb_dir: str) -> int:
        """
        Walk a directory of markdown files, chunk them by section, embed,
        and upsert into Chroma. Returns the number of chunks ingested.
        """
        kb_path = Path(kb_dir)
        if not kb_path.exists():
            raise FileNotFoundError(f"KB directory not found: {kb_dir}")

        documents: List[str] = []
        ids: List[str] = []
        metadatas: List[dict] = []

        for md_file in sorted(kb_path.glob("*.md")):
            chunks = self._chunk_markdown(md_file.read_text())
            for i, chunk in enumerate(chunks):
                doc_id = f"{md_file.stem}::{i}"
                documents.append(chunk)
                ids.append(doc_id)
                metadatas.append({"source": md_file.name, "chunk_index": i})

        if not documents:
            logger.warning("No documents found to ingest in %s", kb_dir)
            return 0

        embeddings = self._embedder.encode(
            documents, show_progress_bar=False, normalize_embeddings=True
        ).tolist()

        # Upsert handles re-ingestion without dupes.
        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        logger.info("Ingested %d chunks from %s", len(documents), kb_dir)
        return len(documents)

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """
        Embed query, search Chroma, return top_k chunks above the similarity
        threshold. An empty list signals 'out of scope' to the orchestrator.
        """
        top_k = top_k or config.top_k

        query_emb = self._embedder.encode(
            [query], normalize_embeddings=True
        ).tolist()

        results = self._collection.query(
            query_embeddings=query_emb,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        if not results["documents"] or not results["documents"][0]:
            return []

        chunks: List[RetrievedChunk] = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # Chroma returns cosine distance; convert to similarity.
            similarity = 1.0 - dist
            if similarity < config.similarity_threshold:
                continue
            chunks.append(
                RetrievedChunk(
                    text=doc,
                    source=meta.get("source", "unknown"),
                    score=similarity,
                )
            )
        return chunks

    @staticmethod
    def _chunk_markdown(text: str, max_chars: int = 1200) -> List[str]:
        """
        Split markdown on H2 headers. Each section becomes a chunk.
        If a section exceeds max_chars, split it further on paragraph breaks.
        Simple and predictable beats clever for v0.
        """
        sections: List[str] = []
        current: List[str] = []

        for line in text.splitlines():
            if line.startswith("## ") and current:
                sections.append("\n".join(current).strip())
                current = [line]
            else:
                current.append(line)
        if current:
            sections.append("\n".join(current).strip())

        # Split oversized sections on paragraph boundaries.
        final: List[str] = []
        for section in sections:
            if len(section) <= max_chars:
                final.append(section)
                continue
            paragraphs = section.split("\n\n")
            buf = ""
            for para in paragraphs:
                if len(buf) + len(para) + 2 > max_chars and buf:
                    final.append(buf.strip())
                    buf = para
                else:
                    buf = f"{buf}\n\n{para}" if buf else para
            if buf:
                final.append(buf.strip())
        return [c for c in final if c]
