"""
FAISS Vector Store and Embedding Providers for Automotive Maintenance RAG.
"""

import os
import json
import hashlib
import logging
from dataclasses import dataclass
from typing import List, Protocol, Optional

import faiss
import numpy as np

from rag_assistant.document_loader import (
    DocumentChunk,
    discover_documents,
    load_and_chunk_documents,
)

logger = logging.getLogger("rag_assistant.vector_store")


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    model_name: str

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        ...

    def embed_query(self, text: str) -> np.ndarray:
        ...


class SentenceTransformerEmbedder:
    """Dense semantic embedder powered by sentence-transformers (lazy-loaded)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        model = self._get_model()
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        model = self._get_model()
        vector = model.encode([text], normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vector, dtype=np.float32)


class DeterministicHashEmbedder:
    """
    Lightweight offline hash-projection embedder (used in offline tests or as
    a fallback if HuggingFace model weights cannot be downloaded).
    """

    def __init__(self, dim: int = 256, model_name: str = "deterministic-hash-256"):
        self.dim = dim
        self.model_name = model_name

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = [tok.strip(".,:;!?()[]{}\"'`°%/").lower() for tok in text.split()]
        tokens = [t for t in tokens if t]
        if not tokens:
            return vec

        # Unigrams + bigrams for better phrase matching
        features = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode_one(text).reshape(1, -1).astype(np.float32)


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    source: str
    file_type: str
    page: int | None
    score: float


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix.astype(np.float32)
    arr = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


def _compute_corpus_manifest(knowledge_dir: str, embedder_name: str) -> dict:
    files_info = []
    for fpath in discover_documents(knowledge_dir):
        stat = os.stat(fpath)
        files_info.append(
            {
                "path": os.path.relpath(fpath, knowledge_dir).replace("\\", "/"),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    return {
        "embedder_model": embedder_name,
        "files": files_info,
    }


class FaissVectorStore:
    """FAISS inner-product (cosine similarity) vector database for maintenance documents."""

    def __init__(self, embedder: Optional[Embedder] = None):
        self.embedder: Embedder = embedder or SentenceTransformerEmbedder()
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: List[DocumentChunk] = []
        self.fallback_used: bool = False

    def _embed_with_fallback(self, texts: List[str], is_query: bool = False) -> np.ndarray:
        try:
            if is_query:
                vecs = self.embedder.embed_query(texts[0])
            else:
                vecs = self.embedder.embed_documents(texts)
            return _normalize_rows(vecs)
        except Exception as exc:
            if isinstance(self.embedder, DeterministicHashEmbedder):
                raise
            logger.warning(
                "Primary embedder '%s' unavailable (%s). Falling back to DeterministicHashEmbedder.",
                getattr(self.embedder, "model_name", "unknown"),
                exc,
            )
            self.embedder = DeterministicHashEmbedder()
            self.fallback_used = True
            if is_query:
                vecs = self.embedder.embed_query(texts[0])
            else:
                vecs = self.embedder.embed_documents(texts)
            return _normalize_rows(vecs)

    def build_from_chunks(self, chunks: List[DocumentChunk]) -> int:
        """Embed all document chunks and populate an in-memory FAISS IndexFlatIP."""
        self.chunks = list(chunks)
        if not self.chunks:
            self.index = None
            return 0

        texts = [c.text for c in self.chunks]
        embeddings = self._embed_with_fallback(texts, is_query=False)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        self.index = index
        return len(self.chunks)

    def save(self, index_dir: str, manifest: Optional[dict] = None) -> None:
        os.makedirs(index_dir, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, os.path.join(index_dir, "index.faiss"))
        with open(os.path.join(index_dir, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump([c.to_dict() for c in self.chunks], f, indent=2)
        if manifest is not None:
            with open(os.path.join(index_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)

    def load(self, index_dir: str) -> bool:
        index_path = os.path.join(index_dir, "index.faiss")
        chunks_path = os.path.join(index_dir, "chunks.json")
        if not os.path.exists(index_path) or not os.path.exists(chunks_path):
            return False
        self.index = faiss.read_index(index_path)
        with open(chunks_path, "r", encoding="utf-8") as f:
            raw_chunks = json.load(f)
        self.chunks = [DocumentChunk.from_dict(c) for c in raw_chunks]
        return True

    def load_or_build(
        self,
        knowledge_dir: str,
        index_dir: str,
        force_rebuild: bool = False,
    ) -> int:
        """Load persisted FAISS index if manifest matches knowledge_dir, else rebuild and persist."""
        embedder_name = getattr(self.embedder, "model_name", "custom")
        current_manifest = _compute_corpus_manifest(knowledge_dir, embedder_name)
        manifest_path = os.path.join(index_dir, "manifest.json")

        if not force_rebuild and os.path.exists(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    saved_manifest = json.load(f)
                if saved_manifest == current_manifest and self.load(index_dir):
                    return len(self.chunks)
            except Exception as exc:
                logger.warning("Failed to load cached FAISS index, rebuilding: %s", exc)

        chunks = load_and_chunk_documents(knowledge_dir)
        count = self.build_from_chunks(chunks)
        # Recompute manifest after potential fallback embedder switch
        final_manifest = _compute_corpus_manifest(
            knowledge_dir,
            getattr(self.embedder, "model_name", embedder_name),
        )
        if count > 0:
            self.save(index_dir, manifest=final_manifest)
        return count

    def search(self, query: str, top_k: int = 4) -> List[RetrievedChunk]:
        """Retrieve top_k most relevant chunks from FAISS for the query."""
        if not query or not query.strip() or self.index is None or not self.chunks:
            return []

        k = min(max(1, top_k), len(self.chunks))
        query_vec = self._embed_with_fallback([query.strip()], is_query=True)

        if query_vec.shape[1] != self.index.d:
            # Rebuild on dimension mismatch (e.g. embedder changed)
            self.build_from_chunks(self.chunks)
            query_vec = self._embed_with_fallback([query.strip()], is_query=True)

        scores, indices = self.index.search(query_vec, k)
        results: List[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    source=chunk.source,
                    file_type=chunk.file_type,
                    page=chunk.page,
                    score=float(score),
                )
            )
        return results

