"""
Document loader and overlapping text chunker for automotive maintenance RAG.
Supports PDF (.pdf), plain text (.txt), and Markdown (.md) documents.
"""

import os
import logging
from dataclasses import dataclass, asdict
from typing import List

from pypdf import PdfReader

logger = logging.getLogger("rag_assistant.document_loader")

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    source: str
    file_type: str
    page: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DocumentChunk":
        return cls(
            chunk_id=data["chunk_id"],
            text=data["text"],
            source=data["source"],
            file_type=data["file_type"],
            page=data.get("page"),
        )


def split_text_into_chunks(
    text: str,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> List[str]:
    """Split text into overlapping chunks along paragraph/sentence boundaries where possible."""
    cleaned = "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").splitlines()).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking at paragraph, newline, or sentence boundary
            for sep in ("\n\n", "\n", ". ", " "):
                split_pos = cleaned.rfind(sep, start + int(chunk_size * 0.45), end)
                if split_pos != -1:
                    end = split_pos + len(sep)
                    break

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        next_start = max(start + 1, end - chunk_overlap)
        start = next_start

    return chunks


def _read_text_file(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def _read_pdf_pages(file_path: str) -> List[tuple[int, str]]:
    pages: List[tuple[int, str]] = []
    reader = PdfReader(file_path)
    for idx, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append((idx, extracted))
    return pages


def discover_documents(knowledge_dir: str) -> List[str]:
    """Return sorted absolute paths to supported maintenance documents in knowledge_dir."""
    if not knowledge_dir or not os.path.isdir(knowledge_dir):
        return []
    paths: List[str] = []
    for root, _, files in os.walk(knowledge_dir):
        for fname in sorted(files):
            ext = os.path.splitext(fname)[1].lower()
            if ext in SUPPORTED_EXTENSIONS:
                paths.append(os.path.join(root, fname))
    return sorted(paths)


def load_and_chunk_documents(
    knowledge_dir: str,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> List[DocumentChunk]:
    """Load all supported PDF/TXT/MD documents from knowledge_dir and split into chunks."""
    all_chunks: List[DocumentChunk] = []
    doc_paths = discover_documents(knowledge_dir)

    for fpath in doc_paths:
        rel_source = os.path.relpath(fpath, knowledge_dir).replace("\\", "/")
        ext = os.path.splitext(fpath)[1].lower().lstrip(".")

        try:
            if ext == "pdf":
                pages = _read_pdf_pages(fpath)
                for page_num, page_text in pages:
                    for idx, chunk_text in enumerate(
                        split_text_into_chunks(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                    ):
                        all_chunks.append(
                            DocumentChunk(
                                chunk_id=f"{rel_source}#p{page_num}_c{idx}",
                                text=chunk_text,
                                source=rel_source,
                                file_type="pdf",
                                page=page_num,
                            )
                        )
            else:
                raw_text = _read_text_file(fpath)
                for idx, chunk_text in enumerate(
                    split_text_into_chunks(raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                ):
                    all_chunks.append(
                        DocumentChunk(
                            chunk_id=f"{rel_source}#c{idx}",
                            text=chunk_text,
                            source=rel_source,
                            file_type=ext,
                            page=None,
                        )
                    )
        except Exception as exc:
            logger.warning("Failed to load knowledge document '%s': %s", fpath, exc)
            continue

    return all_chunks

