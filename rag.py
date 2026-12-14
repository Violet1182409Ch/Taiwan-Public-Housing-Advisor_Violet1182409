"""Lightweight RAG indexer and retriever for Taiwan social housing regulations."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

load_dotenv()

DATA_DIR = Path(__file__).parent / "data"
INDEX_PATH = DATA_DIR / "rag_index.json"
EMBEDDING_MODEL = "text-embedding-3-small"


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _chunk_text(text: str, chunk_size: int = 750, overlap: int = 120) -> list[str]:
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        piece = text[start:end].strip()
        if len(piece) >= 40:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def extract_documents(data_dir: Path = DATA_DIR) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract text chunks from all .txt and .pdf files in data_dir."""
    chunks: list[dict[str, Any]] = []
    report: list[dict[str, Any]] = []

    files = sorted(
        [p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in (".txt", ".pdf")]
    )
    for path in files:
        if path.suffix.lower() == ".txt":
            raw = path.read_text(encoding="utf-8", errors="ignore")
            cleaned = _clean_text(raw)
            file_chunks = _chunk_text(cleaned)
            for idx, text in enumerate(file_chunks):
                chunks.append(
                    {
                        "id": f"{path.name}#c{idx}",
                        "source": path.name,
                        "page": 1,
                        "text": text,
                    }
                )
            report.append({"file": path.name, "chars": len(cleaned), "chunks": len(file_chunks)})
        else:
            try:
                reader = PdfReader(str(path))
                total_chars = 0
                file_chunk_count = 0
                for page_num, page in enumerate(reader.pages, start=1):
                    page_text = _clean_text(page.extract_text() or "")
                    total_chars += len(page_text)
                    for idx, piece in enumerate(_chunk_text(page_text)):
                        chunks.append(
                            {
                                "id": f"{path.name}#p{page_num}c{idx}",
                                "source": path.name,
                                "page": page_num,
                                "text": piece,
                            }
                        )
                        file_chunk_count += 1
                report.append(
                    {
                        "file": path.name,
                        "chars": total_chars,
                        "chunks": file_chunk_count,
                        "warning": "No selectable text (likely scanned PDF)" if total_chars == 0 else "",
                    }
                )
            except Exception as exc:  # pragma: no cover - defensive PDF handling
                report.append({"file": path.name, "chars": 0, "chunks": 0, "warning": str(exc)})

    return chunks, report


def _embed_texts(texts: list[str], client: OpenAI, batch_size: int = 64) -> list[list[float]]:
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        embeddings.extend([item.embedding for item in resp.data])
    return embeddings


def build_index(api_key: str | None = None, with_embeddings: bool = True) -> dict[str, Any]:
    """Build and save data/rag_index.json from regulation files in data/."""
    chunks, report = extract_documents(DATA_DIR)
    has_embeddings = False

    if with_embeddings and chunks:
        client = OpenAI(api_key=api_key) if api_key else OpenAI()
        texts = [c["text"] for c in chunks]
        vectors = _embed_texts(texts, client)
        for chunk, vec in zip(chunks, vectors):
            chunk["embedding"] = vec
        has_embeddings = True

    index_payload = {
        "embedding_model": EMBEDDING_MODEL if has_embeddings else None,
        "chunk_count": len(chunks),
        "report": report,
        "chunks": chunks,
    }
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(index_payload, f, ensure_ascii=False)
    return index_payload


def load_index() -> dict[str, Any] | None:
    if not INDEX_PATH.exists():
        return None
    with open(INDEX_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _keyword_score(query: str, text: str) -> float:
    # Support both English words and 2-char Chinese n-grams for zero-dependency matching
    tokens = set(re.findall(r"[A-Za-z0-9_]+", query.lower()))
    cjk = re.findall(r"[\u4e00-\u9fff]+", query)
    for seq in cjk:
        for i in range(max(1, len(seq) - 1)):
            tokens.add(seq[i : i + 2])
    if not tokens:
        return 0.0
    lower_text = text.lower()
    hits = sum(1 for tok in tokens if tok in lower_text)
    return hits / len(tokens)


def retrieve_chunks(
    query: str,
    top_k: int = 6,
    api_key: str | None = None,
) -> list[dict[str, Any]]:
    """Return top_k relevant chunks using vector cosine similarity + keyword boost."""
    index = load_index()
    if index is None or not index.get("chunks"):
        return []

    chunks = index["chunks"]
    query_vec: list[float] | None = None
    if index.get("embedding_model") and chunks[0].get("embedding"):
        try:
            client = OpenAI(api_key=api_key) if api_key else OpenAI()
            resp = client.embeddings.create(model=EMBEDDING_MODEL, input=[query])
            query_vec = resp.data[0].embedding
        except Exception:
            query_vec = None

    scored: list[tuple[float, dict[str, Any]]] = []
    for chunk in chunks:
        kw = _keyword_score(query, chunk["text"])
        if query_vec is not None and chunk.get("embedding"):
            sem = _cosine_similarity(query_vec, chunk["embedding"])
            score = 0.80 * sem + 0.20 * kw
        else:
            score = kw
        scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    results: list[dict[str, Any]] = []
    for score, chunk in scored[:top_k]:
        results.append(
            {
                "id": chunk["id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "score": round(score, 4),
                "text": chunk["text"],
            }
        )
    return results


if __name__ == "__main__":
    print("Extracting documents from data/ and building RAG index...")
    payload = build_index(with_embeddings=True)
    print(f"Saved {payload['chunk_count']} chunks to {INDEX_PATH}")
    for row in payload["report"]:
        warn = f" [WARNING: {row['warning']}]" if row.get("warning") else ""
        print(f" - {row['file']}: {row['chars']} chars, {row['chunks']} chunks{warn}")
