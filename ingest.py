"""
ingest.py — Parse your PDFs, chunk them, embed, and store in ChromaDB.
Run this once (and re-run when you add new papers).

Usage:
    python ingest.py
    python ingest.py --pdf papers/specific_paper.pdf   # add a single paper
"""

import argparse
import hashlib
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
import pymupdf  # pip install pymupdf
from tqdm import tqdm

from config import (
    PDF_DIR, CHROMA_DIR, CHUNK_SIZE, CHUNK_OVERLAP,
    TOP_K_RESULTS, EMBEDDING_MODEL
)


# ── Helpers ────────────────────────────────────────────────────────────────────

import signal
### scippa un pdf che ci mette piu di 30 secondi
def _timeout_handler(signum, frame):
    raise TimeoutError("PDF timeout")

def extract_text_from_pdf(pdf_path: Path) -> str:
    if pdf_path.stat().st_size == 0:
        print(f"  ⚠️  Saltato {pdf_path.name} (file vuoto)")
        return ""
    
    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(30)  # 30 secondi max per PDF
    
    try:
        doc = pymupdf.open(str(pdf_path))
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        signal.alarm(0)  # cancella il timer
        return text
    except TimeoutError:
        print(f"  ⚠️  Saltato {pdf_path.name} (timeout)")
        return ""
    except Exception as e:
        print(f"  ⚠️  Errore su {pdf_path.name}: {e}")
        signal.alarm(0)
        return ""


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping chunks.
    Simple character-based splitting — good enough for retrieval.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        # Try to end at a sentence boundary (period + space) to avoid mid-sentence cuts
        if end < len(text):
            last_period = chunk.rfind(". ")
            if last_period > chunk_size * 0.5:  # only snap if we found one in the 2nd half
                chunk = chunk[: last_period + 1]
        chunks.append(chunk.strip())
        start += len(chunk) - overlap
    return [c for c in chunks if len(c) > 100]  # drop tiny fragments


def stable_id(pdf_path: Path, chunk_index: int) -> str:
    """Generate a stable unique ID for each chunk so we can skip re-ingesting."""
    key = f"{pdf_path.name}_{chunk_index}"
    return hashlib.md5(key.encode()).hexdigest()


# ── Core ingestion ─────────────────────────────────────────────────────────────

def get_collection():
    """Return (or create) the ChromaDB collection."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
    collection = client.get_or_create_collection(
        name="literature",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def ingest_pdf(pdf_path: Path, collection) -> int:
    """Ingest a single PDF. Returns number of NEW chunks added."""
    print(f"  Processing: {pdf_path.name}")
    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        print(f"  ⚠️  No text extracted from {pdf_path.name} (scanned PDF?)")
        return 0

    chunks = chunk_text(text)
    new_chunks = 0

    for i, chunk in enumerate(chunks):
        chunk_id = stable_id(pdf_path, i)

        # Skip if already in the DB
        existing = collection.get(ids=[chunk_id])
        if existing["ids"]:
            continue

        collection.add(
            ids=[chunk_id],
            documents=[chunk],
            metadatas=[{
                "source": pdf_path.name,
                "chunk_index": i,
                "total_chunks": len(chunks),
            }],
        )
        new_chunks += 1

    return new_chunks


def ingest_all(pdf_dir: Path = PDF_DIR):
    """Ingest all PDFs in the target directory."""
    pdf_dir.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    pdfs = list(pdf_dir.rglob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {pdf_dir}. Add your papers there and re-run.")
        return

    print(f"Found {len(pdfs)} PDFs. Loading vector DB...")
    collection = get_collection()

    total_new = 0
    for pdf_path in tqdm(pdfs, desc="Ingesting PDFs"):
        total_new += ingest_pdf(pdf_path, collection)

    print(f"\n✅ Done. {total_new} new chunks added. DB now has {collection.count()} total chunks.")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=str, default=None, help="Ingest a single PDF file")
    args = parser.parse_args()

    if args.pdf:
        collection = get_collection()
        n = ingest_pdf(Path(args.pdf), collection)
        print(f"Added {n} new chunks from {args.pdf}")
    else:
        ingest_all()


def extract_text_from_pdf(pdf_path: Path) -> str:
    if pdf_path.stat().st_size == 0:
        print(f"  ⚠️  Saltato {pdf_path.name} (file non scaricato da iCloud)")
        return ""
    try:
        doc = pymupdf.open(str(pdf_path))
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text
    except Exception as e:
        print(f"  ⚠️  Errore su {pdf_path.name}: {e}")
        return ""