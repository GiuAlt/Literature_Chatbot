"""
ingest.py — Due fasi separate per evitare problemi di RAM:
  Fase 1: estrae testo da tutti i PDF e salva i chunk in un file JSON (nessun modello ML)
  Fase 2: carica il modello di embedding UNA volta e processa tutto in batch

Uso:
    python ingest.py
"""

import hashlib
import json
import signal
from pathlib import Path

import chromadb
import numpy as np
import pymupdf
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import (
    PDF_DIR, CHROMA_DIR, CHUNK_SIZE, CHUNK_OVERLAP,
    TOP_K_RESULTS, EMBEDDING_MODEL
)

CHUNKS_CACHE = Path("chunks_cache.json")  # file temporaneo tra fase 1 e fase 2


# ── Helpers ────────────────────────────────────────────────────────────────────

def _timeout_handler(signum, frame):
    raise TimeoutError("PDF timeout")


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Estrae testo da un PDF con timeout di 20 secondi."""
    if pdf_path.stat().st_size == 0:
        print(f"  ⚠️  Saltato {pdf_path.name} (file vuoto/non scaricato)")
        return ""

    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(20)

    try:
        doc = pymupdf.open(str(pdf_path))
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        signal.alarm(0)
        return text
    except TimeoutError:
        print(f"  ⚠️  Saltato {pdf_path.name} (timeout)")
        return ""
    except Exception as e:
        print(f"  ⚠️  Errore su {pdf_path.name}: {e}")
        signal.alarm(0)
        return ""


def chunk_text(text: str) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end]
        if end < len(text):
            last_period = chunk.rfind(". ")
            if last_period > CHUNK_SIZE * 0.5:
                chunk = chunk[:last_period + 1]
        chunks.append(chunk.strip())
        start += len(chunk) - CHUNK_OVERLAP
    return [c for c in chunks if len(c) > 100]


def stable_id(source: str, chunk_index: int) -> str:
    return hashlib.md5(f"{source}_{chunk_index}".encode()).hexdigest()


# ── Fase 1: estrazione testo ───────────────────────────────────────────────────

def phase1_extract(pdf_dir: Path) -> list[dict]:
    """
    Estrae testo da tutti i PDF e restituisce lista di chunk.
    NESSUN modello ML caricato in questa fase — solo lettura file.
    """
    print("\n" + "═"*60)
    print("📄 FASE 1 — Estrazione testo dai PDF")
    print("═"*60)

    pdfs = list(pdf_dir.rglob("*.pdf"))
    print(f"  Trovati {len(pdfs)} PDF in {pdf_dir}")

    all_chunks = []
    skipped = 0

    for pdf_path in tqdm(pdfs, desc="Estraendo testo"):
        text = extract_text_from_pdf(pdf_path)
        if not text.strip():
            skipped += 1
            continue

        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "id":     stable_id(pdf_path.name, i),
                "text":   chunk,
                "source": pdf_path.name,
                "chunk_index":  i,
                "total_chunks": len(chunks),
            })

    print(f"\n  ✅ Estratti {len(all_chunks)} chunk da {len(pdfs) - skipped} PDF")
    print(f"  ⚠️  Saltati {skipped} PDF (vuoti o problematici)")

    # Salva su disco tra le due fasi
    with open(CHUNKS_CACHE, "w") as f:
        json.dump(all_chunks, f)
    print(f"  💾 Chunk salvati in {CHUNKS_CACHE}")

    return all_chunks


# ── Fase 2: embedding e salvataggio in ChromaDB ────────────────────────────────

def phase2_embed(all_chunks: list[dict]):
    """
    Carica il modello UNA volta, fa gli embedding in batch, salva in ChromaDB.
    """
    print("\n" + "═"*60)
    print("🔢 FASE 2 — Embedding e salvataggio in ChromaDB")
    print("═"*60)

    # Carica ChromaDB SENZA embedding function interna (evitiamo il doppio carico)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name="literature",
        metadata={"hnsw:space": "cosine"},
    )

    # Filtra chunk già presenti
    existing_ids = set(collection.get()["ids"])
    new_chunks = [c for c in all_chunks if c["id"] not in existing_ids]

    if not new_chunks:
        print(f"  ✅ Nessun chunk nuovo da aggiungere. DB ha {collection.count()} chunk.")
        return

    print(f"  Chunk totali:  {len(all_chunks)}")
    print(f"  Già nel DB:    {len(existing_ids)}")
    print(f"  Da aggiungere: {len(new_chunks)}")

    # Carica modello di embedding UNA sola volta
    print(f"\n  Caricando modello {EMBEDDING_MODEL}...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print(f"  ✅ Modello caricato")

    # Embedding in batch da 32 (bilancia velocità e RAM)
    BATCH = 32
    texts = [c["text"] for c in new_chunks]

    print(f"\n  Calcolando embeddings in batch da {BATCH}...")
    embeddings = model.encode(
        texts,
        batch_size=BATCH,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    # Salva in ChromaDB in batch
    print(f"\n  Salvando in ChromaDB...")
    for i in range(0, len(new_chunks), 100):
        batch = new_chunks[i:i+100]
        batch_emb = embeddings[i:i+100]
        collection.add(
            ids=       [c["id"] for c in batch],
            documents= [c["text"] for c in batch],
            embeddings=batch_emb.tolist(),
            metadatas= [{"source": c["source"],
                         "chunk_index": c["chunk_index"],
                         "total_chunks": c["total_chunks"]} for c in batch],
        )

    print(f"\n  ✅ Fatto! DB ora ha {collection.count()} chunk totali.")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    # Fase 1 — solo lettura PDF, nessun ML
    all_chunks = phase1_extract(PDF_DIR)

    if not all_chunks:
        print("Nessun chunk estratto. Controlla che ci siano PDF validi nella cartella.")
        exit(1)

    # Fase 2 — embedding + ChromaDB
    phase2_embed(all_chunks)

    # Pulizia file temporaneo
    if CHUNKS_CACHE.exists():
        CHUNKS_CACHE.unlink()
        print(f"  🗑️  Cache temporanea rimossa")
