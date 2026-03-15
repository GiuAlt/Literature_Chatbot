"""
build_db.py — Costruisce ChromaDB dai file scaricati da Kaggle.

Uso:
    python build_db.py
    
Assicurati che chunks_meta.json e embeddings.npy siano nella stessa cartella.
"""

import json
import numpy as np
import chromadb
from pathlib import Path
from config import CHROMA_DIR

def build():
    base = Path(__file__).parent

    chunks_file = base / 'chunks_meta.json'
    emb_file    = base / 'embeddings.npy'

    if not chunks_file.exists():
        print(f'❌ Non trovo {chunks_file}')
        return
    if not emb_file.exists():
        print(f'❌ Non trovo {emb_file}')
        return

    print('📦 Caricando chunks_meta.json...')
    chunks_meta = json.loads(chunks_file.read_text())

    print('📦 Caricando embeddings.npy...')
    embeddings = np.load(emb_file)

    print(f'  {len(chunks_meta)} chunk, embeddings shape: {embeddings.shape}')

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client     = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        'literature', metadata={'hnsw:space': 'cosine'}
    )

    BATCH = 100
    for i in range(0, len(chunks_meta), BATCH):
        batch = chunks_meta[i:i+BATCH]
        emb   = embeddings[i:i+BATCH]
        collection.add(
            ids=       [c['id'] for c in batch],
            documents= [c['text'] for c in batch],
            embeddings=emb.tolist(),
            metadatas= [{'source': c['source'],
                         'chunk_index': c['chunk_index'],
                         'total_chunks': c['total_chunks']} for c in batch],
        )
        print(f'  Batch {i//BATCH + 1} salvato')

    print(f'\n✅ ChromaDB pronto con {collection.count()} chunk!')
    print(f'   Ora puoi lanciare: python chatbot2.py')

if __name__ == '__main__':
    build()
