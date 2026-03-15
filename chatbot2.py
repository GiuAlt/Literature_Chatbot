"""
chatbot.py — RAG pipeline con Ollama (locale, gratis).
Versione aggiornata: usa SentenceTransformer direttamente per il retrieval,
coerente con il nuovo ingest.py a due fasi.
"""

import ollama
import chromadb
from sentence_transformers import SentenceTransformer

from config import CHROMA_DIR, TOP_K_RESULTS, EMBEDDING_MODEL
from data_formatter import format_experiment

OLLAMA_MODEL = "mistral"

# Modello caricato una volta sola alla prima query
_embed_model = None

def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        print(f"  Caricando modello embedding {EMBEDDING_MODEL}...")
        _embed_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embed_model


def _get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    # Nessuna embedding function — usiamo vettori precomputati
    return client.get_collection(name="literature")


# ─────────────────────────────────────────────────────────────────────────────
# RETRIEVAL
# ─────────────────────────────────────────────────────────────────────────────

def retrieve(query: str, top_k: int = TOP_K_RESULTS) -> list[dict]:
    print("\n" + "═"*60)
    print("📡 STEP 1 — RETRIEVAL")
    print("═"*60)
    print(f"  La tua domanda: '{query}'")

    # Converti la domanda in vettore
    model = _get_embed_model()
    query_vector = model.encode([query], convert_to_numpy=True)[0].tolist()

    collection = _get_collection()
    print(f"  Cerco nei {collection.count()} chunk del database...")

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({"text": doc, "source": meta.get("source", "?"), "distance": dist})

    print(f"\n  ✅ Chunk recuperati:")
    for i, c in enumerate(chunks):
        relevance = "🟢 molto rilevante" if c["distance"] < 0.3 else \
                    "🟡 abbastanza" if c["distance"] < 0.5 else "🔴 poco rilevante"
        print(f"  [{i+1}] {c['source']}  dist={c['distance']:.3f}  {relevance}")
        print(f"       {c['text'][:100].strip()}...")

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a specialist assistant in cell biophysics, mechanobiology, and rheology.
You have access to the user's curated literature library (provided as context chunks below).
Answer questions grounded strictly in that literature.

Rules:
- Cite the source paper when making a claim (e.g. "According to [Smith2020.pdf]...").
- If the context doesn't contain enough information, say so explicitly.
- When interpreting data, compare to literature ranges and discuss biological meaning.
- Never fabricate statistics, paper titles, or author names.
- Be mechanistically precise.
"""

def build_prompt(query: str, chunks: list[dict], data_summary: str | None) -> str:
    context_block = "\n\n---\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in chunks
    )
    data_block = f"\n## Your Experimental Data\n{data_summary}\n" if data_summary else ""

    prompt = f"## Retrieved Literature Context\n{context_block}\n{data_block}\n## Question\n{query}"

    print("\n" + "═"*60)
    print("📝 STEP 2 — PROMPT")
    print("═"*60)
    print(f"  Contesto letteratura: {len(context_block)} caratteri")
    if data_summary:
        print(f"  Dati sperimentali:    {len(data_summary)} caratteri")
    print(f"  💡 Il modello vede SOLO questo — nessuna memoria di sessioni precedenti.")
    return prompt


# ─────────────────────────────────────────────────────────────────────────────
# GENERAZIONE
# ─────────────────────────────────────────────────────────────────────────────

def call_llm(prompt: str) -> str:
    print("\n" + "═"*60)
    print(f"🤖 STEP 3 — GENERAZIONE  (modello: {OLLAMA_MODEL})")
    print("═"*60)
    print("  Chiamando Ollama in locale...\n")

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ]
    )
    answer = response["message"]["content"]
    print(f"  ✅ Risposta generata ({len(answer)} caratteri)")
    return answer


# ─────────────────────────────────────────────────────────────────────────────
# API pubblica
# ─────────────────────────────────────────────────────────────────────────────

def ask(query: str, data=None, experiment_type="afm_compression",
        data_label="", top_k=TOP_K_RESULTS) -> str:
    chunks = retrieve(query, top_k)
    data_summary = format_experiment(data, experiment_type, data_label) if data is not None else None
    prompt = build_prompt(query, chunks, data_summary)
    return call_llm(prompt)


class LitChat:
    def __init__(self):
        self.history = []
        print(f"💬 Nuova sessione avviata con {OLLAMA_MODEL}")

    def ask(self, query: str, data=None, experiment_type="afm_compression", data_label="") -> str:
        chunks = retrieve(query)
        data_summary = format_experiment(data, experiment_type, data_label) if data is not None else None
        prompt = build_prompt(query, chunks, data_summary)
        self.history.append({"role": "user", "content": prompt})

        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + self.history,
        )
        answer = response["message"]["content"]
        self.history.append({"role": "assistant", "content": answer})
        return answer

    def reset(self):
        self.history = []
        print("🗑️  Storia cancellata.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Literature & AFM Chatbot  —  Ollama locale")
    print("  'quit' → esci | 'reset' → nuova sessione | 'load <path>' → allega CSV")
    print("=" * 60)

    try:
        ollama.list()
        print(f"\n✅ Ollama attivo. Modello: {OLLAMA_MODEL}")
    except Exception:
        print(f"\n❌ Ollama non risponde. Avvialo e scarica il modello: ollama pull {OLLAMA_MODEL}")
        exit(1)

    chat = LitChat()
    pending_data = None

    while True:
        user_input = input("\n🔬 Tu: ").strip()
        if not user_input: continue
        if user_input.lower() == "quit": break
        if user_input.lower() == "reset": chat.reset(); continue
        if user_input.lower().startswith("load "):
            pending_data = user_input[5:].strip()
            print(f"📊 File staged: {pending_data}")
            continue

        try:
            answer = chat.ask(query=user_input, data=pending_data)
            pending_data = None
            print(f"\n{'═'*60}\n💡 RISPOSTA\n{'═'*60}\n{answer}")
        except Exception as e:
            print(f"❌ Errore: {e}")
