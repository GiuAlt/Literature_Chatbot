"""
chatbot.py — RAG pipeline con Ollama (locale, gratis).

Questa versione ha print() educativi ad ogni step per capire cosa sta succedendo.
Quando hai capito il flusso, puoi toglierli o metterli sotto un flag verbose=False.

Installazione:
    1. Scarica Ollama da https://ollama.com
    2. In terminale: ollama pull mistral
    3. pip install ollama chromadb sentence-transformers pymupdf pandas tqdm

Uso:
    python chatbot.py
"""

import ollama
import chromadb
from chromadb.utils import embedding_functions

from config import CHROMA_DIR, TOP_K_RESULTS, EMBEDDING_MODEL
from data_formatter import format_experiment


# ─────────────────────────────────────────────────────────────────────────────
# PASSO 0 — Quale modello Ollama usare
# ─────────────────────────────────────────────────────────────────────────────
# "mistral"   → migliore per testo scientifico, ~4GB RAM
# "llama3.2"  → più leggero, ~2GB RAM
# "llama3.1"  → buon compromesso
OLLAMA_MODEL = "mistral"


# ─────────────────────────────────────────────────────────────────────────────
# PASSO 1 — Connessione al database vettoriale
# ─────────────────────────────────────────────────────────────────────────────
# ChromaDB è il posto dove hai salvato i tuoi paper sotto forma di vettori numerici.
# Ogni chunk di testo è stato convertito in un array di ~768 numeri (l'embedding)
# che rappresenta il suo "significato" in uno spazio matematico.

def _get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
    return client.get_collection(name="literature", embedding_function=ef)


# ─────────────────────────────────────────────────────────────────────────────
# PASSO 2 — Retrieval: trovare i chunk più rilevanti
# ─────────────────────────────────────────────────────────────────────────────
# Quando fai una domanda, la domanda stessa viene convertita in un vettore.
# ChromaDB trova i chunk il cui vettore è più "vicino" al vettore della domanda.
# Questa "vicinanza" si chiama similarità coseno (distanza tra 0 e 1, più bassa = più simile).

def retrieve(query: str, top_k: int = TOP_K_RESULTS) -> list[dict]:
    print("\n" + "═"*60)
    print("📡 STEP 1 — RETRIEVAL")
    print("═"*60)
    print(f"  La tua domanda:\n  '{query}'")
    print(f"\n  Sto cercando i {top_k} chunk più simili nel database...")

    collection = _get_collection()
    print(f"  (Il database contiene {collection.count()} chunk totali)")

    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "text":     doc,
            "source":   meta.get("source", "unknown"),
            "distance": dist,
        })

    print(f"\n  ✅ Trovati {len(chunks)} chunk:")
    for i, c in enumerate(chunks):
        relevance = "🟢 molto rilevante" if c["distance"] < 0.3 else \
                    "🟡 abbastanza rilevante" if c["distance"] < 0.5 else \
                    "🔴 poco rilevante"
        print(f"  [{i+1}] {c['source']}")
        print(f"       distanza coseno: {c['distance']:.3f}  {relevance}")
        print(f"       anteprima: {c['text'][:120].strip()}...")

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# PASSO 3 — Costruzione del prompt
# ─────────────────────────────────────────────────────────────────────────────
# Questo è il punto cruciale del RAG: non mandi solo la domanda al modello,
# ma gli dai anche il contesto recuperato dal database.
# Il modello NON sa niente di questi paper — li "legge" solo adesso, nel prompt.

SYSTEM_PROMPT = """You are a specialist assistant in cell biophysics, mechanobiology, and rheology.
You have access to the user's curated literature library (provided as context chunks below).
Your job is to answer questions and interpret experimental data strictly grounded in that literature.

Rules:
- Cite the source paper when making a claim (e.g. "According to [Smith2020.pdf]...").
- If the retrieved context doesn't contain enough information, say so explicitly.
- When interpreting data, compare values to literature ranges and discuss biological meaning.
- Never fabricate statistics, paper titles, or author names.
- Be mechanistically precise.
"""

def build_prompt(query: str, chunks: list[dict], data_summary: str | None) -> str:
    context_block = "\n\n---\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in chunks
    )

    data_block = ""
    if data_summary:
        data_block = f"\n## Your Experimental Data\n{data_summary}\n"

    prompt = f"""## Retrieved Literature Context
{context_block}
{data_block}
## Question
{query}"""

    print("\n" + "═"*60)
    print("📝 STEP 2 — COSTRUZIONE DEL PROMPT")
    print("═"*60)
    print(f"  Il prompt finale che mando al modello è composto da:")
    print(f"  • System prompt:        {len(SYSTEM_PROMPT)} caratteri  (istruzioni sul comportamento)")
    print(f"  • Contesto letteratura: {len(context_block)} caratteri  (i chunk recuperati)")
    if data_summary:
        print(f"  • Dati sperimentali:    {len(data_summary)} caratteri")
    print(f"  • Domanda:              {len(query)} caratteri")
    print(f"  • TOTALE:               {len(SYSTEM_PROMPT) + len(prompt)} caratteri")
    print(f"\n  💡 Nota: il modello vede SOLO questo. Non ha memoria di altre conversazioni.")

    return prompt


# ─────────────────────────────────────────────────────────────────────────────
# PASSO 4 — Chiamata al modello locale (Ollama)
# ─────────────────────────────────────────────────────────────────────────────
# Ollama fa girare il modello LLM direttamente sul tuo Mac (via Metal/GPU).
# Non esce nessun dato da internet.

def call_llm(prompt: str) -> str:
    print("\n" + "═"*60)
    print(f"🤖 STEP 3 — GENERAZIONE  (modello: {OLLAMA_MODEL})")
    print("═"*60)
    print(f"  Sto chiamando Ollama in locale... (può volerci qualche secondo)\n")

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
# Funzione principale
# ─────────────────────────────────────────────────────────────────────────────

def ask(
    query: str,
    data=None,
    experiment_type: str = "afm_compression",
    data_label: str = "",
    top_k: int = TOP_K_RESULTS,
) -> str:

    chunks = retrieve(query, top_k=top_k)

    data_summary = None
    if data is not None:
        data_summary = format_experiment(data, experiment_type=experiment_type, label=data_label)
        print(f"\n📊 Dati sperimentali allegati:\n{data_summary}")

    prompt = build_prompt(query, chunks, data_summary)
    answer = call_llm(prompt)
    return answer


# ─────────────────────────────────────────────────────────────────────────────
# Conversazione multi-turno
# ─────────────────────────────────────────────────────────────────────────────
# Ogni turno ri-fa il retrieval con la nuova domanda.
# La storia della conversazione viene passata al modello per mantenere il contesto.

class LitChat:
    def __init__(self):
        self.history = []
        print(f"💬 Nuova sessione di chat avviata con {OLLAMA_MODEL}")

    def ask(self, query: str, data=None, experiment_type="afm_compression", data_label="") -> str:
        chunks = retrieve(query)

        data_summary = None
        if data is not None:
            data_summary = format_experiment(data, experiment_type, data_label)

        prompt = build_prompt(query, chunks, data_summary)

        self.history.append({"role": "user", "content": prompt})

        print("\n" + "═"*60)
        print(f"🤖 STEP 3 — GENERAZIONE  (modello: {OLLAMA_MODEL})")
        print("═"*60)
        print(f"  Turni in memoria: {len(self.history)}")
        print(f"  Il modello vede l'intera conversazione precedente + la nuova domanda.\n")

        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + self.history,
        )

        answer = response["message"]["content"]
        self.history.append({"role": "assistant", "content": answer})
        return answer

    def reset(self):
        self.history = []
        print("🗑️  Storia della conversazione cancellata.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI interattiva
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Literature & AFM Chatbot  —  powered by Ollama (locale)")
    print("=" * 60)
    print("  Comandi:")
    print("    'quit'        → esci")
    print("    'reset'       → cancella la storia della conversazione")
    print("    'load <path>' → allega un CSV alla prossima domanda")
    print("=" * 60)

    # Controlla che Ollama sia raggiungibile
    try:
        ollama.list()
        print(f"\n✅ Ollama è attivo. Modello: {OLLAMA_MODEL}")
    except Exception:
        print("\n❌ Ollama non risponde.")
        print("   Assicurati di averlo avviato (apri l'app Ollama o lancia 'ollama serve')")
        print(f"   E di aver scaricato il modello: ollama pull {OLLAMA_MODEL}")
        exit(1)

    chat = LitChat()
    pending_data = None

    while True:
        user_input = input("\n🔬 Tu: ").strip()

        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("Ciao!")
            break
        if user_input.lower() == "reset":
            chat.reset()
            continue
        if user_input.lower().startswith("load "):
            pending_data = user_input[5:].strip()
            print(f"📊 File staged: {pending_data}")
            continue

        try:
            answer = chat.ask(query=user_input, data=pending_data)
            pending_data = None
            print(f"\n{'═'*60}")
            print("💡 RISPOSTA")
            print('═'*60)
            print(answer)
        except Exception as e:
            print(f"❌ Errore: {e}")
