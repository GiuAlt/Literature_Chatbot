# Literature Chatbot

A personalised chatbot that answers questions grounded in your own literature library, using Retrieval-Augmented Generation (RAG) with Ollama (local LLM runtime), Mistral (language model), ChromaDB and sentence-transformers.

Built with the help of [Claude](https://claude.ai) (Anthropic).

---

## How it works

```
PDFs → Kaggle (embedding) → chroma_db (local) → chatbot
```

1. PDFs are embedded on Kaggle (free GPU) using `sentence-transformers`
2. The resulting `chunks_meta.json` + `embeddings.npy` are downloaded
3. `build_db.py` builds a local ChromaDB from those files
4. `chatbot2.py` runs locally using Ollama + Mistral — no internet needed

---

## Setup (one time)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Install Ollama and download Mistral
Download Ollama from [ollama.com](https://ollama.com), then:
```bash
ollama pull mistral
```

### 3. Embed your PDFs on Kaggle
- Go to [kaggle.com](https://kaggle.com) → New Notebook
- Set accelerator to **GPU P100**
- Upload your PDFs via **+ Add data**
- Run the cells in `colab_ingest.ipynb` in order
- Download `chunks_meta.json` and `embeddings.npy` from the Output panel

### 4. Build the local database
Put `chunks_meta.json` and `embeddings.npy` in this folder, then:
```bash
python build_db.py
```

### 5. Start the chatbot
Make sure Ollama is running, then:
```bash
python chatbot2.py
```

---

## Adding more papers

1. Add new PDFs on Kaggle and re-run the notebook
2. Download the new `chunks_meta.json` and `embeddings.npy`
3. Rebuild the database:
```bash
rm -rf chroma_db/
python build_db.py
```

---

## Commands inside the chat
- `quit` — exit
- `reset` — clear conversation history
- `load <path>` — attach a CSV file for the next question

---

## File structure

```
Literature_Chatbot/
├── chatbot2.py          ← main chatbot (RAG + Ollama)
├── ingest2.py           ← local ingestion (requires enough RAM)
├── build_db.py          ← builds ChromaDB from Kaggle output files
├── data_formatter.py    ← formats experimental data for the prompt
├── config.py            ← settings (paths, chunk size, embedding model)
├── colab_ingest.ipynb   ← Kaggle/Colab notebook for embedding
├── requirements.txt
└── .gitignore
```
