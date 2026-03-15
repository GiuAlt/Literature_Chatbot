# Literature & AFM Data Chatbot

RAG-based chatbot that answers questions grounded in **your own paper library**
and can interpret your **AFM / rheology experimental data** in that context.

---

## Setup (one time)

```bash
# 1. Clone / copy this folder, then:
pip install -r requirements.txt

# 2. Set your Anthropic API key
export ANTHROPIC_API_KEY="sk-ant-..."

# 3. Drop your PDFs into the papers/ folder
mkdir papers
cp ~/Zotero/storage/**/*.pdf papers/   # or drag-and-drop manually

# 4. Ingest all papers (this runs locally, embeds everything into chroma_db/)
python ingest.py
```

The ingest step is **incremental** — re-run it whenever you add new papers.
It skips chunks already in the database.

---

## Usage

### Interactive CLI
```bash
python chatbot.py
```

Commands inside the chat:
- Just type your question and press Enter
- `load path/to/data.csv` — attach a CSV for the next question
- `reset` — clear conversation history
- `quit` — exit

### Programmatic (from your existing pipeline)

```python
from chatbot import ask, LitChat
import pandas as pd

# Single question
response = ask("What E modulus values are typical for MCF-7 cells under AFM indentation?")
print(response)

# With your AFM data attached
df = pd.read_csv("afm_results.csv")
response = ask(
    query="How do these E modulus values compare to literature? "
          "What does the contact time suggest about viscoelastic recovery?",
    data=df,
    experiment_type="afm_compression",
    data_label="CytD-treated vs untreated HeLa",
    verbose=True,
)
print(response)

# Multi-turn conversation
chat = LitChat()
chat.ask("Summarise what my library says about power-law rheology in cancer cells.")
chat.ask("How does ROCK inhibition affect these parameters?")
chat.ask("Here are my results — does this fit the expected pattern?", data=df)
```

---

## Folder structure

```
lit_chatbot/
├── papers/          ← drop your PDFs here
├── afm_data/        ← optional: put your CSV exports here
├── chroma_db/       ← auto-created vector database (don't touch)
├── config.py        ← settings (chunk size, model, paths)
├── ingest.py        ← PDF → chunks → embeddings → ChromaDB
├── data_formatter.py← DataFrame/CSV → structured text summary
├── chatbot.py       ← RAG retrieval + Claude API
└── requirements.txt
```

---

## Adapting data_formatter.py to your pipeline

Open `data_formatter.py` and edit `_format_afm_compression()` to match
your actual column names. For example, if your JPK pipeline outputs:

```python
df.columns = ["sample_id", "youngs_modulus", "tau_recovery", "group"]
```

Just rename the columns referenced in the formatter, or add a rename step:

```python
df = df.rename(columns={"youngs_modulus": "E_modulus_Pa", "group": "condition"})
```

---

## Retrieval quality tips

- **More papers = better answers.** Even 50–100 papers dramatically improves coverage.
- If answers miss relevant context, increase `TOP_K_RESULTS` in `config.py` (try 8–10).
- The `allenai-specter` embedding model is trained on scientific abstracts and works
  well for biophysics queries. Switch to `all-MiniLM-L6-v2` if you need faster ingest.
- For very long papers (>50 pages), consider reducing `CHUNK_SIZE` to 600 for finer retrieval.

---

## Cost estimate (Claude API)

| Usage | Approx. cost |
|---|---|
| 1 question with 6 chunks retrieved | ~$0.003 |
| 50 questions/day | ~$0.15/day |
| Full thesis writing session (2h) | < $1 |

Embeddings are **free** — they run locally via sentence-transformers.
