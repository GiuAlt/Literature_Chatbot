"""
config.py — Central settings. Edit paths and keys here before running anything.
"""


from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
PDF_DIR         = Path("/Users/giuliaam/Desktop/Newlife/ML_Project/Chatbot/PDFs")       # drop your PDFs here
CHROMA_DIR      = BASE_DIR / "chroma_db"       # vector DB lives here (auto-created)
DATA_DIR        = BASE_DIR / "afm_data"        # put your CSV exports here


# ── Chunking ───────────────────────────────────────────────────────────────────
CHUNK_SIZE        = 800    # characters per chunk — good balance for scientific text
CHUNK_OVERLAP     = 150    # overlap so sentences don't get cut across chunk boundaries
TOP_K_RESULTS     = 6      # how many chunks to retrieve per query

# ── Embedding model ────────────────────────────────────────────────────────────
# Runs locally, no API cost. Strong on scientific text.
#EMBEDDING_MODEL   = "allenai-specter"          # alt: "all-MiniLM-L6-v2" (lighter)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"