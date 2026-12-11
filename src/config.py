"""Central configuration. Values can be overridden with environment variables (.env)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# ---- Data -----------------------------------------------------------------
RAW_GDPR = ROOT / "data" / "raw" / "gdpr_32016R0679.xhtml"
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"
CHROMA_DIR = ROOT / "data" / "chroma"
CHROMA_COLLECTION = "gdpr"

# ---- Chunking ---------------------------------------------------------------
MAX_CHUNK_WORDS = int(os.getenv("MAX_CHUNK_WORDS", 220))

# ---- Retrieval models (open-source, run locally on CPU) --------------------
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
CANDIDATES_PER_RETRIEVER = 20  # top-n from BM25 and from dense before fusion
RRF_K = 60                      # reciprocal-rank-fusion constant (Cormack et al., 2009)
TOP_K = 5                       # passages sent to the LLM

# ---- Generator (commercial API) --------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_JUDGE_MODEL = os.getenv("GEMINI_JUDGE_MODEL", GEMINI_MODEL)

# List prices in USD per 1M tokens (paid tier) used only to compute cost per query.
# Source: https://ai.google.dev/gemini-api/docs/pricing  -- check and update before reporting.
PRICE_IN_PER_M = float(os.getenv("PRICE_IN_PER_M", 0.30))
PRICE_OUT_PER_M = float(os.getenv("PRICE_OUT_PER_M", 2.50))
