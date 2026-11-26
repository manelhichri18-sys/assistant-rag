"""Paramètres centraux du projet RAG."""

from pathlib import Path

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
TOP_K = 3
SCORE_MIN = 0.25

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL = "gpt-4o-mini"
LLM_BASE_URL = "https://api.openai.com/v1"
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
LLM_TEMPERATURE = 0.1

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
