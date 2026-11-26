"""Assemblage des étapes de la chaîne RAG."""

from dataclasses import dataclass
from functools import lru_cache

from src.chunker import Chunk, split_sections
from src.config import CHUNK_SIZE, DATA_DIR, SCORE_MIN, TOP_K
from src.generator import REFUSAL, generate_answer
from src.loader import load_documents
from src.retriever import Retriever, SearchHit


@dataclass(frozen=True)
class RAGResponse:
    """Réponse générée et passages utilisés pour l'étayer."""

    answer: str
    sources: list[SearchHit]


def build_retriever(chunk_size: int = CHUNK_SIZE) -> Retriever:
    """Construit un index à partir des documents du dossier data/."""
    sections = load_documents(DATA_DIR)
    chunks: list[Chunk] = split_sections(sections, chunk_size=chunk_size)
    retriever = Retriever()
    retriever.build(chunks)
    return retriever


@lru_cache(maxsize=1)
def _default_retriever() -> Retriever:
    """Évite de recharger les documents et le modèle à chaque question."""
    return build_retriever()


def answer(
    question: str,
    k: int = TOP_K,
    retriever: Retriever | None = None,
) -> RAGResponse:
    """Recherche les passages utiles puis répond avec citations."""
    indexeur = retriever or _default_retriever()
    sources = indexeur.search(question, k=k)
    if not sources or sources[0].score < SCORE_MIN:
        return RAGResponse(REFUSAL, sources)
    return RAGResponse(generate_answer(question, sources), sources)
