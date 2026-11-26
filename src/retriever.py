"""Recherche vectorielle FAISS avec similarité cosinus."""

from dataclasses import dataclass

import faiss
import numpy as np

from src.chunker import Chunk
from src.config import TOP_K
from src.embedder import Embedder


@dataclass(frozen=True)
class SearchHit:
    """Résultat de recherche avec score cosinus et texte source."""

    chunk: Chunk
    score: float


class Retriever:
    """Index FAISS IndexFlatIP de vecteurs normalisés."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or Embedder()
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[Chunk] = []

    def build(self, chunks: list[Chunk]) -> None:
        """Vectorise les morceaux et construit l'index en mémoire."""
        if not chunks:
            raise ValueError("Impossible de créer un index sans chunk.")
        vecteurs = self.embedder.embed_texts([chunk.text for chunk in chunks])
        if vecteurs.ndim != 2 or vecteurs.shape[0] != len(chunks):
            raise ValueError("L'embedder a retourné une matrice de taille invalide.")
        faiss.normalize_L2(vecteurs)
        self.index = faiss.IndexFlatIP(vecteurs.shape[1])
        self.index.add(vecteurs)
        self.chunks = list(chunks)

    def search(self, question: str, k: int = TOP_K) -> list[SearchHit]:
        """Retourne les k chunks les plus proches et leurs scores cosinus."""
        if self.index is None or not self.chunks:
            raise ValueError("L'index est vide : appelez build() avant search().")
        if k <= 0:
            raise ValueError("k doit être supérieur à zéro.")
        vecteur_question = self.embedder.embed_texts([question])
        faiss.normalize_L2(vecteur_question)
        scores, indices = self.index.search(
            vecteur_question, min(k, len(self.chunks))
        )
        return [
            SearchHit(self.chunks[int(indice)], float(score))
            for score, indice in zip(scores[0], indices[0])
            if indice >= 0
        ]
