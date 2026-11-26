"""Création d'embeddings multilingues sur processeur."""

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def _charger_modele() -> SentenceTransformer:
    """Charge une seule fois le modèle léger d'embeddings."""
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


class Embedder:
    """Encode textes et questions avec le même modèle."""

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Retourne une matrice float32, une ligne par texte."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vecteurs = _charger_modele().encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        return np.asarray(vecteurs, dtype=np.float32)
