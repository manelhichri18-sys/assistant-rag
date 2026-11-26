"""Découpage des sections en morceaux de taille maîtrisée. Centralise les paramètres de
recherche, les modèles, les fournisseurs et les chemins du projet"""

from dataclasses import dataclass

from src.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.loader import DocumentSection


@dataclass(frozen=True)
class Chunk:
    """Morceau de texte et métadonnées nécessaires aux citations."""

    document: str
    section: str
    chunk_number: int
    text: str


def split_sections(
    sections: list[DocumentSection],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """Découpe chaque section par mots, avec un chevauchement contrôlé."""
    if chunk_size <= 0:
        raise ValueError("chunk_size doit être supérieur à zéro.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap doit être positif et inférieur à chunk_size.")

    chunks: list[Chunk] = []
    pas = chunk_size - chunk_overlap
    for section in sections:
        mots = section.text.split()
        for debut in range(0, len(mots), pas):
            morceaux = mots[debut : debut + chunk_size]
            if not morceaux:
                continue
            chunks.append(
                Chunk(
                    document=section.document,
                    section=section.section,
                    chunk_number=len(chunks) + 1,
                    text=" ".join(morceaux),
                )
            )
            if debut + chunk_size >= len(mots):
                break
    return chunks
