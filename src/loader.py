"""Chargement des documents texte et repérage de leurs sections.
Lit les fichiers texte, nettoie les espaces et les découpe en introductions, articles et sections"""

import re
from dataclasses import dataclass
from pathlib import Path

SECTION_RE = re.compile(r"^(Article\s+\d+|Section\s+\d+\.\d+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class DocumentSection:
    """Un texte nettoyé rattaché à un document et à une section."""

    document: str
    section: str
    text: str


def clean_text(text: str) -> str:
    """Normalise les espaces sans supprimer la structure des paragraphes."""
    lignes = [re.sub(r"[ \t]+", " ", ligne).strip() for ligne in text.splitlines()]
    paragraphes = "\n".join(ligne for ligne in lignes if ligne)
    return re.sub(r"\n{2,}", "\n", paragraphes).strip()


def load_documents(data_dir: Path) -> list[DocumentSection]:
    """Charge les fichiers .txt triés et conserve les titres de section."""
    fichiers = sorted(data_dir.glob("*.txt"))
    if not fichiers:
        raise FileNotFoundError(f"Aucun fichier .txt trouvé dans {data_dir}")

    sections: list[DocumentSection] = []
    for chemin in fichiers:
        texte = clean_text(chemin.read_text(encoding="utf-8"))
        titre_section = "Introduction"
        lignes_section: list[str] = []

        def ajouter_section() -> None:
            contenu = clean_text("\n".join(lignes_section))
            if contenu:
                sections.append(
                    DocumentSection(chemin.name, titre_section, contenu)
                )

        for ligne in texte.splitlines():
            if SECTION_RE.match(ligne):
                ajouter_section()
                titre_section = ligne
                lignes_section = [ligne]
            else:
                lignes_section.append(ligne)
        ajouter_section()
    return sections
