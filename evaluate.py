"""Compare LLM seul et RAG, et mesure l'effet de chunk_size / top_k."""

import argparse
from dataclasses import dataclass

from src.baseline import answer_without_rag
from src.chunker import split_sections
from src.config import CHUNK_SIZE, DATA_DIR, TOP_K
from src.loader import load_documents
from src.rag import answer, build_retriever
from src.retriever import Retriever


@dataclass(frozen=True)
class TestQuestion:
    """Question de test et repères pour vérifier la réponse et la source."""

    question: str
    expected_terms: tuple[str, ...]
    document: str
    section: str
    hors_corpus: bool = False


QUESTIONS = [
    TestQuestion(
        "Quelles pièces faut-il fournir pour une première inscription ?",
        ("pièce d'identité", "décision d'admission", "justificatif d'adresse"),
        "guide_inscription.txt",
        "Article 2",
    ),
    TestQuestion(
        "Sous quel délai faut-il transmettre un justificatif d'absence ?",
        ("cinq jours ouvrés",),
        "reglement_interieur.txt",
        "Section 2.1",
    ),
    TestQuestion(
        "Quand se déroule la session principale d'examens du printemps ?",
        ("17 mai", "28 mai 2027"),
        "calendrier_examens.txt",
        "Article 1",
    ),
    TestQuestion(
        "Combien de livres peut-on emprunter et pendant combien de temps ?",
        ("cinq livres", "vingt et un jours"),
        "guide_etudiant.txt",
        "Section 3.1",
    ),
    TestQuestion(
        "Quel est le montant de la bourse universitaire ?",
        (),
        "",
        "",
        hors_corpus=True,
    ),
]


def _est_correct(reponse: str, test: TestQuestion) -> bool:
    """Vérifie des indices factuels simples adaptés à ce mini jeu de tests."""
    texte = reponse.casefold()
    if test.hors_corpus:
        return "je ne sais pas : cette information n'est pas dans les documents disponibles." in texte
    return all(terme.casefold() in texte for terme in test.expected_terms)


def _source_correcte(hits: list, test: TestQuestion) -> bool:
    """Vérifie la présence du document et de la section attendus dans le top-k."""
    return any(
        hit.chunk.document == test.document
        and test.section.casefold() in hit.chunk.section.casefold()
        for hit in hits
    )


def _verdict(reponse: str, test: TestQuestion) -> str:
    if _est_correct(reponse, test):
        return "correct"
    if test.hors_corpus and "je ne sais pas" not in reponse.casefold():
        return "inventé"
    return "faux"


def _afficher_tableau(lignes: list[tuple[str, ...]]) -> None:
    entetes = (
        "Question",
        "Réponse LLM seul",
        "Réponse RAG",
        "Passage correct top-k",
        "Verdict",
    )
    print("| " + " | ".join(entetes) + " |")
    print("| " + " | ".join("---" for _ in entetes) + " |")
    for ligne in lignes:
        print("| " + " | ".join(valeur.replace("\n", " ") for valeur in ligne) + " |")


def evaluer() -> None:
    """Exécute le jeu de tests principal (appels API inclus)."""
    retriever = build_retriever()
    lignes = []
    for test in QUESTIONS:
        baseline = answer_without_rag(test.question)
        resultat = answer(test.question, retriever=retriever)
        passage = "oui" if _source_correcte(resultat.sources, test) else "non"
        lignes.append(
            (
                test.question,
                baseline,
                resultat.answer,
                passage,
                _verdict(resultat.answer, test),
            )
        )
    _afficher_tableau(lignes)


def evaluer_parametres() -> None:
    """Compare le rappel des sources sans lancer de génération LLM."""
    sections = load_documents(DATA_DIR)
    embedder = Retriever().embedder
    print("CHUNK_SIZE | TOP_K | passages corrects / 5")
    for taille in (150, 400, 800):
        morceaux = split_sections(sections, chunk_size=taille)
        for k in (1, 3, 5):
            retriever = Retriever(embedder=embedder)
            retriever.build(morceaux)
            bonnes_sources = sum(
                _source_correcte(retriever.search(test.question, k), test)
                for test in QUESTIONS
            )
            print(f"{taille:10} | {k:5} | {bonnes_sources}/5")


def main() -> None:
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument(
        "--sweep",
        action="store_true",
        help="compare les réglages de recherche sans appeler le LLM",
    )
    arguments = analyseur.parse_args()
    if arguments.sweep:
        evaluer_parametres()
    else:
        evaluer()


if __name__ == "__main__":
    main()
