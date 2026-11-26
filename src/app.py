"""Interface en ligne de commande pour poser des questions au corpus."""

from src.rag import answer


def main() -> None:
    """Démarre une boucle interactive jusqu'à la commande quitter."""
    print("Assistant RAG de l'Université des Rives (documents fictifs)")
    print("Posez une question, ou tapez « quitter » pour terminer.\n")
    while True:
        try:
            question = input("Votre question : ").strip()
        except EOFError:
            print()
            break
        if question.lower() in {"quitter", "quit", "exit"}:
            break
        if not question:
            continue
        try:
            resultat = answer(question)
        except (RuntimeError, ValueError, FileNotFoundError) as erreur:
            print(f"Erreur : {erreur}\n")
            continue
        print(f"\nRéponse : {resultat.answer}")
        if resultat.sources:
            print("Sources :")
            for hit in resultat.sources:
                extrait = hit.chunk.text[:280].replace("\n", " ")
                print(
                    f"- {hit.chunk.document} — {hit.chunk.section} "
                    f"(score {hit.score:.3f}) : « {extrait}… »"
                )
        print()


if __name__ == "__main__":
    main()
