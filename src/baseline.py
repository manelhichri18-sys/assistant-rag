"""Réponse LLM seule, sans recherche dans le corpus."""

from src.generator import call_llm


def answer_without_rag(question: str) -> str:
    """Répond à la question sans fournir de document au modèle."""
    return call_llm(
        "Tu es un assistant pour les étudiants. Réponds en français, simplement. "
        "Tu n'as pas accès aux documents de l'université : signale clairement "
        "quand tu ne connais pas une information au lieu de l'inventer.",
        question,
    )
