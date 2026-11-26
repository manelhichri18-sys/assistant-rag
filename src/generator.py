"""Génération de réponses via une API compatible avec OpenAI Chat Completions.
Gère la clé API, prépare les requêtes HTTP Chat Completions, interprète les
erreurs et construit le prompt RAG avec
citations."""

import getpass
import json
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from src.config import (
    GEMINI_BASE_URL,
    GEMINI_MODEL,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_TEMPERATURE,
)
from src.retriever import SearchHit

REFUSAL = "Je ne sais pas : cette information n'est pas dans les documents disponibles."


def _api_key() -> str:
    """Lit la clé dans l'environnement ou la demande sans l'afficher."""
    base_url = os.getenv("OPENAI_BASE_URL", LLM_BASE_URL).rstrip("/")
    if "generativelanguage.googleapis.com" in base_url:
        cle = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    else:
        cle = os.getenv("OPENAI_API_KEY")
    if cle:
        return cle
    if not sys.stdin.isatty():
        raise RuntimeError(
            "Clé API absente : définissez GEMINI_API_KEY ou OPENAI_API_KEY."
        )
    cle = getpass.getpass("Clé API du fournisseur (saisie masquée) : ").strip()
    if not cle:
        raise RuntimeError("Aucune clé API fournie.")
    os.environ["OPENAI_API_KEY"] = cle
    return cle


def call_llm(system_prompt: str, user_prompt: str) -> str:
    """Appelle le fournisseur configuré ; modifier cette fonction pour en changer."""
    cle_gemini = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        base_url = base_url.rstrip("/")
    elif cle_gemini:
        base_url = GEMINI_BASE_URL
    else:
        base_url = LLM_BASE_URL
    modele = os.getenv("LLM_MODEL")
    if not modele:
        modele = GEMINI_MODEL if cle_gemini and base_url == GEMINI_BASE_URL else LLM_MODEL
    payload = json.dumps(
        {
            "model": modele,
            "temperature": LLM_TEMPERATURE,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")
    requete = Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {_api_key()}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(requete, timeout=60) as reponse:
            resultat = json.loads(reponse.read().decode("utf-8"))
    except HTTPError as erreur:
        corps_erreur = erreur.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(corps_erreur).get("error", {}).get("message", "")
        except (json.JSONDecodeError, AttributeError):
            detail = ""
        suffixe = f" : {detail}" if detail else ""
        raise RuntimeError(
            f"Erreur API LLM (HTTP {erreur.code}){suffixe}"
        ) from erreur
    except (URLError, TimeoutError) as erreur:
        raise RuntimeError(f"Connexion au fournisseur LLM impossible : {erreur}") from erreur

    try:
        contenu = resultat["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as erreur:
        raise RuntimeError("La réponse de l'API LLM a un format inattendu.") from erreur
    if not isinstance(contenu, str) or not contenu.strip():
        raise RuntimeError("Le fournisseur LLM a retourné une réponse vide.")
    return contenu.strip()


def generate_answer(question: str, hits: list[SearchHit]) -> str:
    """Répond uniquement à partir des passages retrouvés et cite ses sources."""
    passages = "\n\n".join(
        f"[{numero}] Document : {hit.chunk.document} | "
        f"Section : {hit.chunk.section}\n{hit.chunk.text}"
        for numero, hit in enumerate(hits, start=1)
    )
    system_prompt = (
        "Tu es un assistant destiné à un nouvel étudiant universitaire. "
        "Réponds en français, avec un ton simple. Réponds UNIQUEMENT à partir "
        "des passages fournis et cite chaque information utilisée avec les "
        "références [1], [2], etc. N'ajoute aucun fait qui n'y figure pas. "
        f"Si la réponse est absente, réponds exactement avec cette phrase, "
        f"sans guillemets : {REFUSAL}"
    )
    user_prompt = f"Question : {question}\n\nPassages disponibles :\n{passages}"
    return call_llm(system_prompt, user_prompt)
