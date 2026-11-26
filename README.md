# Assistant RAG pédagogique — 3LIG

Ce projet illustre une chaîne de recherche augmentée par génération (RAG)
écrite en Python, sans LangChain ni LlamaIndex. Les quatre documents de
`data/` sont fictifs : ils portent sur les inscriptions, les absences, les
examens, la bibliothèque et le stage.

## Installation

Prérequis : Python 3.10 à 3.12, pip et une clé d'accès à une API compatible
avec l'API OpenAI Chat Completions. Le modèle d'embeddings s'exécute sur CPU ;
son téléchargement est effectué au premier lancement. Les appels au LLM sont
effectués par API et ne nécessitent pas de modèle génératif local.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:OPENAI_API_KEY = "votre-cle-api"
```

La clé peut aussi être saisie masquée au premier appel interactif. Elle n'est
jamais enregistrée dans le code ou dans le notebook. `.env.example` documente
les variables disponibles ; le projet ne charge pas automatiquement un fichier
`.env`.

## Lancer l'assistant

Depuis la racine du projet :

```powershell
python -m src.app
```

Saisissez une question en français puis tapez `quitter` pour fermer. La réponse
est suivie du nom du document, de la section, d'un extrait et du score cosinus.
Quand le meilleur score est inférieur à `SCORE_MIN`, l'assistant renvoie le
message de refus prévu sans appeler le LLM.

Pour comparer les réponses d'un LLM seul et du RAG (cinq questions, donc des
appels API), lancez :

```powershell
python evaluate.py
```

Pour comparer les valeurs `CHUNK_SIZE` 150, 400, 800 et `TOP_K` 1, 3, 5 sans
effectuer d'appels de génération :

```powershell
python evaluate.py --sweep
```

La vérification du tableau repose sur des mots-clés et la présence du document
et de la section attendus dans le top-k. C'est un indicateur pédagogique, pas
un évaluateur sémantique complet.

## Notebook

Ouvrez `notebook_rag.ipynb` depuis la racine du projet après l'installation.
La cellule d'installation indique la commande à exécuter une seule fois.
Renseignez `OPENAI_API_KEY` dans l'environnement avant de lancer les cellules ;
la génération est ignorée proprement si aucune clé n'est disponible. Le
téléchargement initial du modèle dépend de la connexion Internet.

## Utiliser Gemini

Dans PowerShell, configurez temporairement Gemini avant de lancer l'application :

```powershell
$env:GEMINI_API_KEY = "votre-cle-gemini"
python -m src.app
```

Vous pouvez utiliser `GOOGLE_API_KEY` à la place de `GEMINI_API_KEY`.

## Architecture

```text
data/                 Corpus fictif et information de licence
src/config.py         Taille des chunks, top-k, seuil et modèles
src/loader.py         Nettoyage et repérage des sections
src/chunker.py        Découpage par mots avec chevauchement
src/embedder.py       Sentence Transformers sur CPU
src/retriever.py      Index FAISS IndexFlatIP et score cosinus
src/generator.py      Appel HTTP au fournisseur LLM configurable
src/rag.py            Orchestration recherche puis génération
src/baseline.py       Réponse sans contexte documentaire
src/app.py            Interface interactive en ligne de commande
evaluate.py           Évaluation et balayage de paramètres
notebook_rag.ipynb    Parcours pédagogique pas à pas
```

La chaîne suit explicitement ces étapes : charger et nettoyer les fichiers,
conserver les sections, découper, vectoriser, rechercher, puis générer une
réponse citée. `src/generator.py` regroupe l'appel fournisseur dans
`call_llm()` ; les API compatibles Chat Completions peuvent utiliser
`OPENAI_BASE_URL` et `LLM_MODEL`.

Pour lancer les tests locaux sans réseau ni clé :

```powershell
python -m unittest discover -s tests -v
```

## Corpus et licences

Tous les textes, chiffres, dates et coordonnées du corpus sont fictifs ; ils
ne décrivent aucun établissement réel. Ils ne contiennent volontairement pas
d'informations sur les bourses, le logement universitaire ou le transport.
Les documents et leur licence sont détaillés dans [data/SOURCES.md](data/SOURCES.md).
