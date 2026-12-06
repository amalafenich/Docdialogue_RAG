"""Modèle de langage (LLM) : rédige la réponse à partir des passages trouvés.

On utilise Ollama, qui fait tourner un modèle sur l'ordinateur (gratuit, sans Internet).
Le modèle reçoit : des consignes (SYSTEM_PROMPT), les passages (contexte) et la question.
"""
import ollama

# Modèle utilisé (à télécharger avec `ollama pull qwen2.5:3b`). Un modèle plus gros (7b) répond mieux mais demande plus de mémoire.
MODEL = "qwen2.5:3b"
NUM_CTX = 8192          # doit contenir FULL_DOC_LIMIT (environ 4 caractères par token) + la réponse
HISTORY_TURNS = 2       # échanges précédents gardés pour les questions de suivi (« et le deuxième ? »)

# Consignes données au modèle avant chaque question. Elles l'obligent à :
# rester fidèle au document, ne pas mélanger les lignes d'un tableau, donner toutes les
# réponses d'une liste, recopier exactement les noms et les liens, et avouer quand l'information manque.
SYSTEM_PROMPT = (
    "Tu réponds à des questions sur des documents, uniquement à partir du contexte fourni. "
    "Lis tout le contexte avant de répondre. "
    "Dans un tableau, chaque ligne est indépendante : ne mélange jamais les valeurs de deux lignes. "
    "Si on demande une liste, donne TOUS les éléments, sans en résumer ni en sauter. "
    "Recopie les noms et les adresses web exactement. "
    "Si l'information est absente, dis : « Je ne trouve pas cette information dans le document. » "
    "Réponds dans la langue de la question."
)


FRENCH_HINTS = {"quel", "quels", "quelle", "quelles", "est", "sont", "les", "des", "que", "qui", "comment", "pourquoi",
                "donne", "liste", "résume", "explique", "dans", "avec", "pour", "une", "quoi", "où", "combien"}


def _language_hint(question):
    """Un petit modèle répond souvent dans la langue du document, pas celle de la question : on le rappelle à l'ordre."""
    tokens = set(question.lower().replace("'", " ").replace("?", " ").split())
    return "Réponds en français." if tokens & FRENCH_HINTS else "Answer in the language of the question."


def _messages(question, passages, history=None):
    """Construit la conversation envoyée au modèle :
      1. les consignes (rôle « system »)  2. les derniers échanges (« history »)  3. contexte + question.
    """
    # Le contexte = les passages séparés par une ligne vide, chacun précédé de [document, page n]
    # pour que le modèle puisse citer ses sources.
    context = "\n\n".join(
        f"[{p['source'] + ', ' if p.get('source') else ''}page {p['page']}] {p['text']}" for p in passages)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Les derniers échanges sont rejoués pour comprendre une question de suivi comme « et le deuxième ? ».
    for m in (history or [])[-2 * HISTORY_TURNS:]:
        messages.append({"role": m["role"], "content": m["content"]})
    # Dernier message : le contexte, puis la question.
    messages.append({"role": "user", "content": f"Contexte :\n{context}\n\nQuestion : {question}\n{_language_hint(question)}"})
    return messages


def answer(question, passages, history=None):
    """Retourne la réponse complète (texte).
    temperature=0 : le modèle répond toujours de la même façon (pas de hasard).
    num_ctx : taille de la « mémoire de lecture » du modèle, en tokens (voir NUM_CTX).
    """
    response = ollama.chat(model=MODEL, messages=_messages(question, passages, history),
                           options={"temperature": 0, "num_ctx": NUM_CTX})
    return response["message"]["content"]


def answer_stream(question, passages, history=None):
    """Même chose, mais la réponse arrive MORCEAU PAR MORCEAU (générateur) : l'application l'affiche au fur et à mesure."""
    # renvoie la réponse morceau par morceau (affichage progressif dans Streamlit)
    for part in ollama.chat(model=MODEL, messages=_messages(question, passages, history),
                            options={"temperature": 0, "num_ctx": NUM_CTX}, stream=True):
        yield part["message"]["content"]
