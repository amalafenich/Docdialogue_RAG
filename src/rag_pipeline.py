"""Pipeline complet : document -> index -> contexte -> réponse.

C'est le module à utiliser : il rassemble toutes les étapes.
    index = build_index(document)                         # indexer un document
    reply, mode, passages = ask(index, "Ma question ?")  # poser une question

Le « contexte » est l'ensemble des passages donnés au modèle. Deux stratégies :
  - document court  -> on envoie TOUT (« document entier ») : rien ne peut être oublié ;
  - document long   -> on envoie les meilleurs passages (« recherche hybride »).
"""
# Les fonctions de recherche et d'indexation sont ré-exportées ici : le notebook et l'application
# n'ont qu'un seul module à importer.
from . import llm, pdf_loader, retriever, vector_store
from .chunking import LINK_WORDS, TABLE_WORDS, link_blocks, table_blocks, words
from .retriever import _fit, full_document, hybrid_search
from .vector_store import build_index, drop_collection, drop_index, open_index, set_storage


def get_context(index, question, limit=None):
    """Choisit les passages à donner au modèle pour UN document. Retourne (mode, passages).
    limit : taille maximale du contexte en caractères (FULL_DOC_LIMIT par défaut).
    """
    limit = limit or retriever.FULL_DOC_LIMIT
    # Retourne (mode, passages à donner au LLM)
    # Cas 1 : le document tient dans la limite -> on l'envoie en entier.
    document = index["document"]
    everything = full_document(document)
    if sum(len(x["text"]) for x in everything) <= limit:
        return "document entier", everything

    # Cas 2 : document long -> on cherche les passages utiles.
    asked = set(words(question))
    extra = []
    # Si la question parle de tableaux ou de liens, on les ajoute TOUS (sinon la recherche risquerait d'en oublier).
    if asked & TABLE_WORDS:
        extra += table_blocks(document)
    if asked & LINK_WORDS:
        extra += link_blocks(document)
    # « not in extra » évite d'envoyer deux fois le même passage.
    passages = [p for p in hybrid_search(index, question) if p not in extra]
    # _fit coupe l'ensemble pour respecter la limite de taille.
    return "recherche hybride", _fit(extra + passages, limit)


def get_context_many(indexes, question, limit=None):
    """Comme get_context, pour PLUSIEURS documents : indexes = {nom du document: index}.
    Chaque passage reçoit une clé « source » (nom du document) pour pouvoir citer l'origine.
    """
    limit = limit or retriever.FULL_DOC_LIMIT
    # plusieurs documents : indexes = {nom: index}. Chaque passage reçoit sa "source".
    # Cas simple : un seul document.
    if len(indexes) == 1:
        name, index = next(iter(indexes.items()))
        mode, passages = get_context(index, question, limit)
        return mode, [{**p, "source": name} for p in passages]

    # Plusieurs documents : s'ils tiennent ensemble dans la limite, on envoie tout.
    whole = {n: full_document(i["document"]) for n, i in indexes.items()}
    if sum(len(x["text"]) for blocks in whole.values() for x in blocks) <= limit:
        return "documents entiers", [{**x, "source": n} for n, blocks in whole.items() for x in blocks]

    # recherche dans chaque document, puis on alterne les meilleurs passages de chacun
    # Sinon : les meilleurs passages de chaque document...
    ranked = {n: get_context(i, question, limit)[1] for n, i in indexes.items()}
    # ...entrelacés (1er du doc A, 1er du doc B, 2e du doc A...) pour que chaque document soit représenté.
    merged = []
    for rank in range(max(len(r) for r in ranked.values())):
        merged += [{**r[rank], "source": n} for n, r in ranked.items() if rank < len(r)]
    return "recherche hybride", _fit(merged, limit)


def ask(index_or_indexes, question, history=None, limit=None):
    """Une question -> (réponse, mode, passages). Accepte un index ou {nom: index}."""
    limit = limit or retriever.FULL_DOC_LIMIT
    # Accepte un index seul, ou un dictionnaire {nom: index} pour plusieurs documents.
    indexes = index_or_indexes if isinstance(index_or_indexes, dict) and "collection" not in index_or_indexes \
        else {"document": index_or_indexes}
    # 1) choisir le contexte  2) demander la réponse au modèle.
    mode, passages = get_context_many(indexes, question, limit)
    return llm.answer(question, passages, history), mode, passages
