"""Recherche des passages utiles pour répondre à une question.

La recherche est « hybride » : elle combine deux méthodes complémentaires.
  - sémantique (embeddings) : trouve les passages de même SENS ;
  - mots-clés (BM25)        : trouve les MOTS EXACTS (noms, numéros, sigles comme « TON_IoT »).
Les deux classements sont ensuite fusionnés.
"""
import math
from collections import Counter

from . import chunking, embeddings
from .chunking import LINK_WORDS, TABLE_WORDS, link_blocks, table_blocks, words

# Nombre de passages gardés par la recherche hybride.
TOP_K = 8
# en caractères : au-delà, on passe en recherche hybride. Avec un modèle de 3B,
# un contexte long mélange les lignes des tableaux ; 6000 est un bon compromis.
# Avec qwen2.5:7b, on peut monter à 12000.
FULL_DOC_LIMIT = 6000


def keyword_ranking(question, index, k1=1.5, b=0.75):
    """Classe les passages par mots-clés (méthode BM25). Retourne les indices, du meilleur au moins bon.

    Un passage marque des points pour chaque mot de la question qu'il contient. Un mot RARE
    dans le document rapporte plus qu'un mot courant, et un passage très long est légèrement pénalisé.
    k1 et b sont les réglages classiques de BM25 (ne pas modifier sans raison).
    """
    # BM25 : les mots rares et présents dans le passage comptent plus
    # Statistiques calculées une seule fois à la création de l'index.
    stats = index["bm25"]
    counts, lengths, average = stats["counts"], stats["lengths"], stats["average"]
    scores = [0.0] * len(counts)
    # Chaque mot de la question compte une seule fois.
    for word in set(words(question)):
        # n = nombre de passages qui contiennent ce mot (si 0, ce mot n'aide pas).
        n = sum(word in d for d in counts)
        if not n:
            continue
        # idf : plus le mot est rare (n petit), plus il pèse lourd.
        idf = math.log(1 + (len(counts) - n + 0.5) / (n + 0.5))
        for i, d in enumerate(counts):
            if d[word]:
                # Longueur du passage par rapport à la moyenne.
                length = lengths[i] / average
                scores[i] += idf * d[word] * (k1 + 1) / (d[word] + k1 * (1 - b + b * length))
    # On ne garde que les passages ayant au moins un mot en commun avec la question, du plus au moins bon.
    return sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])


def hybrid_search(index, question, k=TOP_K):
    """Retourne les `k` meilleurs passages pour la question, en fusionnant deux classements.

    Fusion « Reciprocal Rank Fusion » : un passage placé au rang r dans un classement reçoit
    1 / (60 + r) points ; les points des deux classements s'additionnent. Un passage bien classé
    par LES DEUX méthodes passe donc devant.
    """
    chunks = index["chunks"]
    # La question devient un vecteur...
    vector = embeddings.embed_query(question).tolist()
    # ...et ChromaDB renvoie les 20 passages dont le vecteur est le plus proche.
    result = index["collection"].query(query_embeddings=[vector], n_results=min(20, len(chunks)))
    # Classement 1 : par le sens (indices des passages dans la liste `chunks`).
    semantic = [int(i) for i in result["ids"][0]]
    # Compteur de points par passage.
    fused = Counter()
    # Classement 2 : par mots-clés. Chaque classement distribue ses points selon le rang.
    for ranking in (semantic, keyword_ranking(question, index)[:20]):
        for rank, i in enumerate(ranking):
            fused[i] += 1 / (60 + rank)
    # On garde les k passages qui ont le plus de points.
    return [chunks[i] for i, _ in fused.most_common(k)]


def full_document(document):
    """Tout le document sous forme de passages, dans l'ordre : tableaux, puis pages de texte, puis liens.
    Utilisé pour les documents courts, que l'on envoie en entier au modèle.
    """
    # les tableaux d'abord : un petit modèle lit mieux ce qui est au début du contexte
    tables = table_blocks(document)
    in_tables = " ".join(t["text"] for t in tables)
    pages = [{"page": p["page"], "text": p["text"]} for p in document["pages"] if p["text"]]
    # les liens déjà écrits dans un tableau ne sont pas répétés
    links = [l for l in link_blocks(document) if l["url"] not in in_tables]
    return tables + pages + links


def _fit(blocks, limit):
    """Garde les passages tant que leur taille totale reste sous `limit` caractères.
    Un passage trop long est coupé (et terminé par « […] ») plutôt qu'ignoré.
    """
    # garde les blocs dans la limite ; un bloc trop long est coupé au lieu d'être ignoré
    selected, size = [], 0
    for x in blocks:
        room = limit - size
        if room <= 200:
            break
        if len(x["text"]) > room:
            x = {**x, "text": x["text"][:room] + " […]"}
        selected.append(x)
        size += len(x["text"])
    return selected
