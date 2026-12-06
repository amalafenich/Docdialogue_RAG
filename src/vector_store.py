"""Base vectorielle (ChromaDB) : stocke les vecteurs et retrouve les plus proches d'une question.

Un « index » est un dictionnaire qui regroupe tout ce qu'il faut pour interroger un document :
    {"document":   le document extrait,
     "chunks":     la liste des passages,
     "collection": la collection ChromaDB (vecteurs + textes),
     "bm25":       les statistiques de la recherche par mots-clés}
"""
import uuid

import chromadb

from . import chunking, embeddings

# Par défaut, la base vit en mémoire (elle disparaît à l'arrêt). set_storage() la déplace sur disque.
_client = chromadb.EphemeralClient()      # en mémoire ; set_storage() pour enregistrer sur disque


def set_storage(path):
    """Enregistre la base sur disque dans le dossier `path` : les embeddings ne sont pas recalculés au redémarrage."""
    # les index sont gardés sur disque : pas besoin de recalculer les embeddings au redémarrage
    global _client
    _client = chromadb.PersistentClient(path=str(path))


def drop_collection(name):
    """Supprime la collection `name` ; ne fait rien si elle n'existe pas."""
    try:
        _client.delete_collection(name)
    except Exception:
        pass


def drop_index(index):
    """Supprime la collection d'un index."""
    drop_collection(index["collection"].name)


def build_index(document, name=None):
    """Crée l'index d'un document : découpe en passages, calcule les embeddings, les range dans ChromaDB.
    `name` : nom de la collection (aléatoire si absent). Retourne l'index (voir le début du fichier).
    """
    chunks = chunking.make_chunks(document)
    # Rien à indexer : on s'arrête avec un message clair.
    if not chunks:
        raise ValueError("Le document ne contient aucun texte à indexer.")
    name = name or "pdf_" + uuid.uuid4().hex
    # On repart de zéro si une collection du même nom existe déjà.
    drop_collection(name)
    # Distance « cosine » : elle mesure l'angle entre deux vecteurs.
    # Plus l'angle est petit, plus les deux textes ont un sens proche.
    collection = _client.create_collection(name, metadata={"hnsw:space": "cosine"})
    # Calcul des vecteurs de tous les passages (étape la plus longue).
    vectors = embeddings.embed_passages([c["text"] for c in chunks])
    # Ajout par lots de 500 : ChromaDB limite la taille d'un envoi.
    for start in range(0, len(chunks), 500):
        collection.add(ids=[str(i) for i in range(start, min(start + 500, len(chunks)))],
                       embeddings=vectors[start:start + 500].tolist(),
                       documents=[c["text"] for c in chunks[start:start + 500]])
    return {"document": document, "chunks": chunks, "collection": collection, "bm25": chunking.bm25_stats(chunks)}


def open_index(document, name):
    """Rouvre un index déjà enregistré sur disque, ou le reconstruit s'il manque ou s'il est incomplet.
    Évite de recalculer les embeddings à chaque démarrage de l'application.
    """
    # réouvre un index enregistré ; le reconstruit s'il a disparu
    chunks = chunking.make_chunks(document)
    try:
        collection = _client.get_collection(name)
        # Si le nombre de vecteurs enregistrés ne correspond pas au document, l'index est périmé.
        if collection.count() != len(chunks):
            raise ValueError("index incomplet")
    except Exception:
        return build_index(document, name)
    return {"document": document, "chunks": chunks, "collection": collection, "bm25": chunking.bm25_stats(chunks)}
