"""Découpage d'un document en « passages » (chunks) et outils de mots-clés.

Un modèle ne peut pas lire un long document d'un coup, et un petit passage ciblé se retrouve
plus facilement qu'un document entier. On découpe donc le texte en morceaux d'environ
1000 caractères. Chaque ligne de tableau et chaque lien devient aussi un passage.
"""
import re
import unicodedata

from collections import Counter

# Taille maximale d'un passage (en caractères) et chevauchement entre deux passages voisins.
# Le chevauchement évite de couper une idée en deux sans que l'une des moitiés ne la contienne.
CHUNK_SIZE, CHUNK_OVERLAP = 1000, 200
# Mots qui, dans une question, déclenchent l'envoi de TOUS les tableaux (TABLE_WORDS)
# ou de TOUS les liens (LINK_WORDS) au modèle, en français et en anglais.
TABLE_WORDS = {"tableau", "tableaux", "table", "tables", "liste", "lister", "list", "listes"}
LINK_WORDS = {"lien", "liens", "link", "links", "url", "urls", "site", "adresse"}


def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Découpe un texte en passages d'au plus `size` caractères, avec `overlap` caractères de chevauchement.
    On ne coupe jamais au milieu d'un mot. Retourne une liste de textes.
    """
    chunks, current = [], []
    # On avance mot par mot : on ajoute le mot au passage en cours...
    for word in text.split():
        # ...sauf si le passage deviendrait trop long : dans ce cas, on l'enregistre.
        if current and len(" ".join(current + [word])) > size:
            chunks.append(" ".join(current))
            # Chevauchement : le nouveau passage repart des derniers mots du précédent (jusqu'à `overlap` caractères).
            tail = []
            for w in reversed(current):
                if len(" ".join([w] + tail)) > overlap:
                    break
                tail.insert(0, w)
            current = tail
        current.append(word)
    # Dernier passage (souvent plus court que les autres).
    if current:
        chunks.append(" ".join(current))
    return chunks


def words(text):
    """Découpe un texte en mots « simplifiés » (minuscules, sans accents), utilisés pour la recherche par mots-clés.
    Exemple : « Détection d'attaques » donne ['detection', 'd', 'attaques'].
    """
    # minuscules, sans accents
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return re.findall(r"[a-z0-9]+", text)


def table_blocks(document):
    """Un seul passage par tableau (toutes ses lignes). Sert quand la question parle de « tableau »."""
    return [{"page": t["page"], "text": "Tableau :\n" + "\n".join(t["lines"])} for t in document["tables"]]


def link_blocks(document):
    """Un passage par lien, sous la forme « Lien : texte -> adresse (ligne : ...) ».
    La mention « ligne » indique la ligne de tableau qui contient le lien.
    """
    return [{"page": l["page"], "url": l["url"],
             "text": f"Lien : {l['text']} -> {l['url']}" + (f" (ligne : {l['context']})" if l["context"] else "")}
            for l in document["links"]]


def make_chunks(document):
    """Construit la liste complète des passages d'un document. Chaque passage = {"page": n, "text": "..."}.
    Il y en a trois sortes : du texte, des lignes de tableau (une par ligne, pour ne pas les mélanger), des liens.
    """
    chunks = [{"page": p["page"], "text": c} for p in document["pages"] for c in split_text(p["text"])]
    for t in document["tables"]:
        chunks += [{"page": t["page"], "text": "Ligne de tableau : " + line} for line in t["lines"]]
    return chunks + link_blocks(document)


def bm25_stats(chunks):
    """Prépare les statistiques de la recherche par mots-clés « BM25 » (comptage des mots de chaque passage).
    counts : mots de chaque passage ; lengths : nombre de mots ; average : longueur moyenne.
    """
    # calculé une seule fois par document (et non à chaque question)
    counts = [Counter(words(c["text"])) for c in chunks]
    lengths = [sum(c.values()) for c in counts]
    average = (sum(lengths) / len(lengths)) if lengths else 0
    return {"counts": counts, "lengths": lengths, "average": average or 1}
