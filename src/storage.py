"""Sauvegarde sur disque : discussions et documents traités.

Rien n'est perdu quand on ferme l'application. Organisation du dossier data/app_data/ :
    conversations.json        toutes les discussions
    documents/<id>/           un dossier par document : document.json (extraction),
                              meta.json (infos), original.pdf ou original.html
    chroma/                   les index de recherche (créés par vector_store)
"""
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

# à côté du dossier src/ : data/app_data, quel que soit le dossier de lancement
DATA = Path(__file__).resolve().parent.parent / "data" / "app_data"
DOCS = DATA / "documents"
CONVERSATIONS = DATA / "conversations.json"
CHROMA = DATA / "chroma"


def now():
    """Date et heure actuelles au format texte (ex. 2026-12-06T09:41:00)."""
    return datetime.now().isoformat(timespec="seconds")


def doc_id(data):
    """Identifiant d'un document, calculé à partir de son contenu (empreinte SHA-1 raccourcie).
    Le même fichier donne toujours le même identifiant.
    """
    # même fichier = même identifiant : un PDF déjà traité n'est pas retraité
    return hashlib.sha1(data).hexdigest()[:16]


def _write(path, content):
    """Écrit `content` en JSON dans `path`, en créant les dossiers manquants."""
    # écriture sûre : un fichier temporaire, puis remplacement
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _read(path, default):
    """Lit un fichier JSON. Retourne `default` si le fichier n'existe pas ou est abîmé."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


# ---------------------------------------------------------------- conversations
def load_conversations():
    """Charge toutes les discussions ({} s'il n'y en a pas encore)."""
    return _read(CONVERSATIONS, {})


def save_conversations(conversations):
    """Enregistre toutes les discussions."""
    _write(CONVERSATIONS, conversations)


# ---------------------------------------------------------------- documents
def save_document(did, name, kind, document, data=None):
    """Enregistre un document traité : son extraction, sa fiche d'identité (meta) et, si fourni, le fichier d'origine.
    kind : "pdf" ou "web". Retourne la fiche (meta).
    """
    folder = DOCS / did
    _write(folder / "document.json", document)
    if data is not None:
        (folder / ("original.pdf" if kind == "pdf" else "original.html")).write_bytes(data)
    meta = {"id": did, "name": name, "kind": kind, "added": now(),
            "pages": len(document["pages"]), "tables": len(document["tables"]), "links": len(document["links"])}
    _write(folder / "meta.json", meta)
    return meta


def list_documents():
    """Liste les documents enregistrés : {identifiant: fiche}, du plus ancien au plus récent."""
    metas = [_read(f / "meta.json", None) for f in DOCS.glob("*") if f.is_dir()] if DOCS.exists() else []
    return {m["id"]: m for m in sorted(filter(None, metas), key=lambda m: m["added"])}


def load_document(did):
    """Recharge l'extraction (pages, tableaux, liens) d'un document."""
    return _read(DOCS / did / "document.json", None)


def delete_document(did):
    """Supprime le dossier d'un document."""
    shutil.rmtree(DOCS / did, ignore_errors=True)
