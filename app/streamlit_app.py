"""Application web « Lumen » : discuter avec ses documents (PDF, pages web).

Lancement (depuis la racine du projet) :  python -m streamlit run app/streamlit_app.py

Principe de Streamlit : à chaque clic, le script est RÉ-EXÉCUTÉ de haut en bas.
Ce qui doit survivre d'une exécution à l'autre est rangé dans `st.session_state` (noté `ss` ici).

Plan du fichier :
  1. données : fonctions utilitaires et sauvegarde   2. style (CSS)
  3. barre latérale (discussions, navigation)        4. page « discussion »
  5. page « documents »
"""
import html
import re
import time
import uuid
from datetime import date, datetime, timedelta
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # pour importer le dossier src/

# Nos modules : llm (modèle de langage), rag_pipeline (recherche + contexte, importé sous le nom « search »),
# storage (sauvegarde sur disque) et pdf_loader (lecture des documents, importé sous le nom « extraction »).
from src import llm, rag_pipeline as search, storage
from src import pdf_loader as extraction

# Nom et slogan affichés dans l'interface (modifiables).
# « DocDialogue » : on dialogue avec ses documents (questions en langage naturel, réponses avec sources).
APP_NAME = "DocDialogue"
APP_TAGLINE = "Dialoguez avec vos PDF et pages web. Chaque réponse cite sa source."

# Logo : une page dont une ligne est surlignée (le surligneur = la source citée). Dessiné en SVG, sans fichier image.
LOGO = ('<svg class="logo" viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg">'
        '<path d="M7 3h13l6 6v18a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z" fill="var(--accent)"/>'
        '<path d="M20 3l6 6h-4a2 2 0 0 1-2-2z" fill="#fff" fill-opacity=".35"/>'
        '<rect x="9" y="12" width="14" height="3" rx="1.5" fill="#fff" fill-opacity=".55"/>'
        '<rect x="9" y="17" width="14" height="4.5" rx="1.5" fill="var(--hl)"/>'
        '<rect x="9" y="23" width="8" height="2.5" rx="1.25" fill="#fff" fill-opacity=".55"/></svg>')

# Réglages de la page web : titre de l'onglet, icône, pleine largeur, barre latérale ouverte au départ.
# (La barre latérale se ferme et se rouvre ensuite à la main avec le bouton « « » / « » ».)
st.set_page_config(page_title=APP_NAME, page_icon="📑", layout="wide", initial_sidebar_state="expanded")
# Raccourci : `ss` est la mémoire de la session, conservée entre deux exécutions du script.
ss = st.session_state


# ================================================================ données
@st.cache_resource
def setup():
    """Préparation faite UNE seule fois par lancement (grâce à @st.cache_resource) :
    la base ChromaDB est placée sur disque. Retourne un dictionnaire vide qui servira de cache des index ouverts.
    """
    # une seule fois par lancement : base ChromaDB sur disque + cache des index ouverts
    storage.DATA.mkdir(exist_ok=True)
    search.set_storage(storage.CHROMA)
    return {}


# indexes : {identifiant du document: index de recherche}, gardé en mémoire tant que l'application tourne.
indexes = setup()

# Première exécution de la session : on initialise la mémoire et on recharge les discussions enregistrées.
if "conversations" not in ss:
    # ss.conversations : toutes les discussions  |  ss.current : discussion ouverte
    # ss.page : page affichée (chat, library)  |  ss.dark : mode sombre
    # ss.pending : question suggérée en attente d'envoi
    ss.conversations = storage.load_conversations()
    ss.current = None
    ss.page = "chat"
    ss.dark = False
    ss.pending = None
# library : {identifiant: fiche} de tous les documents déjà traités (relu sur disque à chaque exécution).
library = storage.list_documents()


def save():
    """Enregistre les discussions sur disque."""
    storage.save_conversations(ss.conversations)


def get_index(did):
    """Retourne l'index de recherche d'un document : déjà en mémoire, sinon rouvert depuis le disque (ou reconstruit)."""
    if did not in indexes:
        indexes[did] = search.open_index(storage.load_document(did), "doc_" + did)
    return indexes[did]


def new_conversation(docs=None):
    """Crée une discussion vide (avec les documents `docs`), l'ouvre et retourne son identifiant."""
    cid = uuid.uuid4().hex[:12]
    ss.conversations[cid] = {"title": "Nouvelle discussion", "created": storage.now(),
                             "updated": storage.now(), "docs": list(docs or []), "messages": []}
    ss.current, ss.page = cid, "chat"
    return cid


def current():
    """Retourne la discussion ouverte, ou None s'il n'y en a pas."""
    if ss.current not in ss.conversations:
        ss.current = None
    return ss.conversations.get(ss.current)


def active_docs(conv):
    """Règle de l'application : UNE discussion = UN document. Le document est celui joint au début de la discussion ;
    toutes les réponses viennent uniquement de lui. (Une ancienne discussion qui contiendrait plusieurs documents
    utilise le premier.)"""
    return conv["docs"][:1]


LOCKED = ("Cette discussion est liée à son document de départ. "
          "Pour traiter un autre PDF ou une autre page web, cliquez sur « Nouvelle discussion ».")


def add_message(conv, role, content, **extra):
    """Ajoute un message à une discussion. role : "user" ou "assistant". Les options (**extra) servent à
    garder des infos : sources, durée, type « note » pour les messages d'information.
    """
    conv["messages"].append({"role": role, "content": content,
                             "time": datetime.now().strftime("%H:%M"), **extra})
    conv["updated"] = storage.now()


def add_document(data, name, kind):
    """Traite un PDF ou une page web, l'enregistre et l'indexe. Retourne son identifiant.
    Un fichier déjà traité (même contenu) n'est PAS retraité : on gagne beaucoup de temps.
    """
    # traite un PDF / une page web, l'enregistre et l'indexe ; renvoie son identifiant
    # Identifiant = empreinte du contenu : même fichier, même identifiant.
    did = storage.doc_id(data)
    if did not in library:
        document = extraction.extract_document(data, ocr_mode="auto") if kind == "pdf" else extraction.extract_html(data)
        indexes[did] = search.build_index(document, "doc_" + did)
        library[did] = storage.save_document(did, name, kind, document, data)
    return did


def remove_document(did):
    """Supprime un document partout : mémoire, index de recherche, disque, bibliothèque et discussions qui l'utilisaient."""
    indexes.pop(did, None)
    search.drop_collection("doc_" + did)
    storage.delete_document(did)
    library.pop(did, None)
    for conv in ss.conversations.values():
        conv["docs"] = [d for d in conv["docs"] if d != did]
    save()


def url_name(url):
    """Fabrique un nom de document lisible à partir d'une adresse web (ex. « example_com_page »)."""
    parts = urlparse(url)
    host = re.sub(r"[^A-Za-z0-9]+", "_", parts.netloc.removeprefix("www.")).strip("_")
    last = re.sub(r"[^A-Za-z0-9]+", "_", parts.path.rstrip("/").split("/")[-1]).strip("_")
    return host + (f"_{last[:40]}" if last else "")


def unique_columns(header):
    """Rend uniques les noms de colonnes d'un tableau (« Montant », « Montant » -> « Montant », « Montant (2) »).
    Un tableau de PDF peut avoir deux colonnes de même nom ; pandas / Streamlit refusent les doublons."""
    seen, result = {}, []
    for i, name in enumerate(header):
        name = str(name).strip() or f"Colonne {i + 1}"
        seen[name] = seen.get(name, 0) + 1
        result.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
    return result


def describe(meta):
    """Résumé d'un document en une ligne : pages, tableaux, liens."""
    return f"{meta['pages']} p. · {meta['tables']} tableau(x) · {meta['links']} lien(s)"


def group_label(iso):
    """Classe une date dans un groupe pour la liste des discussions : Aujourd'hui, Hier, 7 derniers jours, Plus ancien."""
    day = datetime.fromisoformat(iso).date()
    if day == date.today():
        return "Aujourd'hui"
    if day == date.today() - timedelta(days=1):
        return "Hier"
    if day > date.today() - timedelta(days=7):
        return "7 derniers jours"
    return "Plus ancien"


# ================================================================ style
# Deux palettes de couleurs (clair et sombre). `c` contient la palette active.
# Idée : encre bleue + surligneur jaune (le jaune ne sert qu'à marquer les sources et les repères).
light = dict(bg="#f8f9fc", surface="#ffffff", ink="#171a33", muted="#656a8a", line="#e2e5f0", soft="#e8ebfb",
             side="#eceef8", side_ink="#171a33", side_muted="#767b9b", side_hover="#e0e4f5", side_active="#d6dcfa",
             accent="#3447d6", hl="#ffd84a", hl_soft="#fff1b0")
dark = dict(bg="#0f1124", surface="#181b36", ink="#e8eaf8", muted="#9ba0c4", line="#272b4d", soft="#1f2450",
            side="#0a0b1b", side_ink="#e8eaf8", side_muted="#8186ab", side_hover="#171a35", side_active="#232860",
            accent="#8d9bff", hl="#ffd84a", hl_soft="#4a4220")
c = dark if ss.dark else light

# Feuille de style CSS injectée dans la page : polices, couleurs, bulles de messages, barre latérale...
# (Les doubles accolades {{ }} sont nécessaires car ce texte est un « f-string ».)
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Figtree:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');
:root {{ --accent:{c['accent']}; --hl:{c['hl']}; --hl-soft:{c['hl_soft']}; }}
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button {{ font-family:'Figtree',sans-serif; }}

/* en-tête : on cache le menu et « Deploy », mais PAS les boutons qui ouvrent/ferment la barre latérale */
#MainMenu, footer, [data-testid="stMainMenu"], [data-testid="stAppDeployButton"],
[data-testid="stToolbarActions"], [data-testid="stStatusWidget"] {{ display:none !important; }}
header[data-testid="stHeader"] {{ background:transparent; }}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"] {{ visibility:visible !important; opacity:1 !important; display:flex !important; }}
[data-testid="stExpandSidebarButton"] button, [data-testid="stSidebarCollapsedControl"] button,
[data-testid="stSidebarCollapseButton"] button {{ background:{c['surface']} !important; border:1px solid {c['line']} !important;
    border-radius:10px !important; color:{c['ink']} !important; }}
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] *,
[data-testid="stSidebarCollapseButton"] * {{ color:{c['ink']} !important; }}

.stApp {{ background:{c['bg']}; }}
.stApp, .stApp p, .stApp li, .stApp span, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp td {{ color:{c['ink']}; }}
.block-container {{ max-width:780px; padding-top:2.4rem; padding-bottom:8rem; }}
hr {{ border-color:{c['line']} !important; }}

/* zone de saisie : large pastille arrondie, centrée, comme dans ChatGPT / Claude */
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {{ background:{c['bg']}; }}
[data-testid="stBottomBlockContainer"] {{ max-width:780px; padding-bottom:1.4rem; }}
[data-testid="stChatInput"] {{ border-radius:26px; border:1px solid {c['line']}; background:{c['surface']};
    box-shadow:0 4px 22px rgba(23,26,51,.07); }}
[data-testid="stChatInput"]:focus-within {{ border-color:var(--accent); }}
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] textarea {{ background:{c['surface']} !important; color:{c['ink']} !important; }}
[data-testid="stChatInput"] textarea::placeholder {{ color:{c['muted']} !important; -webkit-text-fill-color:{c['muted']}; }}
[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"] {{ background:var(--accent) !important; border-radius:50%; }}
[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"] svg {{ color:#fff !important; fill:#fff !important; }}

[data-testid="stMain"] button[kind="secondary"], [data-testid="stMain"] button[data-testid="stBaseButton-secondary"],
[data-testid="stPopover"] button {{ background:{c['surface']}; border:1px solid {c['line']}; color:{c['ink']}; border-radius:10px; }}
[data-testid="stMain"] button[data-testid="stBaseButton-primary"] {{ background:var(--accent); border:none; color:#fff; border-radius:10px; }}
[data-testid="stMain"] [data-baseweb="select"] > div, [data-testid="stMain"] [data-baseweb="input"] {{ background:{c['surface']}; }}

/* barre latérale */
section[data-testid="stSidebar"] > div {{ background:{c['side']}; }}
section[data-testid="stSidebar"] {{ border-right:1px solid {c['line']}; }}
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label {{ color:{c['side_ink']} !important; }}
section[data-testid="stSidebar"] button {{ background:transparent; border:none; justify-content:flex-start; border-radius:10px; }}
section[data-testid="stSidebar"] button div {{ justify-content:flex-start; text-align:left; }}
section[data-testid="stSidebar"] button:hover {{ background:{c['side_hover']}; }}
section[data-testid="stSidebar"] button p {{ font-size:14px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
section[data-testid="stSidebar"] .st-key-new button {{ background:var(--accent); justify-content:center; margin-bottom:6px; }}
section[data-testid="stSidebar"] .st-key-new button:hover {{ background:var(--accent); filter:brightness(1.12); }}
section[data-testid="stSidebar"] .st-key-new button p, section[data-testid="stSidebar"] .st-key-new button span {{ color:#fff !important; font-weight:600; }}
section[data-testid="stSidebar"] [class*="st-key-on_"] button {{ background:{c['side_active']}; box-shadow:inset 3px 0 0 var(--accent); }}
section[data-testid="stSidebar"] input {{ background:{c['side_hover']} !important; color:{c['side_ink']} !important; -webkit-text-fill-color:{c['side_ink']}; }}
section[data-testid="stSidebar"] input::placeholder {{ color:{c['side_muted']} !important; -webkit-text-fill-color:{c['side_muted']}; }}
section[data-testid="stSidebar"] [data-baseweb="input"] {{ background:{c['side_hover']}; border-color:transparent; border-radius:10px; }}
.side-brand {{ display:flex; align-items:center; gap:10px; margin:0 0 14px 4px; }}
.side-brand .logo {{ width:30px; height:30px; }}
.side-brand .name {{ font-family:'Bricolage Grotesque',sans-serif; font-weight:700; font-size:23px; letter-spacing:-.01em; color:{c['side_ink']} !important; }}
.group {{ font-size:12px; font-weight:600; color:{c['side_muted']} !important; margin:16px 0 2px 10px; }}

/* contenu */
.title {{ font-family:'Bricolage Grotesque',sans-serif !important; font-size:30px !important; font-weight:700; line-height:1.15;
          letter-spacing:-.015em; margin:0; color:{c['ink']}; }}
.subtitle {{ color:{c['muted']} !important; font-size:15px; margin-top:6px; }}
.chips {{ margin:10px 0 4px; }}
.chip {{ display:inline-block; font-size:12.5px; padding:4px 11px; margin:0 6px 6px 0; border-radius:8px;
         background:{c['soft']}; color:{c['ink']} !important; }}
.chip.muted {{ background:transparent; border:1px dashed {c['line']}; color:{c['muted']} !important; }}

/* messages : l'utilisateur en bulle à droite ; la réponse en texte libre, en serif, avec ses sources sous le texte */
[class*="st-key-u_"] {{ width:fit-content !important; max-width:80%; margin-left:auto; background:{c['soft']};
    padding:12px 18px 4px; border-radius:20px 20px 6px 20px; }}
[class*="st-key-a_"] {{ padding:6px 0 10px; }}
[class*="st-key-a_"] [data-testid="stMarkdownContainer"] p, [class*="st-key-a_"] li {{
    font-family:'Source Serif 4',Georgia,serif; font-size:17px; line-height:1.72; }}
[class*="st-key-n_"] {{ padding:2px 0 2px 14px; border-left:2px dashed {c['line']}; }}
[class*="st-key-n_"] p {{ color:{c['muted']} !important; font-size:13.5px; }}
.who {{ display:flex; align-items:center; gap:8px; font-family:'Bricolage Grotesque',sans-serif; font-weight:700;
        font-size:15px; margin-bottom:2px; }}
.who .logo {{ width:20px; height:20px; }}
.meta {{ font-size:12px; color:{c['muted']} !important; margin-top:-4px; }}
.srcs {{ margin-top:6px; }}
.src {{ display:inline-block; font-size:12.5px; padding:3px 10px; margin:2px 6px 2px 0; border-radius:8px;
        border:1px solid {c['line']}; background:{c['surface']}; }}
.src mark {{ background:linear-gradient(transparent 38%, var(--hl-soft) 38%); color:{c['ink']}; padding:0 2px; font-weight:600; }}

/* accueil */
.hero {{ text-align:center; margin:11vh 0 26px; }}
.hero .logo {{ width:62px; height:62px; margin:0 auto 16px; display:block; }}
.hero .title {{ font-size:36px !important; }}
.hero .tagline {{ display:inline-block; margin-top:14px; font-size:14px; padding:3px 4px;
    background:linear-gradient(transparent 55%, var(--hl-soft) 55%); }}
[class*="st-key-sugg_"] button {{ background:{c['surface']}; border:1px solid {c['line']}; border-radius:14px;
    min-height:64px; text-align:left; }}
[class*="st-key-sugg_"] button:hover {{ border-color:var(--accent); }}
[data-testid="stMetric"] {{ background:{c['surface']}; border:1px solid {c['line']}; border-radius:14px; padding:14px 16px; }}
[data-testid="stExpander"] details {{ background:{c['surface']}; border:1px solid {c['line']}; border-radius:14px; }}
</style>
""", unsafe_allow_html=True)


# ================================================================ barre latérale
# Tout ce qui est dans ce bloc s'affiche dans la barre latérale.
with st.sidebar:
    st.markdown(f'<div class="side-brand">{LOGO}<div class="name">{APP_NAME}</div></div>', unsafe_allow_html=True)
    # Bouton « nouvelle discussion » : on ferme la discussion ouverte ; st.rerun() relance le script pour rafraîchir l'écran.
    if st.button("Nouvelle discussion", key="new", icon=":material/add:", use_container_width=True):
        ss.current, ss.page = None, "chat"
        st.rerun()
    # Boutons de navigation. La page active reçoit une clé commençant par « on_ » : le CSS la met en surbrillance.
    for page, label, icon in [("library", "Documents", ":material/folder_open:")]:
        key = f"on_{page}" if ss.page == page else f"nav_{page}"
        if st.button(label, key=key, icon=icon, use_container_width=True):
            ss.page = page
            st.rerun()

    # Recherche : dans les titres ET dans le contenu des messages.
    query = st.text_input("Rechercher", placeholder="Rechercher une discussion", label_visibility="collapsed")
    # Discussions triées de la plus récente à la plus ancienne.
    shown = sorted(ss.conversations.items(), key=lambda kv: kv[1]["updated"], reverse=True)
    if query:
        q = query.lower()
        shown = [(k, v) for k, v in shown
                 if q in v["title"].lower() or any(q in m["content"].lower() for m in v["messages"])]
    # Un titre de groupe (Aujourd'hui, Hier...) est affiché à chaque changement de groupe.
    last_group = None
    for cid, conv in shown:
        label = group_label(conv["updated"])
        if label != last_group:
            st.markdown(f'<div class="group">{label}</div>', unsafe_allow_html=True)
            last_group = label
        # Cliquer sur une discussion l'ouvre ; la discussion ouverte est mise en surbrillance.
        active = cid == ss.current and ss.page == "chat"
        if st.button(conv["title"], key=("on_" if active else "c_") + cid, use_container_width=True):
            ss.current, ss.page = cid, "chat"
            st.rerun()
    if not shown:
        st.markdown(f'<div class="group">{"Aucun résultat" if query else "Aucune discussion"}</div>',
                    unsafe_allow_html=True)

    st.write("")
    # Interrupteur lié à ss.dark : au clic, le script se relance avec l'autre palette.
    st.toggle("Mode sombre", key="dark")


# ================================================================ page : discussion
def render(i, m):
    """Affiche UN message de la discussion (i = position, m = message).
    Trois cas : note d'information, message de l'utilisateur (bulle à droite), réponse de l'assistant
    (avec les sources et le temps de réponse).
    """
    if m.get("kind") == "note":
        if m["content"].startswith(("📎", "🔗")):   # anciennes notes « fichier ajouté » : on ne les affiche plus
            return
        with st.container(key=f"n_{i}"):
            st.markdown(m["content"])
        return
    # Le signe $ est protégé : sinon Streamlit le prendrait pour une formule mathématique.
    content = m["content"].replace("$", "\\$")
    if m["role"] == "user":
        with st.container(key=f"u_{i}"):
            st.markdown(content)
        return
    with st.container(key=f"a_{i}"):
        st.markdown(f'<div class="who">{LOGO}{APP_NAME}</div>', unsafe_allow_html=True)
        st.markdown(content)
        # Sources sous la réponse : « nom du document · p. pages ». html.escape évite d'interpréter un nom contenant du HTML.
        sources = "".join(
            f'<span class="src">{html.escape(s["name"])} <mark>p. {", ".join(map(str, s["pages"]))}</mark></span>'
            for s in m.get("sources", []))
        took = f' · {m["duration"]:.1f} s' if m.get("duration") else ""
        st.markdown(f'<div class="srcs">{sources}</div><div class="meta">{m["time"]}{took}</div>', unsafe_allow_html=True)


def handle(conv, text, files):
    """Traite ce que l'utilisateur envoie : des fichiers, une adresse web ou une question.

    Ordre des étapes : 1) fichiers joints  2) texte saisi  3) adresse web  4) vérification qu'un document existe
    5) question : recherche du contexte puis réponse affichée progressivement. Tout est ensuite sauvegardé.
    """
    # traite ce que l'utilisateur envoie : fichiers, URL ou question
    # Aucune discussion ouverte : on en crée une.
    if conv is None:
        conv = ss.conversations[new_conversation()]
    # Une discussion = un document. S'il y en a déjà un, on refuse tout nouveau fichier / nouvelle URL.
    if conv["docs"] and (files or re.fullmatch(r"https?://\S+", (text or "").strip())):
        add_message(conv, "assistant", "ℹ️ " + LOCKED, kind="note")
        save()
        return
    # 1) Fichier joint (un seul) : lu, indexé et associé à la discussion pour toute sa durée.
    for file in files[:1]:
        try:
            with st.spinner(f"Lecture de {file.name}…"):
                did = add_document(file.getvalue(), file.name, "pdf")
            conv["docs"] = [did]
        except Exception as error:
            add_message(conv, "assistant", f"⚠️ {file.name} : {error}", kind="note")
        if conv["title"] == "Nouvelle discussion":
            # Le premier fichier sert de titre à la discussion.
            conv["title"] = file.name
    # 2) Texte saisi.
    text = (text or "").strip()
    # Seulement des fichiers, pas de question : on s'arrête là.
    if not text:
        save()
        return
    if conv["title"] == "Nouvelle discussion":
        # Titre = début de la première question (60 caractères).
        conv["title"] = text[:60]

    # Historique envoyé au modèle (sans les notes « fichier ajouté »).
    # Calculé AVANT d'ajouter la question en cours.
    history = [m for m in conv["messages"] if m.get("kind") != "note"]
    # La question est affichée tout de suite.
    add_message(conv, "user", text)
    render(len(conv["messages"]) - 1, conv["messages"][-1])

    # 3) Si le message est UNE adresse web, on la télécharge comme un document au lieu de la traiter comme une question.
    if re.fullmatch(r"https?://\S+", text):
        try:
            with st.spinner("Lecture de la page…"):
                data, is_pdf = extraction.fetch_url(text)
                did = add_document(data, url_name(text) + (".pdf" if is_pdf else ""), "pdf" if is_pdf else "web")
            conv["docs"] = [did]
            if conv["title"] == text[:60]:
                conv["title"] = library[did]["name"]
        except Exception as error:
            add_message(conv, "assistant", f"⚠️ Impossible de lire cette URL : {error}", kind="note")
        save()
        return

    # 4) Question sans document : on demande d'en joindre un.
    if not conv["docs"]:
        add_message(conv, "assistant", "Joignez d'abord un PDF (trombone dans la zone de saisie) "
                                       "ou collez une URL : la discussion portera sur ce document.")
        save()
        return

    # 5) Vraie question : recherche du contexte, puis réponse affichée au fur et à mesure. On mesure le temps écoulé.
    start = time.perf_counter()
    try:
        # {nom du document: index} pour chaque document de la discussion.
        named = {library[d]["name"]: get_index(d) for d in active_docs(conv)}
        # mode = « document entier » ou « recherche hybride » ; passages = extraits donnés au modèle.
        mode, passages = search.get_context_many(named, text)
        with st.container(key=f"a_{len(conv['messages'])}"):
            st.markdown(f'<div class="who">{LOGO}{APP_NAME}</div>', unsafe_allow_html=True)
            # write_stream affiche la réponse mot à mot et renvoie le texte complet.
            reply = st.write_stream(llm.answer_stream(text, passages, history))
    except Exception as error:
        add_message(conv, "assistant", f"⚠️ Erreur : {error}. Ollama est-il lancé ?", kind="note")
        save()
        return
    # Sources : pour chaque document, les pages d'où viennent les passages utilisés.
    pages = {}
    for p in passages:
        pages.setdefault(p["source"], set()).add(p["page"])
    add_message(conv, "assistant", reply, mode=mode, duration=time.perf_counter() - start,
                sources=[{"name": n, "pages": sorted(v)} for n, v in pages.items()])
    save()


def chat_page():
    """Page principale : accueil (si aucune discussion n'est ouverte) ou discussion en cours, puis zone de saisie."""
    conv = current()
    if conv is None:
        # Écran d'accueil (aucune discussion ouverte).
        st.markdown(f'<div class="hero">{LOGO}<div class="title">Que voulez-vous savoir ?</div>'
                    f'<div class="subtitle">Joignez un PDF ou collez une URL : chaque discussion porte sur un seul document.</div>'
                    f'<div class="tagline">{APP_TAGLINE}</div></div>',
                    unsafe_allow_html=True)
        if library:
            # On peut démarrer à partir de documents déjà présents dans la bibliothèque.
            choice = st.selectbox("Partir d'un document déjà traité", list(library), index=None,
                                  format_func=lambda d: library[d]["name"], placeholder="Choisir un document")
            picked = [choice] if choice else []
            if picked:
                # Trois suggestions rapides : un clic crée la discussion et envoie la question (ss.pending).
                cols = st.columns(3)
                for col, (k, s) in zip(cols, [("sum", "Résume le document en 5 points"),
                                              ("tab", "Liste tous les tableaux et ce qu'ils contiennent"),
                                              ("lnk", "Donne tous les liens du document")]):
                    if col.button(s, key=f"sugg_{k}", use_container_width=True):
                        new_conversation(picked)
                        ss.pending = s
                        st.rerun()
                if st.button("Démarrer la discussion", type="primary"):
                    new_conversation(picked)
                    save()
                    st.rerun()
    else:
        # Discussion ouverte : titre, puis menu « ⋯ » (renommer, supprimer).
        head, menu = st.columns([10, 1])
        head.markdown(f'<div class="title">{html.escape(conv["title"])}</div>', unsafe_allow_html=True)
        with menu.popover("⋯"):
            title = st.text_input("Renommer", conv["title"])
            if st.button("Enregistrer", use_container_width=True) and title.strip():
                conv["title"] = title.strip()
                save()
                st.rerun()
            if st.button("🗑 Supprimer la discussion", use_container_width=True):
                del ss.conversations[ss.current]
                ss.current = None
                save()
                st.rerun()
        # « Pastilles » affichant les documents joints à la discussion.
        chips = "".join(f'<span class="chip">{html.escape(library[d]["name"])}</span>'
                        for d in active_docs(conv) if d in library)
        chips = chips or '<span class="chip muted">Aucun document : joignez un PDF ou collez une URL</span>'
        st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)
        st.divider()
        # Affichage de tous les messages, dans l'ordre.
        for i, m in enumerate(conv["messages"]):
            render(i, m)

    # Zone de saisie en bas : texte, et trombone pour joindre le PDF de la discussion.
    # Tant que la discussion n'a pas de document, on peut en joindre UN ; ensuite le trombone disparaît.
    locked = bool(conv and conv["docs"])
    prompt = st.chat_input("Posez une question sur ce document…" if locked else "Joignez un PDF ou collez une URL pour commencer…",
                           accept_file=False if locked else True, file_type=["pdf"])
    # Une suggestion cliquée (ss.pending) passe avant la saisie. Sinon on prend ce que l'utilisateur vient d'envoyer.
    if ss.pending:
        text, files, ss.pending = ss.pending, [], None
    elif prompt:
        # Sans pièce jointe autorisée, chat_input renvoie du simple texte ; sinon un objet avec .text et .files.
        text, files = (prompt, []) if isinstance(prompt, str) else (prompt.text, prompt.files)
    else:
        return
    # On traite le message, puis st.rerun() redessine l'écran avec la nouvelle réponse.
    handle(current(), text, files)
    st.rerun()


# ================================================================ page : documents
def library_page():
    """Page « Documents » : ajouter des PDF, consulter tableaux, liens et texte de chaque document, ouvrir une discussion ou supprimer."""
    st.markdown('<div class="title">Documents</div><div class="subtitle">Tous les documents traités, '
                'disponibles dans chacune de vos discussions.</div>', unsafe_allow_html=True)
    # Envoi de PDF (plusieurs possibles) ; ils ne sont traités qu'au clic sur « Traiter ».
    files = st.file_uploader("Ajouter des PDF", type="pdf", accept_multiple_files=True)
    if files and st.button("Traiter", type="primary"):
        for file in files:
            try:
                with st.spinner(f"Lecture de {file.name}…"):
                    add_document(file.getvalue(), file.name, "pdf")
                st.success(f"{file.name} prêt")
            except Exception as error:
                st.error(f"{file.name} : {error}")
    st.write("")
    if not library:
        st.info("Aucun document pour l'instant.")
    # Du plus récent au plus ancien. `used` = nombre de discussions qui utilisent ce document.
    for did, meta in reversed(list(library.items())):
        used = sum(did in conv["docs"] for conv in ss.conversations.values())
        added = datetime.fromisoformat(meta["added"]).strftime("%d/%m/%Y")
        with st.expander(f"{'🔗' if meta['kind'] == 'web' else '📄'}  {meta['name']}  —  {describe(meta)}"):
            st.caption(f"Ajouté le {added} · utilisé dans {used} discussion(s)")
            document = storage.load_document(did)
            # Trois onglets : tableaux, liens et texte du document.
            tables, links, text = st.tabs(["Tableaux", "Liens", "Texte"])
            with tables:
                if not document["tables"]:
                    st.caption("Aucun tableau.")
                for t in document["tables"]:
                    st.caption(f"Page {t['page']}")
                    st.dataframe(pd.DataFrame(t["rows"], columns=unique_columns(t["header"])), hide_index=True)
            with links:
                if document["links"]:
                    st.dataframe(pd.DataFrame(document["links"], columns=["page", "type", "text", "url", "context"]),
                                 hide_index=True, column_config={"url": st.column_config.LinkColumn("url")})
                else:
                    st.caption("Aucun lien.")
            with text:
                for p in document["pages"]:
                    st.text_area(f"Page {p['page']}", p["text"], height=120, disabled=True, key=f"t_{did}_{p['page']}")
            # Deux boutons côte à côte : ouvrir une discussion / supprimer le document.
            a, b = st.columns(2)
            if a.button("Nouvelle discussion avec ce document", key=f"open_{did}", use_container_width=True):
                new_conversation([did])
                save()
                st.rerun()
            if b.button("Supprimer", key=f"del_{did}", use_container_width=True):
                remove_document(did)
                st.rerun()


# Affiche la page choisie dans la barre latérale (ss.page) en appelant la fonction correspondante.
{"chat": chat_page, "library": library_page}[ss.page]()
