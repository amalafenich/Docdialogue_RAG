"""Lecture d'un document : texte, tableaux et liens.

Ce module est le premier maillon du projet. Il reçoit un PDF (ou une page web) et renvoie
un dictionnaire simple, utilisé ensuite par tous les autres modules :

    {"pages":  [{"page": 1, "text": "..."}, ...],             # texte de chaque page (hors tableaux)
     "tables": [{"page": 3, "header": [...], "rows": [[...]],
                 "lines": ["Colonne: valeur | Colonne: valeur", ...]}],
     "links":  [{"page": 3, "text": "...", "url": "...", "type": "web",
                 "rect": (...), "context": "..."}]}

Deux outils se partagent le travail :
  - Docling : comprend la mise en page (texte, tableaux, OCR) grâce à des modèles d'IA ;
  - PyMuPDF : lit les liens cliquables du PDF (l'adresse cachée derrière un mot).
"""
import html
import io
import re
import urllib.request

import pymupdf
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import TableItem, TextItem

# Modèles de recherche (« expressions régulières ») pour repérer une adresse web
URL = r"(?:https?://|ftp://|www\.)[^\s<>\[\]{}\"'|]+"
EMAIL = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"


def clean(text):
    """Nettoie un texte : supprime les sauts de ligne et les espaces en trop (None devient vide)."""
    return " ".join((text or "").split())


def needs_ocr(data):
    """Dit si le PDF est probablement un SCAN (pages = images, sans texte sélectionnable).

    Retourne True si au moins la moitié des pages contiennent presque aucun texte
    (moins de 50 caractères) mais des images. `data` = contenu du PDF en octets.
    """
    # Docling applique l'OCR à tout le document : on ne l'active que si la moitié 
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        empty = sum(len(page.get_text().strip()) < 50 and bool(page.get_images()) for page in pdf)
        return pdf.page_count > 0 and empty >= pdf.page_count / 2


def convert(data, ocr_mode="auto"):
    """Fait lire le PDF par Docling et renvoie le document analysé.

    ocr_mode : "auto" (OCR seulement si le PDF est scanné), "force" (OCR partout), "off" (jamais).
    """
    options = PdfPipelineOptions()
    options.do_ocr = ocr_mode == "force" or (ocr_mode == "auto" and needs_ocr(data))
    options.ocr_options.force_full_page_ocr = ocr_mode == "force"
    options.do_table_structure = True
    options.table_structure_options.mode = TableFormerMode.ACCURATE
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    return converter.convert(DocumentStream(name="document.pdf", stream=io.BytesIO(data))).document


def extract_links(data):
    """Liste TOUS les liens du PDF, avec la page et le texte affiché.

    Trois types de liens sont repérés :
      - cliquables vers le web (« web »), vers un fichier (« fichier »), vers une autre page du PDF (« interne ») ;
      - adresses écrites en toutes lettres dans le texte, mais non cliquables (« web » ou « e-mail »).
    Chaque lien garde sa zone sur la page (« rect ») pour pouvoir le rattacher à une case de tableau.
    """
    links = []
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for number, page in enumerate(pdf, start=1):
            clickable = []
            # 1) Liens cliquables : PyMuPDF donne leur zone (rect) et leur cible.
            for link in page.get_links():
                if link.get("uri"):
                    url, kind = link["uri"], "web"
                elif link.get("file"):
                    url, kind = link["file"], "fichier"
                elif link.get("page", -1) >= 0:
                    url, kind = f"page {link['page'] + 1}", "interne"
                else:
                    continue
                rect = link["from"]
                clickable.append(url)
                links.append({"page": number, "text": clean(page.get_textbox(rect)), "url": url,
                              "type": kind, "rect": tuple(rect), "context": ""})
            # adresses écrites en toutes lettres, non cliquables
            text = page.get_text()
            found = [(u.rstrip(".,;:!?)"), "web") for u in re.findall(URL, text)]
            found += [(e, "e-mail") for e in re.findall(EMAIL, text)]
            # 2) Adresses écrites dans le texte. dict.fromkeys supprime les doublons en gardant l'ordre ;
            # on ignore celles déjà trouvées comme liens cliquables.
            for url, kind in dict.fromkeys(found):
                if not any(url in known for known in clickable):
                    links.append({"page": number, "text": url, "url": url,
                                  "type": kind, "rect": None, "context": ""})
    return links


def read_table(table, document, page_number, links):
    """Transforme un tableau Docling en lignes lisibles par le modèle de langage.

    Renvoie un dictionnaire :
      header : noms des colonnes ;
      rows   : valeurs de chaque ligne (pour afficher un tableau pandas) ;
      lines  : une phrase par ligne, du type « Colonne: valeur | Colonne: valeur ».
               Chaque ligne reste compréhensible seule, et l'adresse d'un lien cliquable
               placé dans une case est écrite à côté de sa valeur.
    """
    grid = table.data.grid                      # les cases fusionnées sont répétées
    if not grid:
        return None
    # les lignes d'en-tête sont signalées par Docling ; sinon on prend la première
    # Combien de lignes d'en-tête ? Docling les signale ; sinon on prend la première ligne.
    n_header = 0
    while n_header < len(grid) and any(c.column_header for c in grid[n_header]):
        n_header += 1
    n_header = n_header or 1
    header = []
    for j in range(len(grid[0])):
        names = dict.fromkeys(clean(grid[i][j].text) for i in range(n_header))
        header.append(" / ".join(n for n in names if n) or f"Colonne {j + 1}")

    # Docling mesure les positions depuis le BAS de la page, PyMuPDF depuis le HAUT :
    # on garde la hauteur de la page pour convertir.
    height = document.pages[page_number].size.height
    rows, lines = [], []
    for cells in grid[n_header:]:
        row = [clean(c.text) for c in cells]
        values = list(row)
        added = set()                           # une case fusionnée est répétée : un lien n'est ajouté qu'une fois
        for j, cell in enumerate(cells):
            if cell.bbox is None:
                continue
            # Position de la case, convertie dans le repère de PyMuPDF, puis agrandie de 3 points de marge.
            box = cell.bbox.to_top_left_origin(page_height=height)
            area = pymupdf.Rect(box.l, box.t, box.r, box.b) + (-3, -3, 3, 3)
            # Un lien appartient à cette case si le centre de sa zone tombe à l'intérieur.
            for link in links:
                if link["page"] != page_number or link["rect"] is None:
                    continue
                rect = pymupdf.Rect(link["rect"])
                if area.contains((rect.tl + rect.br) / 2):
                    link["context"] = " | ".join(row[:2])
                    if link["url"] not in added and link["url"] not in values[j]:
                        values[j] += f" ({link['url']})"
                        added.add(link["url"])
        # row = valeurs brutes (affichage) ; values = valeurs complétées par les liens (texte lu par le modèle).
        rows.append(row)
        lines.append(" | ".join(f"{h}: {v}" for h, v in zip(header, values)))
    if not rows:                                # tableau d'une seule ligne
        rows, lines = [header], [" | ".join(header)]
        header = [f"Colonne {j + 1}" for j in range(len(rows[0]))]
    return {"page": page_number, "header": header, "rows": rows, "lines": lines}


def extract_document(pdf, ocr_mode="auto"):
    """Fonction principale : extrait le texte, les tableaux et les liens d'un PDF.

    pdf : chemin du fichier OU contenu en octets (cas de l'application web).
    Retourne {"pages": [...], "tables": [...], "links": [...]} (voir le début du fichier).
    """
    # pdf = chemin du fichier, ou contenu en octets
    if isinstance(pdf, bytes):
        data = pdf
    else:
        with open(pdf, "rb") as f:
            data = f.read()
    # Docling lit la mise en page ; PyMuPDF lit les liens.
    document = convert(data, ocr_mode)
    links = extract_links(data)
    # Un paragraphe de texte par élément, rangés page par page.
    texts = {number: [] for number in document.pages}
    tables = []
    # Docling parcourt le document élément par élément (titres, paragraphes, tableaux, listes...).
    for item, _ in document.iterate_items(traverse_pictures=True):
        if not item.prov:
            continue
        number = item.prov[0].page_no
        if isinstance(item, TableItem):
            # Un tableau est transformé en lignes lisibles (voir read_table).
            table = read_table(item, document, number, links)
            if table:
                tables.append(table)
        elif isinstance(item, TextItem):
            # Un paragraphe est rangé dans la page correspondante.
            texts[number].append(item.text)

    # Le texte d'une page = tous ses paragraphes mis bout à bout.
    pages = [{"page": n, "text": clean(" ".join(t))} for n, t in sorted(texts.items())]
    # Si rien n'a été trouvé, un message clair vaut mieux qu'un index vide.
    if not any(p["text"] for p in pages) and not tables:
        raise ValueError("Rien n'a été extrait. Essayez ocr_mode='force'.")
    return {"pages": pages, "tables": tables, "links": links}

# ---------------------------------------------------------------- pages web
def extract_html(data):
    """Même chose pour une PAGE WEB (octets du fichier HTML) : renvoie le même format que extract_document.

    Une page web n'a ni pages ni tableaux ici : tout le texte est mis en « page 1 »
    et les adresses trouvées dans le texte deviennent des liens.
    """
    # texte d'une page web (même format que extract_document)
    try:
        # Méthode 1 : Docling sait lire le HTML.
        converter = DocumentConverter()
        doc = converter.convert(DocumentStream(name="page.html", stream=io.BytesIO(data))).document
        text = clean(doc.export_to_markdown())
    except Exception:
        # Méthode 2 (secours si Docling échoue) : on retire à la main les scripts, les styles et les balises.
        raw = data.decode("utf-8", errors="ignore")
        raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
        text = clean(html.unescape(re.sub(r"<[^>]+>", " ", raw)))
    if not text:
        raise ValueError("Aucun texte trouvé sur cette page.")
    links = [{"page": 1, "text": u, "url": u, "type": "web", "rect": None, "context": ""}
             for u in dict.fromkeys(u.rstrip(".,;:!?)") for u in re.findall(URL, text))]
    return {"pages": [{"page": 1, "text": text}], "tables": [], "links": links}


def fetch_url(url, timeout=30):
    """Télécharge une adresse web. Renvoie (contenu en octets, est_un_pdf).
    timeout : durée maximale d'attente, en secondes.
    """
    # télécharge une URL ; renvoie (octets, est_un_pdf)
    # On se présente comme un navigateur : certains sites refusent les programmes.
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read()
        # C'est un PDF si le serveur l'annonce ou si le fichier commence par « %PDF ».
        is_pdf = "pdf" in response.headers.get("Content-Type", "") or data[:4] == b"%PDF"
    return data, is_pdf
