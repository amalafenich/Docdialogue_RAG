# Chatbot PDF avec RAG

Posez des questions à vos PDF (et pages web) : **le texte**, les **tableaux** et les **liens** sont extraits, indexés, puis un modèle local (Ollama) répond avec ses sources.


## Fonctionnement

![Schéma du fonctionnement de DocDialogue](docs/schema_rag.svg)

## Structure

```
data/
  sample_documents/     PDF d'exemple (projetsFM.pdf)
notebooks/
  rag_pdf_complet_documente.ipynb  UN SEUL notebook : toutes les étapes, et il crée le dossier src/ et l'application
src/
  pdf_loader.py         extraction : texte, tableaux, liens, OCR (PDF et pages web)
  chunking.py           découpage en passages, tableaux et liens, statistiques BM25
  embeddings.py         modèle d'embeddings multilingual-e5-small
  vector_store.py       index ChromaDB (sur disque)
  retriever.py          recherche hybride (embeddings + BM25) et choix du contexte
  llm.py                réponse avec Ollama (affichage progressif)
  rag_pipeline.py       assemble le tout : contexte -> réponse
  storage.py            sauvegarde des discussions et des documents
app/
  streamlit_app.py      interface web
requirements.txt
```

## Installation

```
pip install -r requirements.txt
ollama pull qwen2.5:3b
```

## Utilisation

1. **Notebook** : ouvrir `notebooks/rag_pdf_complet_documente.ipynb` et exécuter les cellules dans l'ordre (il régénère `src/` et `app/`).
2. **Application** (depuis ce dossier, Ollama ouvert) :

```
python -m streamlit run app/streamlit_app.py
```

Les données sont enregistrées dans `data/app_data/`.

