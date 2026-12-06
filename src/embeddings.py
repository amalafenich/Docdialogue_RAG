"""Embeddings : transformer un texte en une liste de nombres (un « vecteur »).

Deux textes qui ont le MÊME SENS donnent des vecteurs PROCHES, même avec des mots différents.
C'est ce qui permet de retrouver un passage pertinent sans que les mots de la question
y figurent exactement.
"""
from sentence_transformers import SentenceTransformer

# Modèle multilingue (français, anglais...) de la famille « E5 ».
MODEL_NAME = "intfloat/multilingual-e5-small"
# Le modèle est chargé UNE seule fois (au premier besoin), puis gardé en mémoire dans cette variable.
_model = None


def model():
    """Retourne le modèle d'embeddings, en le chargeant si besoin.
    On essaie d'abord le cache local (rapide, sans Internet) ; sinon on le télécharge.
    """
    global _model
    if _model is None:
        try:   # modèle déjà téléchargé : pas de connexion à Hugging Face
            _model = SentenceTransformer(MODEL_NAME, local_files_only=True)
        except Exception:
            _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_passages(texts):
    """Vecteurs d'une liste de passages. Le modèle E5 exige le préfixe « passage: » devant chaque document.
    normalize_embeddings=True : vecteurs de longueur 1, ce qui rend la comparaison « cosinus » exacte.
    """
    return model().encode([f"passage: {t}" for t in texts], normalize_embeddings=True)


def embed_query(text):
    """Vecteur d'une QUESTION. Le modèle E5 exige le préfixe « query: » devant une question."""
    return model().encode(f"query: {text}", normalize_embeddings=True)
