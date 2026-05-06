print("DEBUT DU SCRIPT")

import os
import json
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

print("IMPORTS OK")

DATA_PATH = "data/tmdb_5000_movies.csv"
INDEX_PATH = "index/films.index"
META_PATH = "index/films_metadata.json"
MODEL_NAME = "all-MiniLM-L6-v2"

print("LECTURE CSV")

df = pd.read_csv(DATA_PATH)
print("CSV OK")
print("Nombre de lignes :", len(df))

df = df.dropna(subset=["title", "overview"])
df = df.head(100)

documents = []

print("PREPARATION DOCUMENTS")

for i, row in df.iterrows():
    titre = str(row["title"])
    resume = str(row["overview"])
    date = str(row.get("release_date", ""))
    note = str(row.get("vote_average", ""))
    langue = str(row.get("original_language", ""))

    contenu = f"""
Titre : {titre}
Date : {date}
Note : {note}/10
Langue : {langue}
Résumé : {resume}
"""

    documents.append({
        "contenu": contenu,
        "metadata": {
            "id": f"film_{i}",
            "titre": titre,
            "date": date,
            "note": note,
            "langue": langue,
            "source": "tmdb_5000_movies.csv"
        }
    })

print("Nombre de documents :", len(documents))

print("CHARGEMENT MODELE")
modele = SentenceTransformer(MODEL_NAME)

textes = [doc["contenu"] for doc in documents]

print("CREATION EMBEDDINGS")
vecteurs = modele.encode(textes, show_progress_bar=True)
vecteurs = np.array(vecteurs).astype("float32")

print("Dimension :", vecteurs.shape[1])

print("CREATION FAISS")
index = faiss.IndexFlatL2(vecteurs.shape[1])
index.add(vecteurs)

print("SAUVEGARDE")
os.makedirs("index", exist_ok=True)

faiss.write_index(index, INDEX_PATH)

with open(META_PATH, "w", encoding="utf-8") as f:
    json.dump(documents, f, ensure_ascii=False, indent=4)

print("Index FAISS sauvegardé avec succès.")