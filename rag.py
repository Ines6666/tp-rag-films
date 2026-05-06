import os
import json
import numpy as np
import faiss
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

print("DEBUT RAG")

load_dotenv()

INDEX_PATH = "index/films.index"
META_PATH = "index/films_metadata.json"
MODEL_NAME = "all-MiniLM-L6-v2"

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if GROQ_API_KEY is None:
    print("Erreur : ajoute ta clé GROQ_API_KEY dans le fichier .env")
    exit()

print("CHARGEMENT INDEX")

index = faiss.read_index(INDEX_PATH)

with open(META_PATH, "r", encoding="utf-8") as f:
    documents = json.load(f)

print("CHARGEMENT MODELE")

modele = SentenceTransformer(MODEL_NAME)

print("RAG PRET")

while True:
    question = input("\nPose ta question ou écris quit pour quitter : ")

    if question.lower() in ["quit", "exit", "q"]:
        print("Au revoir !")
        break

    vecteur_question = modele.encode([question])
    vecteur_question = np.array(vecteur_question).astype("float32")

    distances, indices = index.search(vecteur_question, 3)

    contexte = ""
    sources = []

    for indice in indices[0]:
        doc = documents[indice]
        contexte += doc["contenu"] + "\n\n"
        sources.append(doc["metadata"]["titre"])

    print("ENVOI A GROQ")

    client = Groq(api_key=GROQ_API_KEY)

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "system",
                "content": """
Tu es un assistant de recommandation de films.
Tu dois répondre uniquement avec les films présents dans le contexte.
Si tu ne trouves pas l'information, dis : Je ne trouve pas cette information dans ma base.
Réponds en français.
Cite les titres des films et leurs notes si disponibles.
"""
            },
            {
                "role": "user",
                "content": f"""
Question :
{question}

Contexte :
{contexte}

Réponds avec une recommandation claire.
"""
            }
        ],
        temperature=0.2,
        max_tokens=500
    )

    print("\nREPONSE :\n")
    print(response.choices[0].message.content)

    print("\nSOURCES :")
    for source in sources:
        print("-", source)