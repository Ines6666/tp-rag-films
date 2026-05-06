# TP RAG - Système de recommandation de films

## Description

Ce projet consiste à construire un système RAG (Retrieval-Augmented Generation) permettant de recommander des films à partir d’un dataset TMDB.

Le système utilise :
- FAISS pour la recherche sémantique
- SentenceTransformers pour les embeddings
- Groq API avec Llama 3.1 pour la génération de réponses



## Technologies utilisées

- Python
- Pandas
- NumPy
- FAISS
- SentenceTransformers
- Groq API
- Llama 3.1
- VS Code



## Structure du projet

TP_RAG_FILMS/

├── data/
│ └── tmdb_5000_movies.csv

├── index/
│ ├── films.index
│ └── films_metadata.json

├── indexation.py
├── rag.py
├── requirements.txt
├── README.md
└── compte_rendu.md



## Installation

Créer l’environnement virtuel :

bash
python -m venv venv


Activer l’environnement :

bash
venv\Scripts\activate


Installer les dépendances :


pip install -r requirements.txt




## Création de l’index FAISS

Lancer :


python indexation.py




## Lancement du système RAG

Lancer :


python rag.py




## Exemple de question

Je cherche un film de science-fiction