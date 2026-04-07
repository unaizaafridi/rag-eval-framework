from sentence_transformers import SentenceTransformer
import duckdb

# Load embedding model
model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

# Sample German text
texts = [
    "Der Vertrag wird ab dem 01. Januar 2025 gültig.",
    "Beide Parteien verpflichten sich zur Einhaltung der Vereinbarungen.",
    "Der Vertrag läuft für ein Jahr und verlängert sich automatisch."
]

# Create embeddings
embeddings = model.encode(texts)
print(f"Created {len(embeddings)} embeddings")

# Query
query = "Wie lange läuft der Vertrag?"
query_embedding = model.encode(query)

# Simple cosine similarity
import numpy as np
scores = [np.dot(query_embedding, e) for e in embeddings]
best_match_idx = np.argmax(scores)
print(f"Best match: {texts[best_match_idx]}")