import duckdb
import numpy as np
from sentence_transformers import SentenceTransformer

# Load embedding model (same as before)
model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

# Connect to database
conn = duckdb.connect('documents.db')

# Your query in German
query = "Wie lange läuft der Vertrag?"
print(f"Query: {query}")

# Convert query to embedding
query_embedding = model.encode(query)

# Get all documents and embeddings from database
documents = conn.execute("SELECT id, text, embedding FROM documents").fetchall()

# Calculate cosine similarity
def cosine_similarity(a, b):
    """Calculate cosine similarity between two vectors"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Find most similar document
best_score = -1
best_doc = None

for doc_id, text, embedding_list in documents:
    embedding = np.array(embedding_list)
    score = cosine_similarity(query_embedding, embedding)
    print(f"  Doc {doc_id}: score {score:.4f}")
    
    if score > best_score:
        best_score = score
        best_doc = (doc_id, text)

print(f"\n✓ Best match (score: {best_score:.4f}):")
print(f"  Doc {best_doc[0]}: {best_doc[1]}")

conn.close()