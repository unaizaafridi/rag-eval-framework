import duckdb
import numpy as np
from sentence_transformers import SentenceTransformer
import requests
import json

# Load embedding model
model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

# Connect to database
conn = duckdb.connect('documents.db')

# Your query in German
query = "Wie lange läuft der Vertrag?"
print(f"Query: {query}\n")

# Step 1: Retrieve 
query_embedding = model.encode(query)
documents = conn.execute("SELECT id, text, embedding FROM documents").fetchall()

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

best_score = -1
best_doc = None

for doc_id, text, embedding_list in documents:
    embedding = np.array(embedding_list)
    score = cosine_similarity(query_embedding, embedding)
    if score > best_score:
        best_score = score
        best_doc = text

print(f"✓ Retrieved document: {best_doc}\n")

# Step 2: Generate answer using LLM (Ollama - local)
prompt = f"""You are a helpful assistant. Answer the question based on the document.

Document: {best_doc}

Question: {query}

Answer:"""

print("Sending to LLM...\n")

# Call Ollama API (running locally on http://localhost:11434)
response = requests.post(
    'http://localhost:11434/api/generate',
    json={
        'model': 'mistral',
        'prompt': prompt,
        'stream': False,
    }
)

if response.status_code == 200:
    result = response.json()
    answer = result['response']
    print(f"✓ LLM Answer:\n{answer}")
else:
    print(f"Error: {response.status_code}")
    print("Make sure Ollama is running: ollama serve")

conn.close()