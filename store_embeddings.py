import duckdb
import numpy as np
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

# Sample German texts
texts = [
    "Der Vertrag wird ab dem 01. Januar 2025 gültig.",
    "Beide Parteien verpflichten sich zur Einhaltung der Vereinbarungen.",
    "Der Vertrag läuft für ein Jahr und verlängert sich automatisch."
]

# Create embeddings
embeddings = model.encode(texts)
print(f"Created {len(embeddings)} embeddings of size {embeddings[0].shape}")

# Connect to DuckDB (creates file if doesn't exist)
conn = duckdb.connect('documents.db')

# Create table
conn.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY,
        text VARCHAR,
        embedding FLOAT8[]
    )
""")

# Insert texts and embeddings
for i, (text, embedding) in enumerate(zip(texts, embeddings), 1):
    embedding_list = embedding.tolist()  # Convert to list
    conn.execute(
        "INSERT INTO documents (id, text, embedding) VALUES (?, ?, ?)",
        [i, text, embedding_list]
    )

conn.commit()
print("✓ Stored 3 documents in DuckDB")

# Retrieve and verify
result = conn.execute("SELECT id, text FROM documents").fetchall()
for id, text in result:
    print(f"  Doc {id}: {text[:50]}...")

conn.close()