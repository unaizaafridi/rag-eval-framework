import duckdb
import numpy as np
from sentence_transformers import SentenceTransformer
import requests

# Load embedding model
model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

# Connect to database
conn = duckdb.connect('documents.db')

# Test data: query + ground truth answer
test_data = {
    'question': "Wie lange läuft der Vertrag?",
    'ground_truth': "Der Vertrag läuft für ein Jahr und verlängert sich automatisch."
}

print(f"Question: {test_data['question']}")
print(f"Ground Truth: {test_data['ground_truth']}\n")

# Step 1: Retrieve document
query_embedding = model.encode(test_data['question'])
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

print(f"✓ Retrieved: {best_doc}")

# Step 2: Generate answer with LLM
prompt = f"""You are a helpful assistant. Answer the question based on the document.

Document: {best_doc}

Question: {test_data['question']}

Answer:"""

response = requests.post(
    'http://localhost:11434/api/generate',
    json={
        'model': 'mistral',
        'prompt': prompt,
        'stream': False,
    }
)

llm_answer = response.json()['response'].strip()
print(f"✓ Generated: {llm_answer}\n")

# Step 3: Evaluate with simple metrics (no API key needed)
print("Evaluating RAG quality...\n")

# Simple evaluation metrics
from difflib import SequenceMatcher

# 1. Faithfulness: Does the answer contain key words from the document?
document_words = set(best_doc.lower().split())
answer_words = set(llm_answer.lower().split())
overlap = document_words & answer_words
faithfulness_score = len(overlap) / len(answer_words) if answer_words else 0

# 2. Answer Relevancy: Does the answer match the ground truth?
similarity = SequenceMatcher(None, llm_answer.lower(), test_data['ground_truth'].lower()).ratio()

# 3. Retrieval Success: Did we retrieve the correct document?
retrieval_score = 1.0 if best_doc == test_data['ground_truth'] else best_score

print("✓ Evaluation Results:")
print(f"  Faithfulness: {faithfulness_score:.4f} (does answer use document words?)")
print(f"  Answer Similarity: {similarity:.4f} (how close to ground truth?)")
print(f"  Retrieval Score: {retrieval_score:.4f} (did we get the right document?)")
print(f"\n  Overall Score: {(faithfulness_score + similarity + retrieval_score) / 3:.4f}")

conn.close()