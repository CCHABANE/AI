"""
Category: 02_nlp_transformers
File: semantic_retrieval_flan_t5.py
Description: Minimal Retrieval-Augmented Generation (RAG) demo combining
all-MiniLM-L6-v2 semantic retrieval with google/flan-t5-base answer generation.
"""

import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


documents = [
    "The University of Batna offers computer science programs.",
    "Students must register before the beginning of the academic year.",
    "Computer science students study programming, algorithms, databases, and artificial intelligence.",
    "The university library is open from 8 AM to 6 PM.",
]
question = "What subjects do computer science students study?"

# 1. Semantic retrieval with Sentence-Transformers
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
document_embeddings = embedding_model.encode(documents)
question_embedding = embedding_model.encode(question)

scores = cosine_similarity(
    question_embedding.reshape(1, -1),
    document_embeddings,
)[0]

print("Similarity scores:")
for doc, score in zip(documents, scores):
    print(f"  {score:.4f} -> {doc}")

best_index = int(scores.argmax())
context = documents[best_index]
print(f"\nBest retrieved context: {context}")

# 2. Answer generation conditioned on retrieved context with Flan-T5
model_name = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
model.eval()

prompt = f"Answer the question based on the context.\nContext: {context}\nQuestion: {question}"
inputs = tokenizer(prompt, return_tensors="pt")

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=40)

answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"Generated answer: {answer}")
