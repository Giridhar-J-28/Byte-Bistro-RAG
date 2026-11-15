import requests
import numpy as np
from pathlib import Path

# MODELING

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"

def embed(text): # Sending request to the embed model
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL,"input": text}) # All the texts are first converted into numbers.
    return np.array(r.json()["embeddings"])

def ask_llm(prompt):
    a = requests.post(f"{OLLAMA}/api/chat", json={"model": CHAT_MODEL, "stream": False, "messages": [{"role": "user","content":prompt}]})
    return a.json()["message"]["content"]

# print(embed("What is the capital of India?"))
# print(ask_llm("What is the capital of India?"))

# CHUNKING
# All the text is split and divided into chunks so that we can further embed them

chunks = []
main = Path("Handbook.md").read_text()
for p in main.split("\n\n"):
    if p.strip():
        chunks.append(p.strip())

# Embedding (Converting chunks into vector)

chunk_vec = embed(chunks)
# print(f"Indexed {len(chunks)} chunks\n") # 11 all the sentances in cluding the title we get the O/P 11.

# Searching
# Using cosine similarity
def retrive(question, k = 3):
    q = embed([question])[0]
    scores = chunk_vec @ q /(np.linalg.norm(chunk_vec, axis = 1) * np.linalg.norm(q))
    top = []
    for i in np.argsort(scores)[::-1][:k]:
        top.append(chunks[i])
    return top

# CALLING THE LLM

while True:
    question = input("Ask: ") 
    context = "\n\n".join(retrive(question))
    print(context)
    prompt = f""" Ans the Q using context below.
If ans not in context, say "IDK".

Context:
{context}

Question: {question}

"""

    print("\n" + ask_llm(prompt) + "\n")