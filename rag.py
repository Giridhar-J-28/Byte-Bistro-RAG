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

# CHUNKING
# All the text is split and divided into chunks so that we can further embed them

chunks = []
main = Path("Handbook.md").read_text()
for p in main.split("\n\n"):
    if p.strip():
        chunks.append(p.strip())

# Embedding (Converting chunks into vector)

chunk_vec = embed(chunks)

# Searching
# Using cosine similarity
def retrive_ids(question, k = 3):
    q = embed([question])[0]
    scores = chunk_vec @ q /(np.linalg.norm(chunk_vec, axis = 1) * np.linalg.norm(q))
    return np.argsort(scores)[::-1][:k]


def retrive(question, k= 3):
    top = []
    for i in retrive_ids(question, k):
        top.append(chunks[i])
    return top

# CALLING THE LLM
if __name__ == "__main__":
    while True:
        question = input("Ask: ") 
        context = "\n\n".join(retrive(question))
        print(context)
        prompt = f""" Ans the Question using context below.
    If ans not in context, say "IDK".
    Ans in one short sentence.
    Copy numbers exactly from the context.

    Context:
    {context}

    Question: {question}

    """

        print("\n" + ask_llm(prompt) + "\n")