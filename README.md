# Byte Bistro RAG

A simple **Retrieval-Augmented Generation (RAG)** project built from scratch in Python. It answers questions about a fictional cafe's employee handbook using local AI models served by [Ollama](https://ollama.com). No API keys and no cloud: everything runs on your own machine.

## How It Works

1. **Chunking**: the handbook (`Handbook.md`) is split into paragraphs, one chunk per paragraph.
2. **Embedding**: each chunk is turned into a vector (a list of numbers) with the `nomic-embed-text` model.
3. **Retrieval**: your question is embedded too, and cosine similarity finds the chunks closest to it.
4. **Generation**: the matching chunks are sent with your question to the `qwen3:4b-instruct` chat model, which writes the answer.

## Tech Stack

- Python 3.14+
- [uv](https://docs.astral.sh/uv/) for package and environment management
- [Ollama](https://ollama.com) for running models locally
- `numpy` for the vector math
- `requests` for calling the Ollama API

## Getting Started

### Prerequisites

- [Ollama](https://ollama.com/download) installed and running
- [uv](https://docs.astral.sh/uv/getting-started/installation/) installed

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Giridhar-J-28/RAG.git
   cd RAG
   ```

2. Pull the models:
   ```bash
   ollama pull nomic-embed-text
   ollama pull qwen3:4b-instruct
   ```

3. Install dependencies:
   ```bash
   uv sync
   ```

4. Run the project:
   ```bash
   uv run rag.py
   ```

## Project Structure

```
RAG/
├── rag.py           # Chunking, embedding, retrieval and LLM calls
├── Handbook.md      # Knowledge base (Byte Bistro employee handbook)
├── pyproject.toml   # Project config and dependencies
├── uv.lock          # Locked dependency versions
└── README.md
```

## What I Learned

- What chunking is and why smaller chunks give more precise matches
- How embeddings turn text into vectors
- How cosine similarity is used to find the most relevant chunks
- How to call a local LLM through the Ollama REST API
