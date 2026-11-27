# Byte Bistro RAG

A simple **Retrieval-Augmented Generation (RAG)** project built from scratch in Python. It answers questions about a fictional cafe's employee handbook using local AI models served by Ollama. No API keys and no cloud: everything runs on the machine locally.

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
- `pandas` for the evaluation script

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

5. Run the evaluation (optional, takes a few minutes):
   ```bash
   uv run eval.py "short note about what you changed"
   ```
   The scores are printed, and one row is added to `results.csv`.

## Project Structure

```
RAG/
├── rag.py           # Chunking, embedding, retrieval and LLM calls
├── eval.py          # Evaluation: retrieval scores, IDK checks, LLM-as-judge
├── questions.json   # 47 test questions with expected answers
├── results.csv      # Score history, one row per eval run
├── Handbook.md      # Knowledge base (Byte Bistro employee handbook)
├── pyproject.toml   # Project config and dependencies
├── uv.lock          # Locked dependency versions
└── README.md
```

## Evaluation

To know whether a change actually makes the bot better, `eval.py` tests it on 47 questions from `questions.json`:

- **40 answerable** questions: the answer is in the handbook.
- **7 unanswerable** questions: the answer is not in the handbook, so the bot should say "IDK" instead of making something up.

It measures three things:

| Metric | What it checks | Ideal |
|---|---|---|
| **hit@1 / hit@3 / MRR** | Did retrieval find the right paragraph (ranked #1 / in the top 3)? | 1.0 |
| **IDK on unanswerable** | When the answer is *not* in the handbook, does the bot admit it? | 1.0 |
| **IDK on answerable** | When the answer *is* in the handbook, does the bot wrongly give up? | 0.0 |
| **Correct on answerable** | Is the answer actually right? Checked by the LLM itself acting as a judge. | 1.0 |
| **Overall correct** | Correct answers plus correct IDKs, out of all 47 | 1.0 |

### Results

Retrieval was strong from the start (hit@3 = 1.0, so the right paragraph was always sent to the model), so all the improvements came from the prompt:

| Change | Correct on answerable | IDK on answerable | Overall correct |
|---|---|---|---|
| Baseline prompt | 0.900 | 0.025 | **0.915** |
| + "Answer in one short sentence." | 0.950 | 0.000 | **0.957** |
| + "Copy numbers exactly from the context." | 0.975 | 0.000 | **0.979** |

"IDK on unanswerable" stayed at **1.0** in every run, so the bot never made up an answer.

What changed:
- **Short answers** fixed a question where the model talked itself into "IDK". It didn't link "house special" to "signature drink" until it was told to answer briefly.
- **The one remaining error** is a phone number that the 4B model sometimes copies wrong inside a longer sentence (e.g. 512-551-0199 instead of 512-555-0199). The "copy numbers exactly" rule didn't fully fix it, so the next thing to try is a larger model.

Notes: each score comes from a single run, and the answers vary a little between runs (about ±1 question). The judge is also a small LLM, so it can occasionally be too strict or too lenient. Full history is in `results.csv`.

## What I Learned

- What chunking is and why smaller chunks give more precise matches
- How embeddings turn text into vectors
- How cosine similarity is used to find the most relevant chunks
- How to call a local LLM through the Ollama REST API
- How to evaluate a RAG system: test retrieval and generation separately to see where errors come from
- How to use an LLM as a judge, and why it needs strict rules (long answers easily fool it)
- How small prompt changes can be measured instead of guessed
