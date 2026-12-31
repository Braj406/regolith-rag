# Regolith RAG

Ask questions about Mars research papers and get answers that cite their sources.
If the papers don't have the answer, it should say "I don't know" instead of guessing.

## How it works

PDFs -> chunks -> keyword search + meaning search -> reranking -> AI answer with citations

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_papers.py
```

Then create a file called `.env` containing `GEMINI_API_KEY=your-key`.
To use other PDFs, put them in the `papers` folder.

## Commands

Run these from the project folder.

| Command | What it does |
|---|---|
| `python main.py` | Ask questions |
| `python -m pytest` | Run the unit tests |
| `python -m evaluation.check_search` | Score the search methods |
| `python -m evaluation.check_answers ask` | Save AI answers, then use `grade` and `report` |
| `python -m evaluation.compare_chunks` | Compare chunk sizes |
| `python -m evaluation.compare_rerank` | Compare ways of reranking |
| `python -m evaluation.diagnose_misses` | Explain why search missed a question |
| `python -m evaluation.try_vision` | Test reading tables and figures from images |

## Folders

| Folder | What's inside |
|---|---|
| `rag/` | The core: reading PDFs, chunking, search, the prompt and the AI |
| `evaluation/` | Test questions, and programs that measure quality |
| `scripts/` | Downloads the papers |
| `tests/` | Unit tests |

All the settings, such as chunk size and models, are in `rag/settings.py`.
