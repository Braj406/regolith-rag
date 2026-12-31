"""Settings used across the project, kept in one place so they always agree."""

# Folders, all inside the project folder
PAPERS_FOLDER = "papers"     # the PDFs to search
CACHE_FOLDER = "cache"       # saved embeddings
RESULTS_FOLDER = "results"   # saved AI answers and grades
QUESTIONS_FILE = "evaluation/questions.json"

# Chunking. 150 words scored best in evaluation/compare_chunks.py
CHUNK_SIZE = 150      # the most words in a chunk
CHUNK_OVERLAP = 30    # the most words repeated from the chunk before
MIN_CHUNK_WORDS = 30  # a leftover shorter than this joins the chunk before it

# Search
CANDIDATES = 20   # how many chunks each search passes to the reranker
TOP = 5           # how many chunks we send to the AI

# Models
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
AI_MODEL = "gemini-3.5-flash-lite"