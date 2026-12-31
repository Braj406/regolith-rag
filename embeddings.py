"""Search by meaning, using embeddings and cosine similarity"""

import hashlib             # for the fingerprint in load_vectors
from pathlib import Path   # for working with files and folders

import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

from document import search

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")


def load_vectors(documents, folder="cache"):
    """Return one embedding per document, reusing saved ones if nothing changed.

    Parameters:
        documents: the list of Documents to embed
        folder: where the saved embeddings are kept

    Variables:
        texts: the text of every document, in order
        fingerprint: a code that changes if any of the text changes
        path: the file holding the embeddings for exactly this text

    Returns:
        an array with one row of numbers per document, in the same order
    """
    texts = [document.text for document in documents]
    fingerprint = hashlib.sha256("\n".join(texts).encode()).hexdigest()[:16]
    path = Path(folder) / f"{fingerprint}.npy"

    if path.exists():
        print("Loading saved embeddings...")
        return np.load(path)

    print("Making embeddings (only needed when the papers change)...")
    vectors = model.encode(texts)
    path.parent.mkdir(exist_ok=True)
    np.save(path, vectors)
    return vectors


def cosine_similarity(a, b):
    """Measure how closely two embeddings point in the same direction.

    Parameters:
        a,b: two embeddings (lists of numbers of the same length)

    Returns:
        a number up to 1; higher means more similar
    """
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return np.dot(a,b) / denom

def semantic_search(documents, vectors, query):
    """Rank documents by how close their meaning is to the query

    Parameters:
        documents: the list of Documents to search
        vectors: one embedding per document, in the same order
        query: what the user searched for 
    
    Returns:
        a list of (score, title, best_sentence, text), highest score first
    """
    query_vector = model.encode(query)
    results = []
    for document, vector in zip(documents, vectors):
        score = cosine_similarity(query_vector,vector)
        results.append((score, document.title, document.best_sentence(query), document.text))
    return sorted(results, key = lambda item: item[0], reverse = True)

def hybrid_search(documents, vectors, query, k=60):
    """Combine keyword and meaning search using reciprocal rank fusion.

    Parameters:
        documents: the list of Documents to search
        vectors: one embedding per document, in the same order
        query: what the user searched for
        k: softens the advantage of the very top ranks

    Returns:
        a list of (score, title, best_sentence, text), highest score first
    """
    scores = {}   # (title, text) -> points so far
    items = {}    # (title, text) -> what to show in the results
    for ranking in [search(documents, query), semantic_search(documents, vectors, query)]:
        for rank, (score, title, sentence, text) in enumerate(ranking, start=1):
            key = (title, text)
            items[key] = (title, sentence, text)
            scores[key] = scores.get(key, 0) + 1 / (k + rank)
    results = [(scores[key], *items[key]) for key in scores]
    return sorted(results, key=lambda item: item[0], reverse=True)

def rerank_search(documents, vectors, query, candidates=10):
    """Let a second AI model pick the best chunks from both searches.

    Parameters:
        documents: the list of Documents to search
        vectors: one embedding per document, in the same order
        query: what the user searched for
        candidates: how many chunks to take from each search

    Returns:
        a list of (score, title, best_sentence, text), highest score first
    """
    items = {}   # a dictionary, so a chunk found by both is only kept once
    for ranking in [search(documents, query), semantic_search(documents, vectors, query)]:
        for score, title, sentence, text in ranking[:candidates]:
            items[(title, text)] = (title, sentence, text)
    items = list(items.values())

    # Pair the question with each chunk, so the reranker reads them together
    pairs = [(query, text) for title, sentence, text in items]
    scores = reranker.predict(pairs)
    results = [(score, *item) for score, item in zip(scores, items)]
    return sorted(results, key=lambda item: item[0], reverse=True)
    
if __name__ == "__main__":
    question = model.encode("How hot does MOXIE get?")
    texts = [
        "The gas is heated to 800C",
        "The rover landed in February 2021",
        "Dust covers the solar panels.",
    ]
    for text in texts:
        print(round(float(cosine_similarity(question, model.encode(text))),3), text)

    