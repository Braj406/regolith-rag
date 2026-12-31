"""Search by meaning, and combine it with keyword search.

semantic_search   compares meanings, using embeddings and cosine similarity
hybrid_search     blends the keyword and meaning rankings
rerank_search     lets a second model pick the best chunks from both (our best)
"""

import hashlib             # for the fingerprint in load_vectors
from functools import lru_cache
from pathlib import Path   # for working with files and folders

import numpy as np

from rag.document import search
from rag.errors import RagError
from rag.settings import CACHE_FOLDER, CANDIDATES, EMBEDDING_MODEL, RERANK_MODEL


def load_model(kind, name):
    """Load one AI model, which is downloaded the first time.

    Parameters:
        kind: "SentenceTransformer" for embeddings, "CrossEncoder" for reranking
        name: the model's name on Hugging Face
    """
    # Imported here because it is slow, and not every program needs a model
    import sentence_transformers
    try:
        return getattr(sentence_transformers, kind)(name)
    except OSError as error:   # what the library raises when it can't download
        raise RagError(f"Couldn't load the model {name}. The first time, it needs internet "
                       f"to download. Details: {error}") from error


@lru_cache   # remembers the result, so each model is only loaded once
def get_embedder():
    """Return the model that turns text into embeddings."""
    return load_model("SentenceTransformer", EMBEDDING_MODEL)


@lru_cache
def get_reranker():
    """Return the model that scores how well a chunk answers a question."""
    return load_model("CrossEncoder", RERANK_MODEL)


def load_vectors(documents, folder=CACHE_FOLDER):
    """Return one embedding per document, reusing saved ones if nothing changed.

    Parameters:
        documents: the list of Documents to embed
        folder: where the saved embeddings are kept

    Variables:
        texts: the text of every document, in order
        fingerprint: a code that changes if the text or the model changes
        path: the file holding the embeddings for exactly this text

    Returns:
        an array with one row of numbers per document, in the same order
    """
    texts = [document.text for document in documents]
    fingerprint = hashlib.sha256("\n".join([EMBEDDING_MODEL, *texts]).encode()).hexdigest()[:16]
    path = Path(folder) / f"{fingerprint}.npy"

    if path.exists():
        try:
            vectors = np.load(path)
            if len(vectors) == len(documents):
                print("Loading saved embeddings...")
                return vectors
        except (OSError, ValueError, EOFError):
            pass   # the file is damaged, so make the embeddings again
        print("The saved embeddings are damaged.")

    print("Making embeddings (only needed when the papers change)...")
    vectors = get_embedder().encode(texts)
    path.parent.mkdir(exist_ok=True)
    # Save under another name first, so stopping halfway can't leave a broken file
    unfinished = path.with_suffix(".tmp.npy")
    np.save(unfinished, vectors)
    unfinished.replace(path)
    return vectors


def cosine_similarity(a, b):
    """Measure how closely two embeddings point in the same direction.

    Parameters:
        a, b: two embeddings (lists of numbers of the same length)

    Returns:
        a number up to 1; higher means more similar
    """
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return np.dot(a, b) / denom


def semantic_search(documents, vectors, query):
    """Rank documents by how close their meaning is to the query.

    Parameters:
        documents: the list of Documents to search
        vectors: one embedding per document, in the same order
        query: what the user searched for

    Returns:
        a list of (score, title, best_sentence, text), highest score first
    """
    query_vector = get_embedder().encode(query)
    results = []
    for document, vector in zip(documents, vectors):
        score = cosine_similarity(query_vector, vector)
        results.append((score, document.title, document.best_sentence(query), document.text))
    return sorted(results, key=lambda item: item[0], reverse=True)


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


def rerank_search(documents, vectors, query, candidates=CANDIDATES):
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
    scores = get_reranker().predict(pairs)
    results = [(score, *item) for score, item in zip(scores, items)]
    return sorted(results, key=lambda item: item[0], reverse=True)
