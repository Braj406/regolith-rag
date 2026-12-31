"""Explain why Rerank misses each development question it gets wrong.

For every miss, this finds the best-ranked chunk that holds a right answer and
works out which step lost it:

NOT FOUND   neither BM25 nor Meaning had it in their top 20, so the reranker
            never got to read it. Fix: better search.
RANKED LOW  the reranker read it but put it below 5th. Fix: better reranking,
            or a clearer question.

Run it with: python -m evaluation.diagnose_misses
"""

import re

from evaluation.check_search import contains_answer, load_questions
from rag.chunking import load_papers
from rag.document import search
from rag.embeddings import load_vectors, rerank_search, semantic_search
from rag.errors import run
from rag.settings import CANDIDATES, PAPERS_FOLDER, TOP


def best_rank(results, answers):
    """Return the position of the first result with a right answer, or None."""
    for rank, (score, title, sentence, text) in enumerate(results, start=1):
        if contains_answer(text, answers):
            return rank
    return None


def looks_like_table(text):
    """Guess whether a chunk is mostly a table: lots of its words are numbers."""
    words = text.split()
    numbers = [word for word in words if re.search(r"\d", word)]
    return len(numbers) / len(words) > 0.3


def main():
    """Print every miss, with the step that lost it."""
    chunks = load_papers(PAPERS_FOLDER)
    vectors = load_vectors(chunks)
    questions = load_questions("dev")
    counts = {"NOT FOUND": 0, "RANKED LOW": 0}
    tables = 0

    for question, answers in questions:
        reranked = rerank_search(chunks, vectors, question, candidates=CANDIDATES)
        rerank_rank = best_rank(reranked, answers)
        if rerank_rank and rerank_rank <= TOP:
            continue   # we got this one right

        reason = "RANKED LOW" if rerank_rank else "NOT FOUND"
        counts[reason] += 1
        right = [chunk for chunk in chunks if contains_answer(chunk.text, answers)]
        if not right:
            print(f"\nWARNING, the answer isn't in any chunk: {question}")
            continue
        in_table = all(looks_like_table(chunk.text) for chunk in right)
        tables += in_table

        print(f"\n{reason}: {question}")
        print(f"   ranks: BM25 {best_rank(search(chunks, question), answers)}, "
              f"Meaning {best_rank(semantic_search(chunks, vectors, question), answers)}, "
              f"Rerank {rerank_rank}")
        print(f"   answer: {answers[0]}   (in {right[0].title}{', TABLE' if in_table else ''})")
        print(f"   picked instead: {reranked[0][1]}: {reranked[0][2][:150]}")

    print(f"\nMissed {sum(counts.values())} of {len(questions)}: {counts}, only in a table: {tables}")


if __name__ == "__main__":
    run(main)
