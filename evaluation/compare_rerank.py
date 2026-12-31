"""Try different ways of reranking, using the development questions.

Two ideas to test:
1. Let the reranker read more chunks, so fewer right ones are left out.
2. Blend the reranker's order with Meaning's order, so one bad judgment from
   the reranker can't bury a chunk that Meaning liked.

python -m evaluation.compare_rerank         use our current, small reranker
python -m evaluation.compare_rerank --big   use a larger, slower one (over 1 GB to download)
"""

import sys

from evaluation.check_search import contains_answer, load_questions
from rag.chunking import load_papers
from rag.document import search
from rag.embeddings import get_reranker, load_model, load_vectors, semantic_search
from rag.errors import run
from rag.settings import PAPERS_FOLDER, TOP

SIZES = [10, 20, 40]   # how many chunks to take from each search
BIG_MODEL = "BAAI/bge-reranker-base"

# The embedding model's makers suggest adding this to short questions
INSTRUCTION = "Represent this sentence for searching relevant passages: "


def ranks(results):
    """Return a dictionary of chunk text -> position in the results."""
    return {text: rank for rank, (score, title, sentence, text) in enumerate(results, start=1)}


def answer_in(texts, answers):
    """Return True if any of these chunks contains a right answer."""
    return any(contains_answer(text, answers) for text in texts)


def rerank_orders(question, bm25, meaning, scores, size):
    """Order the candidates two ways: by reranker only, and blended.

    Parameters:
        bm25, meaning: chunk text -> rank in that search
        scores: chunk text -> the reranker's score
        size: how many chunks to take from each search

    Returns:
        two lists of chunk texts, best first
    """
    pool = [text for text in scores
            if bm25.get(text, 10**6) <= size or meaning.get(text, 10**6) <= size]
    by_rerank = sorted(pool, key=lambda text: scores[text], reverse=True)
    place = {text: rank for rank, text in enumerate(by_rerank, start=1)}
    # The same rank-blending formula as hybrid_search
    blended = sorted(pool, key=lambda text: 1 / (60 + place[text]) + 1 / (60 + meaning[text]), reverse=True)
    return by_rerank, blended


def main():
    """Score every way of reranking and print the results."""
    judge = load_model("CrossEncoder", BIG_MODEL) if "--big" in sys.argv else get_reranker()
    chunks = load_papers(PAPERS_FOLDER)
    vectors = load_vectors(chunks)
    questions = load_questions("dev")
    passed = {}

    def record(name, texts, answers):
        """Add 1 to a method's score if a right answer is in its top chunks."""
        passed[name] = passed.get(name, 0) + answer_in(texts[:TOP], answers)

    for number, (question, answers) in enumerate(questions, start=1):
        print(f"\rQuestion {number} of {len(questions)}", end="", flush=True)
        bm25 = ranks(search(chunks, question))
        meaning = ranks(semantic_search(chunks, vectors, question))
        guided = ranks(semantic_search(chunks, vectors, INSTRUCTION + question))
        record("Meaning", list(meaning), answers)
        record("Meaning + instruction", list(guided), answers)

        # Score the largest pool once, then reuse the scores for smaller ones
        largest = max(SIZES)
        pool = [text for text in meaning if meaning[text] <= largest or bm25.get(text, 10**6) <= largest]
        scores = dict(zip(pool, judge.predict([(question, text) for text in pool])))
        for size in SIZES:
            by_rerank, blended = rerank_orders(question, bm25, meaning, scores, size)
            record(f"Rerank {size}", by_rerank, answers)
            record(f"Rerank {size} + Meaning", blended, answers)
            # The best any reranker could do with these candidates
            record(f"(limit for {size})", [text for text in by_rerank if contains_answer(text, answers)], answers)

    print(f"\n\nQuestions right, out of {len(questions)}:")
    for name, count in passed.items():
        print(f"{name:<24}{count:>3}")


if __name__ == "__main__":
    run(main)
