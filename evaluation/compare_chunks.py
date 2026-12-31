"""Compare chunk sizes fairly, using the development questions.

Bigger chunks hold more text, so "top 5" would give them an unfair advantage.
Instead, every size gets the same reading budget: about 750 words, which is
roughly what five 150-word chunks would hold.

This makes new embeddings for every size, so the first run is slow.
Run it with: python -m evaluation.compare_chunks
"""

from pathlib import Path

from evaluation.check_search import contains_answer, load_questions
from rag.chunking import load_pdf, make_chunks
from rag.document import Document, search
from rag.embeddings import load_vectors, rerank_search, semantic_search
from rag.errors import RagError, run
from rag.settings import PAPERS_FOLDER

WORD_BUDGET = 750
SIZES = [75, 100, 150, 200, 250]


def found_in_budget(results, answers, budget=WORD_BUDGET):
    """Return True if an accepted answer appears before the budget runs out.

    Parameters:
        results: search results, as (score, title, sentence, text) tuples
        answers: list of accepted answers
        budget: the most words we would send to the AI

    Variables:
        used: how many words we have read so far
    """
    used = 0
    for position, (score, title, sentence, text) in enumerate(results):
        used += len(text.split())
        if used > budget and position > 0:   # always read at least one chunk
            return False
        if contains_answer(text, answers):
            return True
    return False


def old_chunks(path, pages, size=150, overlap=30):
    """Our first way of chunking, which cut every `size` words. Kept to compare."""
    documents = []
    for number, text in pages:
        words = text.split()
        for start in range(0, len(words), size - overlap):
            chunk = " ".join(words[start:start + size])
            documents.append(Document(f"{path}, page {number}", chunk))
    return documents


def score_chunks(name, chunks, questions):
    """Return a row of text saying how many questions each search method gets right for these chunks."""
    vectors = load_vectors(chunks)
    methods = {
        "BM25": lambda question: search(chunks, question),
        "Meaning": lambda question: semantic_search(chunks, vectors, question),
        "Rerank": lambda question: rerank_search(chunks, vectors, question),
    }
    row = f"{name:<10}{len(chunks):>7}"
    for method in methods.values():
        passed = sum(found_in_budget(method(question), answers) for question, answers in questions)
        row += f"{passed:>9}"
    return row


def main():
    """Score every chunk size and print a table."""
    questions = load_questions("dev")
    # Read each PDF once, then chunk the same text in different ways
    papers = [(path, load_pdf(path)) for path in sorted(Path(PAPERS_FOLDER).glob("*.pdf"))]
    if not papers:
        raise RagError(f"No PDFs found in the {PAPERS_FOLDER} folder.")

    rows = [score_chunks("old 150", [c for path, pages in papers for c in old_chunks(path, pages)], questions)]
    for size in SIZES:
        overlap = size // 5   # repeat about 20% each time
        chunks = [c for path, pages in papers for c in make_chunks(path, pages, size, overlap)]
        rows.append(score_chunks(f"new {size}", chunks, questions))

    print(f"\nQuestions right, out of {len(questions)}, with {WORD_BUDGET} words to read:")
    print(f"{'Chunks':<10}{'Count':>7}{'BM25':>9}{'Meaning':>9}{'Rerank':>9}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    run(main)
