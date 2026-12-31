"""Check whether search finds the right passage for each test question"""

from document import search
from read_pdf import load_papers
from embeddings import load_vectors, semantic_search, hybrid_search, rerank_search

# Each pair is (question, words the right chunk must contain).
# Use a list when more than one answer is correct.
QUESTIONS = [
    ("How much oxygen did MOXIE make per hour?", "6 to 8 g"),
    ("What was the first ISRU flight experiment?", "mission was cancelled"),
    ("How much oxygen does a Mars ascent vehicle need?", "31 tons"),
    ("How many times did MOXIE run in 2021?", "seven times"),
    ("Why did MIP never fly?", "never flown"),
    ("How hot does MOXIE get?", "800°C"),
    ("What keeps dust out of MOXIE?", "HEPA"),
    ("How thin is the air on Mars?", "mbar"),
    ("How heavy is the oxygen a crew needs to get home?", "31 tons"),
    ("How much bigger would a full-size system need to be?", "several hundred times"),

    # Harder set: new facts, everyday wording, and short messy questions
    ("How big was the MIP experiment?", "shoe box"),
    ("How much did MIP weigh?", "8.5 kg"),
    ("mip power limit", "15W"),
    ("How long did MIP take to warm up?", "105 minutes"),
    ("What was DART supposed to measure?", "dust settling rate"),
    ("How many astronauts would the return rocket carry?", "4 crew members"),
    ("How much water is in ordinary Mars dirt?", ["1.3 wt%", "1.3% water", "1.5 - 3% water"]),
    ("rover that digs", "RASSOR"),
    ("What program was the ISRU model built in?", "Microsoft Excel"),
    ("How much weight could making fuel on Mars save?", "300 mT"),
]

def found_in_top(results, expected, k=5):
    """Check whether a right answer is near the top of the results.

    Parameters:
        results: search results, as (score, title, sentence, text) tuples
        expected: the words to look for, or a list of accepted answers
        k: how many results to check

    Returns:
        True if any of the top k results contains an accepted answer
    """
    if not isinstance(expected, list):
        expected = [expected]   # treat a single answer as a list of one
    for score, title, sentence, text in results[:k]:
        for answer in expected:
            if answer in text:
                return True
    return False


if __name__ == "__main__":
    chunks = load_papers("papers")
    vectors = load_vectors(chunks)

    bm25_passed = 0
    semantic_passed = 0
    hybrid_passed = 0
    rerank10_passed = 0
    rerank30_passed = 0
    for question, expected in QUESTIONS:
        bm25_ok = found_in_top(search(chunks, question), expected)
        semantic_ok = found_in_top(semantic_search(chunks, vectors, question), expected)
        hybrid_ok = found_in_top(hybrid_search(chunks, vectors, question), expected)
        # Same reranker, but reading 10 or 30 chunks from each search
        rerank10_ok = found_in_top(rerank_search(chunks, vectors, question, candidates=10), expected)
        rerank30_ok = found_in_top(rerank_search(chunks, vectors, question, candidates=30), expected)
        bm25_passed += bm25_ok
        semantic_passed += semantic_ok
        hybrid_passed += hybrid_ok
        rerank10_passed += rerank10_ok
        rerank30_passed += rerank30_ok
        print(f"BM25: {bm25_ok!s:<6} Meaning: {semantic_ok!s:<6} Hybrid: {hybrid_ok!s:<6} Rerank10: {rerank10_ok!s:<6} Rerank30: {rerank30_ok!s:<6} {question}")

    print(f"BM25:    {bm25_passed} of {len(QUESTIONS)}")
    print(f"Meaning: {semantic_passed} of {len(QUESTIONS)}")
    print(f"Hybrid:  {hybrid_passed} of {len(QUESTIONS)}")
    print(f"Rerank10: {rerank10_passed} of {len(QUESTIONS)}")
    print(f"Rerank30: {rerank30_passed} of {len(QUESTIONS)}")
