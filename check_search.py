"""Score how often search finds the right passage for the test questions.

python check_search.py              use the 60 development questions
python check_search.py --held-out   use the 40 held-out questions

Only run the held-out questions when a version is finished. If you keep
improving things until they pass, they stop being a fair test.
"""

import json
import sys

from chunking import load_papers
from document import search
from embeddings import hybrid_search, load_vectors, rerank_search, semantic_search


def load_questions(split, path="questions.json"):
    """Load the test questions that belong to one group.

    Parameters:
        split: "dev", "held_out" or "no_answer"
        path: the file holding all the questions

    Returns:
        a list of (question, answers) pairs, where answers is a list of
        phrases, any one of which marks a chunk as correct
    """
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    return [(item["question"], item["answers"]) for item in items if item["split"] == split]


def contains_answer(text, answers):
    """Return True if the text contains any of the accepted answers."""
    return any(answer in text for answer in answers)


def found_in_top(results, answers, k=5):
    """Return True if any of the top k results contains an accepted answer.

    Parameters:
        results: search results, as (score, title, sentence, text) tuples
        answers: list of accepted answers
        k: how many results to check
    """
    return any(contains_answer(text, answers) for score, title, sentence, text in results[:k])


if __name__ == "__main__":
    split = "held_out" if "--held-out" in sys.argv else "dev"
    questions = load_questions(split)
    chunks = load_papers("papers")
    vectors = load_vectors(chunks)

    # name -> a function that takes a question and returns ranked results
    methods = {
        "BM25": lambda question: search(chunks, question),
        "Meaning": lambda question: semantic_search(chunks, vectors, question),
        "Hybrid": lambda question: hybrid_search(chunks, vectors, question),
        "Rerank": lambda question: rerank_search(chunks, vectors, question),
    }
    passed = {name: 0 for name in methods}
    missed = []   # questions that Rerank, our best method, got wrong

    for question, answers in questions:
        if not any(contains_answer(chunk.text, answers) for chunk in chunks):
            print("WARNING, the answer isn't in any chunk:", question)
        for name, method in methods.items():
            if found_in_top(method(question), answers):
                passed[name] += 1
            elif name == "Rerank":
                missed.append(question)

    print(f"\nQuestions missed by Rerank ({split}):")
    for question in missed:
        print("  ", question)
    print()
    for name, count in passed.items():
        print(f"{name + ':':<9}{count} of {len(questions)} ({count / len(questions):.0%})")
