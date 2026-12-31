"""Ask questions about the papers, and get answers with citations.

python main.py

Steps: read the PDFs -> split them into chunks -> search -> ask the AI.
"""

from rag.ask_ai import ask_ai
from rag.chunking import load_papers
from rag.embeddings import load_vectors, rerank_search
from rag.errors import RagError, run
from rag.prompt import build_prompt
from rag.settings import PAPERS_FOLDER, TOP


def main():
    """Load the papers, then answer questions until the person types 'quit'."""
    chunks = load_papers(PAPERS_FOLDER)
    vectors = load_vectors(chunks)
    print(len(chunks), "chunks loaded. Type 'quit' to stop.")

    while True:
        question = input("\nAsk: ").strip()
        if question.lower() == "quit":
            break
        if not question:
            continue

        results = rerank_search(chunks, vectors, question)[:TOP]
        try:
            print("\n" + ask_ai(build_prompt(question, results)))
        except RagError as error:
            # Keep going: the search still worked, so show what it found
            print("\nCouldn't get an answer:", error)
        print("\nSources:")
        for number, (score, title, sentence, text) in enumerate(results, start=1):
            print(f"[{number}] {title} (score: {score:.2f})")


if __name__ == "__main__":
    run(main)
