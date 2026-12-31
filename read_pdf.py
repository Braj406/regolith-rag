"""Answer questions about research papers, with citations.

Run this file directly to ask questions about the PDFs in the papers folder.
Steps: read the PDFs -> split them into chunks -> search -> ask the AI.
"""

from ask_ai import ask_ai
from chunking import load_papers
from embeddings import load_vectors, rerank_search


def build_prompt(question, results):
    """Combine the question and the best chunks into one message for the AI.

    Parameters:
        question: what the user asked
        results: search results, as (score, title, sentence, text) tuples

    Variables:
        sources: the chunks as numbered text, so the AI can cite [1], [2]...

    Returns:
        the finished prompt
    """
    sources = ""
    for number, (score, title, sentence, text) in enumerate(results, start=1):
        sources += f"[{number}] {title}\n{text}\n\n"

    return f"""Answer the question using only the sources below.
Cite sources like [1]. If the answer isn't in them, say "I don't know."
Mention any important detail that changes how the answer should be understood,
such as something being planned or cancelled rather than actually done.
If the sources disagree, explain how.

Sources:
{sources}
Question: {question}"""


if __name__ == "__main__":
    chunks = load_papers("papers")
    vectors = load_vectors(chunks)
    print(len(chunks), "chunks loaded. Type 'quit' to stop.")

    while True:
        query = input("Search: ")
        if query.lower() == "quit":
            break

        results = rerank_search(chunks,vectors,query)[:5]
        if not results:
            print("No matches found.")
            continue
        for score, title, sentence, text in results:
            print(f"{title} (score: {score:.2f})")
            print(f"    {sentence}")
        try:
            print(ask_ai(build_prompt(query, results)))
        except Exception as error:
            print("Couldn't reach the AI:", error)
