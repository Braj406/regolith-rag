"""Answer questions about research papers, with citations.

Run this file directly to ask questions about the PDFs in the papers folder.
Steps: read the PDFs -> split them into chunks -> search -> ask the AI.
"""

import re                  # for finding patterns in text
from pathlib import Path   # for working with files and folders

from pypdf import PdfReader

from ask_ai import ask_ai
from document import Document
from embeddings import load_vectors, rerank_search


def clean_text(text):
    """Rejoin split words and put the text on one line.

    Parameters:
        text: raw text from a PDF page

    Returns:
        the cleaned text
    """
    # "produc-\ntion" -> "production" (only if a lowercase letter comes next)
    text = re.sub(r"-\n(?=[a-z])", "", text)
    # Replace every run of spaces and new lines with a single space
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_pdf(path):
    """Read a PDF one page at a time.

    Parameters:
        path: location of the PDF file

    Variables:
        reader: the opened PDF
        number: page number, starting at 1

    Returns:
        a list of (page_number, text) pairs
    """
    reader = PdfReader(path)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        pages.append((number, clean_text(page.extract_text())))
    return pages


def chunk_text(text, size=150, overlap=30):
    """Split text into chunks that share a few words with their neighbors.

    The overlap makes it more likely that a sentence cut off at the end of
    one chunk appears whole in the next one.

    Parameters:
        text: the text to split
        size: number of words in each chunk
        overlap: number of words repeated from the chunk before
                 (must be smaller than size)

    Variables:
        words: every word in the text, in order
        start: position of the first word of the current chunk

    Returns:
        a list of chunks, each one a string
    """
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunk = words[start:start + size]
        chunks.append(" ".join(chunk))
    return chunks


def load_chunks(path):
    """Turn one PDF into searchable chunks.

    Parameters:
        path: location of the PDF file

    Variables:
        title: file and page number, used as the citation

    Returns:
        a list of Documents, one for each chunk
    """
    documents = []
    for number, text in load_pdf(path):
        for chunk in chunk_text(text):
            title = f"{path}, page {number}"
            documents.append(Document(title, chunk))
    return documents


def load_papers(folder):
    """Load every PDF in a folder.

    Parameters:
        folder: location of the folder

    Variables:
        all_chunks: the chunks from every paper, in one list

    Returns:
        the all_chunks list
    """
    all_chunks = []
    for path in sorted(Path(folder).glob("*.pdf")):
        chunks = load_chunks(path)
        print(f"{path.name}: {len(chunks)} chunks")
        all_chunks.extend(chunks)
    return all_chunks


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
