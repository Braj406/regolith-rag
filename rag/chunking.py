"""Read PDFs and split them into searchable chunks.

Chunks end at the end of a sentence, tiny leftovers are merged into the chunk
before them, and reference lists are skipped.
"""

import re                  # for finding patterns in text
from pathlib import Path   # for working with files and folders

import pypdfium2
from pypdf import PdfReader

from rag.document import Document, split_sentences
from rag.errors import RagError
from rag.footnotes import find_footnotes, remove_footnotes
from rag.settings import CHUNK_OVERLAP, CHUNK_SIZE, MIN_CHUNK_WORDS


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
        layout: the same PDF opened with pypdfium2, which can tell us the size
                and position of every character (pypdf gives cleaner text)
        number: page number, starting at 1

    Returns:
        a list of (page_number, text) pairs
    """
    pages = []
    try:
        layout = pypdfium2.PdfDocument(path)
    except pypdfium2.PdfiumError:
        layout = None   # we can still read the text, just without fixing footnotes
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = page.extract_text()
        if layout:
            text = remove_footnotes(text, find_footnotes(layout[number - 1]))
        pages.append((number, clean_text(text)))
    if layout:
        layout.close()
    return pages


def count_words(sentences):
    """Return the total number of words in a list of sentences."""
    return sum(len(sentence.split()) for sentence in sentences)


def split_long(sentence, size):
    """Cut a sentence into pieces of at most `size` words.

    Slides and tables often have no full stops, so a whole page can look like
    one giant sentence.
    """
    words = sentence.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def last_sentences(sentences, limit):
    """Return the last few whole sentences that fit within `limit` words."""
    kept = []
    for sentence in reversed(sentences):
        if count_words(kept) + len(sentence.split()) > limit:
            break
        kept.insert(0, sentence)
    return kept


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into chunks made of whole sentences.

    Parameters:
        text: the text to split
        size: the most words a chunk should have
        overlap: the most words to repeat from the chunk before
                 (must be smaller than size)

    Variables:
        current: the sentences in the chunk being built
        fresh: how many words in current are new, not repeated

    Returns:
        a list of chunks, each one a string
    """
    pieces = []
    for sentence in split_sentences(text):
        pieces.extend(split_long(sentence, size))

    chunks = []
    current = []
    fresh = 0
    for piece in pieces:
        length = len(piece.split())
        if fresh and count_words(current) + length > size:
            chunks.append(current)
            # Repeat a little of the last chunk, if there's room for it
            current = last_sentences(current, min(overlap, size - length))
            fresh = 0
        current = current + [piece]
        fresh += length

    if fresh:
        if chunks and fresh < MIN_CHUNK_WORDS:
            # Too small to stand alone: add only the new part to the last chunk
            new_part = []
            for piece in reversed(current):
                if count_words(new_part) >= fresh:
                    break
                new_part.insert(0, piece)
            chunks[-1] = chunks[-1] + new_part
        else:
            chunks.append(current)
    return [" ".join(chunk) for chunk in chunks]


def is_reference_list(text):
    """Guess whether a chunk is a list of references instead of real content.

    Reference lists are packed with things like "2017;5(2)", "et al. Title"
    and author initials. Ordinary paragraphs have only a few of them.

    Parameters:
        text: the chunk to check

    Variables:
        signs: every bit of text that looks like part of a reference
    """
    signs = re.findall(
        r"\b(?:19|20)\d\d[;,.)]"             # a year with punctuation after it
        r"|\bet al[.,]"                       # et al.
        r"|\b\d+ ?\(\d+\)|\bpp?\. ?\d|\bVol\."   # volume, issue and page numbers
        r"|\b[A-Z][a-z]+,? (?:[A-Z]\.,? ?)+"  # author names, like "Smith, J. K."
        r"|\b[A-Z][a-z]+ [A-Z]{1,3}[,.]",     # author names, like "Smith JK,"
        text,
    )
    return len(signs) >= 5 and len(signs) / len(text.split()) > 0.08


def make_chunks(path, pages, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Turn the pages of one paper into searchable chunks.

    Parameters:
        path: location of the PDF, used in the citation
        pages: (page_number, text) pairs from load_pdf
        size, overlap: see chunk_text

    Returns:
        a list of Documents, one for each chunk
    """
    documents = []
    for number, text in pages:
        # References come at the end, and page 1 has author lists that look
        # similar, so only skip them in the second half of a paper
        second_half = number > len(pages) / 2
        for chunk in chunk_text(text, size, overlap):
            if second_half and is_reference_list(chunk):
                continue
            documents.append(Document(f"{path}, page {number}", chunk))
    return documents


def load_papers(folder, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Load every PDF in a folder, skipping any that can't be read.

    Parameters:
        folder: location of the folder
        size, overlap: see chunk_text

    Returns:
        the chunks from every paper, in one list
    """
    all_chunks = []
    for path in sorted(Path(folder).glob("*.pdf")):
        try:
            pages = load_pdf(path)
        except Exception as error:   # a broken PDF can fail in many ways
            print(f"{path.name}: SKIPPED, couldn't read it ({error})")
            continue
        chunks = make_chunks(path, pages, size, overlap)
        note = "" if chunks else " (no text found, it may be a scan)"
        print(f"{path.name}: {len(chunks)} chunks{note}")
        all_chunks.extend(chunks)
    if not all_chunks:
        raise RagError(f"No readable PDFs found in the {folder} folder.")
    return all_chunks
