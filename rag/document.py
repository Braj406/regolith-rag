"""Keyword search over text documents, using BM25 scoring.

Search the practice .txt files in the docs folder with: python -m rag.document
"""

import math                # for the logarithm in idf
import re                  # for finding patterns in text
from pathlib import Path   # for working with files and folders

from rag.errors import RagError, run


def tokenize(text):
    """Split text into lowercase words and numbers.

    Parameters:
        text: the string to split

    Returns:
        a list of words, such as ["co2", "on", "mars"]
    """
    return re.findall(r"[a-z0-9]+", text.lower())


def split_sentences(text):
    """Split text into a list of sentences.

    Bullet points also count as separate sentences.

    Parameters:
        text: the string to split

    Returns:
        a list of sentences, each keeping its . ! or ?
    """
    # Cut at the spaces after a . ! or ?, but only if a new sentence seems to
    # start there, and not after short forms like "Fig." or "et al."
    end = r"(?<=[.!?])(?<!Fig\.)(?<!al\.)(?<!Dr\.)(?<!vs\.)(?<!No\.)(?<!e\.g\.)(?<!i\.e\.)"
    start = r"(?=[A-Z0-9(\"\u201c\u2022])"
    return re.split(end + r"\s+" + start + r"|\s+(?=\u2022)", text.strip())


def word_freq(line):
    """Count how many times each word appears.

    Parameters:
        line: the string to count words in

    Variables:
        freq_of_words: dictionary of word -> number of times seen so far

    Returns:
        the freq_of_words dictionary
    """
    freq_of_words = {}
    for word in tokenize(line):
        freq_of_words[word] = freq_of_words.get(word, 0) + 1
    return freq_of_words


class Document:
    """A piece of text that can be searched, such as a file or a chunk of a PDF.

    Attributes:
        title: name shown in search results
        text: the full text
        frequency: dictionary of word -> count, worked out once to keep search fast
    """

    def __init__(self, title, text):
        """Store the title and text, and count the words."""
        self.title = title
        self.text = text
        self.frequency = word_freq(text)

    def count(self, word):
        """Return how many times one word appears.

        Parameters:
            word: the word to look up (capital letters don't matter)

        Returns:
            the count, or 0 if the word isn't in the document
        """
        return self.frequency.get(word.lower(), 0)

    def total_words(self):
        """Return the total number of words in the document."""
        return sum(self.frequency.values())

    def best_sentence(self, query):
        """Find the sentence that contains the most query words.

        Parameters:
            query: what the user searched for

        Variables:
            query_words: the words in the query
            best: the best sentence found so far
            best_score: the score of that sentence
            counts: word counts for the sentence being checked
            score: how many query words that sentence contains

        Returns:
            the best sentence, or "" if nothing matches
        """
        query_words = tokenize(query)
        best = ""
        best_score = 0
        for sentence in split_sentences(self.text):
            counts = word_freq(sentence)
            score = 0
            for word in query_words:
                score += counts.get(word, 0)
            if score > best_score:
                best_score = score
                best = sentence
        return best


def load_document(path):
    """Read one text file.

    Parameters:
        path: location of the file, as a string or a Path

    Returns:
        a Document whose title is the file name
    """
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return Document(path.name, text)


def load_folder(folder):
    """Load every .txt file in a folder.

    Parameters:
        folder: location of the folder

    Returns:
        a list of Documents
    """
    documents = []
    for path in Path(folder).glob("*.txt"):
        documents.append(load_document(path))
    if not documents:
        raise RagError(f"No .txt files found in the {folder} folder.")
    return documents


def doc_frequency(documents, word):
    """Count how many documents contain a word.

    Parameters:
        documents: the list of Documents to check
        word: the word to look for

    Returns:
        the number of documents (not the number of times the word appears)
    """
    counter = 0
    for document in documents:
        if document.count(word) > 0:
            counter += 1
    return counter


def idf(documents, word):
    """Return a weight for a word: rarer words weigh more.

    IDF stands for inverse document frequency.

    Parameters:
        documents: the full list of Documents
        word: the word to weigh

    Variables:
        df: how many documents contain the word

    Returns:
        the weight, or 0 if no document contains the word
    """
    df = doc_frequency(documents, word)
    if df == 0:
        return 0   # avoid dividing by zero
    return math.log(1 + (len(documents) - df + 0.5) / (df + 0.5))


def bm25_weight(count, length, average_length, k1=1.5, b=0.75):
    """Turn a word count into a BM25 weight.

    Parameters:
        count: how many times the word appears in the document
        length: number of words in the document
        average_length: average number of words across all documents
        k1: how quickly repeats stop adding value
        b: how strongly long documents are penalized (0 = not at all)

    Returns:
        the weight, which is never more than k1 + 1
    """
    length_penalty = 1 - b + b * length / average_length
    return count * (k1 + 1) / (count + k1 * length_penalty)


def search(documents, query):
    """Rank documents by how well they match a query (BM25).

    Parameters:
        documents: the list of Documents to search
        query: what the user searched for

    Variables:
        average_length: average number of words per document
        query_words: the words in the query
        weights: dictionary of word -> how rare it is, worked out once per word
        score: sum of (BM25 weight x rarity) for one document

    Returns:
        a list of (score, title, best_sentence, text), highest score first
    """
    if not documents:
        return []
    total = sum(document.total_words() for document in documents)
    average_length = total / len(documents)

    query_words = tokenize(query)
    # A word's rarity is the same for every document, so work it out only once
    weights = {word: idf(documents, word) for word in query_words}

    results = []
    for document in documents:
        score = 0
        for word in query_words:
            weight = bm25_weight(document.count(word), document.total_words(), average_length)
            score += weight * weights[word]
        if score > 0:   # skip documents that don't match at all
            results.append((score, document.title, document.best_sentence(query), document.text))
    # item[0] is the score, so this sorts by score
    return sorted(results, key=lambda item: item[0], reverse=True)


def main():
    """Search the practice files until the person types 'quit'."""
    docs = load_folder("docs")
    print(len(docs), "documents loaded. Type 'quit' to stop.")

    while True:
        query = input("Search: ")
        if query.lower() == "quit":
            break

        results = search(docs, query)
        if not results:
            print("No matches found.")
        for score, title, sentence, text in results:
            print(f"{title} (score: {score:.2f})")
            print(f"    {sentence}")


if __name__ == "__main__":
    run(main)
