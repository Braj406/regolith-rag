from rag.document import Document, idf, search, word_freq


def test_word_freq_ignores_case_and_punctuation():
    assert word_freq("Mars, mars!") == {"mars": 2}


def test_search_puts_best_match_first():
    docs = [
        Document("a", "Mars has oxygen."),
        Document("b", "Oxygen, oxygen, oxygen!"),
    ]
    results = search(docs, "oxygen")
    assert results[0][1] == "b"


def test_count_returns_zero_for_missing_word():
    doc = Document("a", "Mars is red.")
    assert doc.count("venus") == 0

def test_searching_for_word_no_document_has():
    docs = [Document("b", "Mars is a very interesting planet")]
    assert search(docs, "venus") == []

def test_rare_word_has_higher_idf():
    docs = [
        Document("a", "Mars has oxygen"),
        Document("b", "Mars has ice"),
        Document("c", "Mars has dust"),
    ]
    assert idf(docs,"oxygen") > idf(docs,"mars")
