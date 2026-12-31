from rag.chunking import chunk_text, clean_text, is_reference_list
from rag.document import split_sentences


def test_clean_text_rejoins_split_words():
    assert clean_text("oxygen produc-\ntion on\nMars") == "oxygen production on Mars"


def test_split_sentences_keeps_figure_numbers_together():
    assert split_sentences("See Fig. 1 for details. It works.") == ["See Fig. 1 for details.", "It works."]


def test_chunks_end_at_full_sentences():
    text = " ".join(f"This is sentence number {i} about Mars." for i in range(60))
    chunks = chunk_text(text, size=50, overlap=10)
    assert len(chunks) > 1
    assert all(chunk.endswith(".") for chunk in chunks)
    assert all(len(chunk.split()) <= 80 for chunk in chunks)


def test_no_sentence_is_lost():
    sentences = [f"Fact {i} is here." for i in range(100)]
    chunks = chunk_text(" ".join(sentences), size=40, overlap=8)
    assert all(any(sentence in chunk for chunk in chunks) for sentence in sentences)


def test_small_leftover_joins_the_chunk_before():
    text = " ".join(["word"] * 49) + " end. Tiny leftover here."
    chunks = chunk_text(text, size=50, overlap=0)
    assert len(chunks) == 1
    assert chunks[0].count("Tiny leftover") == 1


def test_reference_lists_are_spotted():
    references = "12. Smith JK, Jones AB. Mars soil. Space Res. 2017;5(2): 46-61. 13. Lee C, et al. Ice wells. 2019;7(1): 3-9."
    assert is_reference_list(references)
    assert not is_reference_list("MOXIE made oxygen seven times in 2021. It used electricity to split carbon dioxide.")
