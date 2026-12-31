"""Check that problems give clear messages instead of confusing crashes."""

import numpy as np
import pytest

from evaluation.check_answers import load_records, save_records
from evaluation.check_search import load_questions
from rag import ask_ai, embeddings
from rag.chunking import load_papers
from rag.document import Document
from rag.errors import RagError


class FakeError(Exception):
    """Stands in for an error from the Gemini library."""

    def __init__(self, code, message=""):
        super().__init__(message)
        self.status_code = code


class FakeGemini:
    """Stands in for Gemini, so the tests don't use any real requests.

    Attributes:
        replies: what to give back each time, in order (errors are raised)
        calls: how many requests were made
    """

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0
        self.interactions = self   # so client.interactions.create(...) works

    def create(self, model, input):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        self.output_text = reply
        return self


@pytest.fixture
def use_gemini(monkeypatch):
    """Give each test a function that swaps the real Gemini for a fake one."""
    monkeypatch.setattr(ask_ai.time, "sleep", lambda seconds: None)

    def swap(*replies):
        fake = FakeGemini(*replies)
        monkeypatch.setattr(ask_ai, "get_client", lambda: fake)
        return fake
    return swap


def test_waits_once_after_the_per_minute_limit(use_gemini):
    fake = use_gemini(FakeError(429), "Hello")
    assert ask_ai.ask_ai("Hi") == "Hello"
    assert fake.calls == 2


def test_does_not_wait_for_the_daily_limit(use_gemini):
    fake = use_gemini(FakeError(429, "GenerateRequestsPerDayPerProject"), "Hello")
    with pytest.raises(RagError, match="limit"):
        ask_ai.ask_ai("Hi")
    assert fake.calls == 1


def test_bad_key_lost_connection_and_empty_answer_are_explained(use_gemini):
    for reply, message in [(FakeError(403), "API key"), (OSError("no network"), "internet"), (" ", "empty")]:
        use_gemini(reply)
        with pytest.raises(RagError, match=message):
            ask_ai.ask_ai("Hi")


def test_broken_pdf_is_skipped(tmp_path, capsys):
    (tmp_path / "broken.pdf").write_bytes(b"this is not a PDF")
    with pytest.raises(RagError, match="No readable PDFs"):
        load_papers(tmp_path)
    assert "SKIPPED" in capsys.readouterr().out


def test_damaged_embeddings_are_made_again(tmp_path, monkeypatch):
    class FakeModel:
        def encode(self, texts):
            return np.ones((len(texts), 3))
    monkeypatch.setattr(embeddings, "get_embedder", FakeModel)
    documents = [Document("a", "Mars"), Document("b", "Ice")]
    embeddings.load_vectors(documents, tmp_path)
    saved = next(tmp_path.glob("*.npy"))
    saved.write_bytes(b"damaged")
    assert embeddings.load_vectors(documents, tmp_path).shape == (2, 3)


def test_missing_questions_file_is_explained(tmp_path):
    with pytest.raises(RagError, match="Can't find"):
        load_questions("dev", tmp_path / "nothing.json")


def test_saved_answers_can_be_loaded_again(tmp_path):
    path = tmp_path / "results" / "test.json"
    assert load_records(path) == []
    save_records(path, [{"question": "How far is Mars?"}])
    assert load_records(path) == [{"question": "How far is Mars?"}]
    path.write_text("{ not finished")
    with pytest.raises(RagError, match="damaged"):
        load_records(path)
