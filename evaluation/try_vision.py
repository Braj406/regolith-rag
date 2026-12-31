"""Can the AI read tables and figures? Compare plain text with a page image.

Each page's questions are asked twice: once with the text our program gets
from the PDF, and once with a picture of the page. Compare the two answers
with the correct ones, which were read off the pages by eye.

This uses 6 AI requests in total.
Run it with: python -m evaluation.try_vision
"""

import io

import pypdfium2

from rag.ask_ai import ask_ai, ask_ai_image
from rag.chunking import load_pdf
from rag.errors import RagError, run

RULES = ("Answer each question in one short line, numbered the same way. Use only this page. "
         "If the page doesn't show the answer, say \"I don't know\".")

# (file, page number, [(question, correct answer), ...])
PAGES = [
    ("papers/moxie.pdf", 2, [
        ("Table 1: Which run had the lowest pressure, and what was it?", "FM OC15, 631 Pa"),
        ("Table 1: Which runs happened during the day?", "FM OC11 and FM OC15"),
        ("Table 1: Which run made the most oxygen, and how much?", "FM OC12, 8.9 g"),
    ]),
    ("papers/starship_feasibility.pdf", 12, [
        ("Table 6: How much potable water is needed per person per day, and what percent is recovered?",
         "2.5 kg, 90%"),
        ("Table 6: Which consumables have a recovery of 0%?", "Food, hygiene items and clothing"),
    ]),
    ("papers/moxie.pdf", 5, [
        ("Figure 5: At FM OC 15, which stack has the higher iASR, and roughly what is it?",
         "Bottom stack, about 0.97"),
        ("Figure 5: At which FM OC did the bottom stack's iASR drop compared with the run before?",
         "FM OC 14"),
        ("Figure 5: What range of values does the vertical axis show?", "0.8 to 1.05 (labeled marks)"),
    ]),
]


def page_image(path, number, scale=2.5):
    """Turn one PDF page into a JPEG picture.

    Parameters:
        path: location of the PDF
        number: page number, starting at 1
        scale: how large to draw it; bigger is sharper

    Returns:
        the contents of the JPEG, as bytes
    """
    picture = pypdfium2.PdfDocument(path)[number - 1].render(scale=scale).to_pil().convert("RGB")
    buffer = io.BytesIO()   # a file that only exists in memory
    picture.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def main():
    """Ask every question from the text and from the image, and print both answers."""
    for path, number, questions in PAGES:
        listed = "\n".join(f"{i}. {question}" for i, (question, answer) in enumerate(questions, start=1))
        try:
            text = dict(load_pdf(path))[number]
        except FileNotFoundError:
            print(f"\nSKIPPED, can't find {path}")
            continue
        print(f"\n===== {path}, page {number} =====")
        print(listed)
        print("\nCORRECT:")
        for i, (question, answer) in enumerate(questions, start=1):
            print(f"{i}. {answer}")
        try:
            print("\nFROM TEXT:")
            print(ask_ai(f"{RULES}\n\nQuestions:\n{listed}\n\nPage text:\n{text}"))
            print("\nFROM IMAGE:")
            print(ask_ai_image(f"{RULES}\n\nQuestions:\n{listed}", page_image(path, number)))
        except RagError as error:
            print("Couldn't reach the AI:", error)


if __name__ == "__main__":
    run(main)
