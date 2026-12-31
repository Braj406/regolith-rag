"""Stop small raised numbers in a PDF from sticking to the text before them.

In a PDF, "rover" with a small raised 5 after it comes out as "rover5", and
"3.6:1" with a raised 12 comes out as "3.6:112". This finds raised numbers by
their size and height on the page, so it works for any PDF, then:

- deletes the ones that are clearly footnotes: "rover5" -> "rover"
- marks the ones after a digit, which could be a power: "3.6:112" -> "3.6:1^12"
- leaves everything else alone, such as "cm2"
"""

import re

import pypdfium2.raw as pdfium

SMALLER = 0.85   # a raised number is at most this fraction of the normal text size
RAISED = 0.12    # and sits at least this far above the line (fraction of text size)
CONTEXT = 12     # how many characters before the number help us find it again

# After these, a raised number is a power, as in "cm2"
UNITS = {"cm", "mm", "km", "nm", "ft", "sec", "min", "mol", "ohm"}


def fix_for(before, number):
    """Decide what a raised number should be replaced with.

    Parameters:
        before: the text just before the raised number
        number: the raised number, such as "2" or "11-13"

    Variables:
        word: the letters at the very end of `before`

    Returns:
        "" to delete it, "^2" to mark it, or None to leave it alone
    """
    if before[-1].isdigit():
        return f"^{number}"   # could be a power, so keep it but separate it
    word = re.search(r"[^\W\d_]*$", before).group()
    if len(word) == 1 or word.lower() in UNITS:
        return None           # "m2", "x2" and "cm2" are powers
    if len(word) in (2, 3) or before[-1] in ")]":
        # Could be a unit, "sin" or a bracket squared. Powers are rarely 10 or more
        return None if len(number) == 1 else ""
    if word or before[-1] in ".,:;%\"\u201d\u2019":
        return ""
    return None


def find_footnotes(page):
    """Find the raised numbers on one page that need fixing.

    Parameters:
        page: a page opened with pypdfium2

    Variables:
        letters: every character on the page, in reading order
        size: function giving a character's real text size
        bottom: function giving how high up the page a character sits

    Returns:
        a list of (text just before it, raised number, replacement)
    """
    text = page.get_textpage()
    letters = [chr(pdfium.FPDFText_GetUnicode(text, i)) for i in range(text.count_chars())]
    matrix = pdfium.FS_MATRIX()

    def size(i):
        pdfium.FPDFText_GetMatrix(text, i, matrix)
        return pdfium.FPDFText_GetFontSize(text, i) * abs(matrix.d or matrix.b)

    def bottom(i):
        return text.get_charbox(i)[1]

    found = []
    i = 1
    while i < len(letters):
        normal = size(i - 1)
        small = size(i)
        if (not letters[i].isdigit() or letters[i - 1].isspace() or normal == 0
                or small > normal * SMALLER or bottom(i) < bottom(i - 1) + normal * RAISED):
            i += 1
            continue
        start = i
        while i < len(letters) and re.match(r"[\d,\u2013-]", letters[i]) and abs(size(i) - small) < 0.2:
            i += 1
        number = "".join(letters[start:i])
        before = "".join(letters[max(0, start - 40):start])
        fix = fix_for(before, number)
        if fix is not None:
            found.append((re.sub(r"[\s\x02-]", "", before)[-CONTEXT:], number, fix))
    return found


def remove_footnotes(text, footnotes):
    """Delete or mark raised numbers in a page's text.

    Parameters:
        text: the page's text
        footnotes: the list from find_footnotes

    Returns:
        the fixed text. A number we can't find again is left as it was
    """
    # Work backwards, so the text before each number hasn't changed yet
    for before, number, fix in reversed(footnotes):
        # The two PDF readers can put spaces and line-break hyphens in different places
        context = r"[\s-]*".join(re.escape(letter) for letter in before)
        digits = r"\s*".join(re.escape(letter) for letter in number)
        text = re.sub(f"({context}){digits}(?!\\d)", lambda match: match.group(1) + fix, text, count=1)
    return text
