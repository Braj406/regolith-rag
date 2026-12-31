from evaluation.check_answers import cited_numbers, says_unknown


def test_cited_numbers_reads_single_and_grouped_citations():
    assert cited_numbers("Oxygen [2]. Fuel [1, 3]. Again [2].") == [1, 2, 3]


def test_cited_numbers_ignores_other_brackets():
    assert cited_numbers("The list [see notes] has no numbers.") == []


def test_says_unknown_handles_curly_apostrophes():
    assert says_unknown("I don\u2019t know.")
    assert not says_unknown("MOXIE made 6 to 8 grams per hour [1].")
