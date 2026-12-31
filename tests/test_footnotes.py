from rag.footnotes import fix_for, remove_footnotes


def test_clear_footnotes_are_deleted():
    assert fix_for("the rover", "5") == ""
    assert fix_for("to Mars.", "7-14") == ""


def test_units_and_variables_are_left_alone():
    assert fix_for("415 cm", "2") is None
    assert fix_for("x", "2") is None
    assert fix_for("3 kPa", "2") is None
    assert fix_for("(a + b)", "2") is None


def test_numbers_after_a_digit_are_marked_not_deleted():
    assert fix_for("a ratio of 3.6:1", "12") == "^12"
    assert fix_for("equal to 5", "2") == "^2"


def test_remove_footnotes_changes_only_the_right_number():
    fixes = [("RASSORrover", "5", ""), ("ratio3.6:1", "12", "^12")]
    text = "The RASSOR rover5 has a ratio 3.6:112 940 MT and 5 wheels."
    assert remove_footnotes(text, fixes) == "The RASSOR rover has a ratio 3.6:1^12 940 MT and 5 wheels."


def test_a_number_that_cannot_be_found_changes_nothing():
    assert remove_footnotes("Mars is red.", [("rover", "5", "")]) == "Mars is red."
