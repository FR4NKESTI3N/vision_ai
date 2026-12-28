import random

import pytest
from evaluation_helpers import block

from ocr_pipeline.evaluation.text import (
    EditCount,
    character_errors,
    text_stream,
    word_errors,
)


def simple_levenshtein[T](a: list[T], b: list[T]) -> int:
    line = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        above, line = line, [i]
        for j, y in enumerate(b, 1):
            line.append(
                min(above[j] + 1, line[-1] + 1, above[j - 1] + (x != y))
            )
    return line[-1]


def test_matches_a_simple_levenshtein() -> None:
    rng = random.Random(13)
    for _ in range(1000):
        a, b = (
            "".join(rng.choices("abकि ", k=rng.randint(0, 30)))
            for _ in range(2)
        )
        assert character_errors(a, b).edits == simple_levenshtein(
            list(a), list(b)
        )
        assert word_errors(a, b).edits == simple_levenshtein(
            a.split(), b.split()
        )


def test_errors_are_divided_by_the_true_length() -> None:
    assert character_errors("abcd", "abxd").rate == 0.25
    assert word_errors("one two three", "one three").rate == pytest.approx(
        1 / 3
    )
    assert character_errors("ab", "abcdef").rate == 2  # not capped


def test_empty_truth() -> None:
    assert character_errors("", "").rate == 0
    assert character_errors("", "abc").rate == 1
    assert word_errors("", "a b c").rate == 1


def test_adding_pages_weights_them_by_length() -> None:
    assert (EditCount(10, 10) + EditCount(0, 990)).rate == 0.01


def test_stream_follows_reading_order_with_single_spaces() -> None:
    blocks = [
        block("b", 3, text="  last\n\tline "),
        block(
            "t",
            2,
            "table",
            text="<table><tr><td>a&amp;b</td><td></td></tr><tr><td>c",
        ),
        block("a", 1, "heading", text="First\u00a0one"),
        block("n", 4, text=None),
    ]
    assert text_stream(blocks) == "First one a&b c last line"


def test_tags_are_removed_only_from_tables() -> None:
    assert text_stream([block("a", 1, text="<table> tag")]) == "<table> tag"
    assert (
        text_stream([block("a", 1, "table", text="| a | b |")]) == "| a | b |"
    )


def test_two_encodings_of_the_same_hindi_letter_are_equal() -> None:
    one_code_point, two_code_points = (
        "\u0958\u0932\u092e",
        "\u0915\u093c\u0932\u092e",
    )
    assert one_code_point != two_code_points
    a = text_stream([block("a", 1, text=one_code_point)])
    b = text_stream([block("a", 1, text=two_code_points)])
    assert character_errors(a, b) == EditCount(0, 4)


def test_an_accented_letter_counts_as_one_character() -> None:
    a, b = (
        text_stream([block("a", 1, text=text)])
        for text in ("\u00e9", "e\u0301")
    )
    assert character_errors(a, b) == EditCount(0, 1)


def test_characters_are_code_points() -> None:
    assert character_errors("कि", "क") == EditCount(1, 2)
