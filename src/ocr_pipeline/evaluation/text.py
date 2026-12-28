"""Character and word error rate (CER and WER)."""

import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

from ocr_pipeline.evaluation.tables import parse_table
from ocr_pipeline.schemas import Block, LayoutTag


@dataclass(frozen=True, slots=True)
class EditCount:
    """Edits and true length, kept apart so that pages can be added up before
    dividing."""

    edits: int = 0
    length: int = 0

    def __add__(self, other: "EditCount") -> "EditCount":
        return EditCount(self.edits + other.edits, self.length + other.length)

    @property
    def rate(self) -> float:
        """Not capped at 1. With no true text: 0 if nothing was predicted
        either, otherwise 1."""
        if self.length == 0:
            return 1.0 if self.edits else 0.0
        return self.edits / self.length


def text_stream(blocks: Iterable[Block]) -> str:
    """The page's text in reading order, with single spaces, NFC-normalised."""
    parts: list[str] = []
    for block in sorted(blocks, key=lambda block: block.reading_order):
        rows = (
            parse_table(block.text)
            if block.layout_tag == LayoutTag.TABLE
            else None
        )
        if rows is None:
            parts.append(block.text or "")
        else:
            parts.extend(cell for row in rows for cell in row)
    return " ".join(unicodedata.normalize("NFC", " ".join(parts)).split())


def character_errors(truth: str, predicted: str) -> EditCount:
    return EditCount(Levenshtein.distance(truth, predicted), len(truth))


def word_errors(truth: str, predicted: str) -> EditCount:
    # Number the words first: rapidfuzz compares list items by hash, and small
    # integers cannot collide.
    numbers: dict[str, int] = {}
    true_words = [
        numbers.setdefault(word, len(numbers)) for word in truth.split()
    ]
    predicted_words = [
        numbers.setdefault(word, len(numbers)) for word in predicted.split()
    ]
    return EditCount(
        Levenshtein.distance(true_words, predicted_words), len(true_words)
    )
