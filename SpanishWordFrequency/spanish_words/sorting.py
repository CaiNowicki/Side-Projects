# -*- coding: utf-8 -*-
"""
sorting.py — alphabetizes each topic's words by the Spanish term.

Two things live here, kept deliberately separate: the *rule* for how to
compare two Spanish words (SortKeyStrategy and its one implementation),
and the *act* of applying that rule to every topic (TopicSorter).
TopicSorter never hardcodes a comparison rule itself — it asks whatever
SortKeyStrategy it was given. That's the Dependency Inversion Principle
in miniature: the thing that does the sorting depends on an
abstraction, not on one specific notion of "alphabetical."
"""
import unicodedata
from abc import ABC, abstractmethod
from typing import List

from .models import Topic


class SortKeyStrategy(ABC):
    """
    Interface: "a way to turn one Spanish word into a sort key."

    One method (Interface Segregation) — a sorting rule's only job is
    producing a comparable key, never deciding what to do with it.
    Having this as an abstraction (rather than TopicSorter just calling
    a hardcoded function) is what would let a different rule — e.g. one
    that also treats "ñ" as its own letter sorted after "n", matching
    official Real Academia Española dictionary order — be swapped in
    later as a new class, with no change to TopicSorter (Open/Closed).
    """

    @abstractmethod
    def key(self, word: str) -> str:
        ...


class AccentInsensitiveSpanishSort(SortKeyStrategy):
    """
    Produces a sort key that ignores accents, so e.g. "ángel" sorts
    next to "animal" rather than after every unaccented word.

    WHY THIS IS NEEDED: plain Python string comparison is byte-by-byte
    on Unicode code points. That would sort accented letters *after*
    every unaccented one — "ángel" would land after "zapato", because
    "á" (U+00E1) has a higher code point than "z" (U+007A). That's not
    how a human alphabetizing Spanish words, or a Spanish dictionary,
    orders them: "ángel" belongs with the other A-words.

    HOW THE FIX WORKS: `unicodedata.normalize("NFKD", ...)` decomposes
    each accented character into a plain base letter plus a separate
    "combining" accent-mark character (e.g. "á" becomes "a" followed by
    a zero-width combining acute-accent mark). `unicodedata.combining(c)`
    returns a nonzero value for exactly those combining-mark characters,
    so filtering them out leaves just the plain letters — a key where
    "á" and "a" compare as equal, which is the accent-insensitive
    ordering a learner expects from a vocabulary list.

    ONE SIMPLIFICATION WORTH FLAGGING: official Spanish dictionary
    ordering (per the Real Academia Española) also treats "ñ" as its
    own letter, sorted immediately after "n" and before "o" — so
    "ñandú" sorts after all plain "n..." words, not intermixed with
    them letter-by-letter the way this simple accent-stripping approach
    would place it. That's a minor real-world wrinkle this class
    doesn't model; it was judged not worth the extra complexity for a
    learning-vocabulary spreadsheet where only a handful of ñ-words
    appear at all. (If it mattered later, it would become a *second*
    SortKeyStrategy implementation — see the Open/Closed note above —
    not a rewrite of this one.)
    """

    def key(self, word: str) -> str:
        nfkd = unicodedata.normalize("NFKD", word.lower())
        return "".join(char for char in nfkd if not unicodedata.combining(char))


class TopicSorter:
    """
    Alphabetizes every topic's word list in place, using whatever
    SortKeyStrategy it was constructed with.

    TopicSorter's only job is "sort each topic's words, using whatever
    rule I was given" — it doesn't know or care what "accent-insensitive"
    means, which is exactly what makes it reusable with a different
    strategy later without any change to this class.
    """

    def __init__(self, strategy: SortKeyStrategy):
        self._strategy = strategy

    def sort(self, topics: List[Topic]) -> None:
        for topic in topics:
            # `.sort()` (in place) rather than building a new sorted
            # list: nothing downstream needs the pre-sort order, so
            # mutating in place is simplest.
            topic.words.sort(key=lambda word: self._strategy.key(word.spanish))
