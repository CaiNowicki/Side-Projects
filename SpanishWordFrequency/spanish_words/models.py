# -*- coding: utf-8 -*-
"""
models.py — the plain data objects every other module in this package
passes around: WordEntry (one Spanish/English pair) and Topic (a named
group of WordEntry objects).

Neither class does any work here — no sorting, no rendering, no file
I/O — on purpose. Keeping "what a word/topic *is*" separate from "what
happens to it" is what lets the rest of the package be organized around
*verbs* (Deduplicator, TopicSorter, ColumnFolder, ...) instead of
cramming all of those verbs as methods onto these two nouns. It also
means WordEntry and Topic can be reused by every other module without
those modules depending on each other — they all just depend on these
two small, stable shapes.
"""
from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class WordEntry:
    """
    One Spanish word and its English translation.

    Frozen (immutable) because, once a WordEntry is created from one of
    data.py's raw (spanish, english) tuples, nothing downstream ever
    needs to change it — only to read it, copy it into a new list, or
    render it. Making that immutability a property Python enforces
    (rather than just a convention everyone has to remember) rules out
    a whole class of bug: some later step accidentally mutating a word
    that another part of the list still holds a reference to.
    """
    spanish: str
    english: str


@dataclass
class Topic:
    """
    A named group of WordEntry objects, e.g. "Food & Drink".

    Unlike WordEntry, a Topic's `words` list *is* mutated in place later
    (TopicSorter.sort reorders it), so Topic is left as an ordinary
    (mutable) dataclass rather than frozen — the mutability here is
    intentional and limited to one well-understood operation.
    """
    name: str
    words: List[WordEntry] = field(default_factory=list)

    def __len__(self) -> int:
        """
        Lets callers write `len(topic)` instead of `len(topic.words)`.
        Small, but it means code elsewhere (TopicCapper's size checks,
        the Overview sheet's per-topic word counts) can treat a Topic
        the way it already treats any other sized collection, without
        reaching into its internals.
        """
        return len(self.words)
