# -*- coding: utf-8 -*-
"""
repository.py — the one place that knows the raw word list in data.py
is a plain dict of {topic_name: [(spanish, english), ...]} tuples.
Every other module in this package works with Topic/WordEntry objects
(see models.py) and never looks at data.py's shape directly.

That indirection is deliberate (GRASP: Indirection, in service of
Protected Variations): data.py's on-disk format could change — say,
from a hardcoded dict to a CSV file, a spreadsheet, or a small database
— and the only code that would need to change is a new
WordListRepository implementation. CurationPipeline, TopicSorter, and
every rendering class are written against Topic/WordEntry and the
WordListRepository interface, so none of them would need to change at
all.
"""
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

from .models import Topic, WordEntry


class WordListRepository(ABC):
    """
    Interface: "something that can produce the raw list of Topics."

    Deliberately one method (Interface Segregation Principle) — a
    repository's only job is handing back data; it never curates,
    sorts, or renders it, so its interface never grows methods for
    those unrelated concerns.
    """

    @abstractmethod
    def load(self) -> List[Topic]:
        ...


class StaticWordListRepository(WordListRepository):
    """
    Wraps the hand-authored dict in data.py as a WordListRepository.

    "Static" names the fact that this implementation's data never
    changes at runtime — it was all decided when data.py was written —
    as opposed to, say, a hypothetical repository that reads a file
    from disk, or queries an API, fresh on every call.
    """

    def __init__(self, raw_topics: Dict[str, List[Tuple[str, str]]]):
        self._raw_topics = raw_topics

    def load(self) -> List[Topic]:
        # List comprehension over the dict's items(): since Python 3.7,
        # a plain dict preserves insertion order, so this also preserves
        # "the order topics were written in data.py" — which is exactly
        # the order they should appear in the finished workbook.
        return [
            Topic(name, [WordEntry(es, en) for es, en in pairs])
            for name, pairs in self._raw_topics.items()
        ]
