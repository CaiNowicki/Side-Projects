# -*- coding: utf-8 -*-
"""
context.py — RenderContext: the small bundle of already-computed data
every SheetWriter needs (the curated/sorted topics, the folded columns,
the shared Theme, and a couple of bookkeeping values like the target
word count and today's date).

WHY THIS GETS ITS OWN TINY MODULE, rather than being defined inside
pipeline.py (where it's built) or rendering.py (where it's consumed):
pipeline.py needs to know about SheetWriter (it accepts a list of them
in its constructor), and rendering.py's SheetWriter implementations
need to know about RenderContext. If RenderContext were defined in
pipeline.py, rendering.py would have to import pipeline.py while
pipeline.py imports rendering.py — a circular import. Putting
RenderContext in its own module, which depends on neither pipeline.py
nor rendering.py, lets both of those depend on *it* instead of on each
other.
"""
from dataclasses import dataclass
from datetime import date
from typing import List

from .layout import Row
from .models import Topic
from .styling import Theme


@dataclass(frozen=True)
class RenderContext:
    """
    Frozen because nothing should mutate the render context mid-render
    — every SheetWriter reads from it, none of them should be able to
    change what another writer sees.
    """

    topics: List[Topic]
    columns: List[List[Row]]
    theme: Theme
    target_total: int
    generated_on: date
