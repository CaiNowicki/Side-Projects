# -*- coding: utf-8 -*-
"""
layout.py — turns a curated, sorted list of Topics into the exact grid
of rows and columns the workbook will show.

Two separate jobs live here, kept apart on purpose:

  1. Row and its subclasses (TopicHeaderRow, WordRow) know how to draw
     *one* row of the Word List sheet, given a worksheet, a row/column
     position, and a Theme — nothing more. They never see a whole Topic
     list or decide where on the sheet they end up.
  2. RowSequenceBuilder and ColumnFolder know how to *arrange* a whole
     topic list into a flat sequence of rows, and how to split that
     sequence into N side-by-side column groups — but never touch an
     openpyxl cell directly.

Neither job needs to know about the other's internals. The only place
that calls both is WordListSheetWriter (in rendering.py), which is
itself a Single-Responsibility and Low-Coupling benefit: changing how a
topic header *looks* (edit TopicHeaderRow) can never break how rows get
*folded into columns* (ColumnFolder), and vice versa.
"""
import math
from abc import ABC, abstractmethod
from typing import List, TYPE_CHECKING

from openpyxl.styles import Alignment

from .models import Topic, WordEntry

if TYPE_CHECKING:
    # Only needed for type hints, not at runtime — avoids every caller
    # of this module needing openpyxl's Worksheet type and Theme
    # available just to satisfy an import.
    from openpyxl.worksheet.worksheet import Worksheet
    from .styling import Theme


class Row(ABC):
    """
    Interface for "one renderable row of the Word List sheet."

    This replaces what would otherwise be an
    `if row.kind == "header": ... else: ...` branch inside the
    rendering loop: WordListSheetWriter just calls `row.render(...)`
    and lets polymorphism pick the right behavior.

      - Open/Closed Principle: a third kind of row (say, a section
        divider) could be added later as a new Row subclass, with zero
        change to the rendering loop that calls `render`.
      - Liskov Substitution Principle: anywhere a Row is expected,
        either subclass works — the rendering loop never needs to know
        which one it has.
    """

    @abstractmethod
    def render(
        self,
        worksheet: "Worksheet",
        row_number: int,
        col_es: int,
        col_en: int,
        theme: "Theme",
    ) -> None:
        ...


class TopicHeaderRow(Row):
    """
    A merged, shaded banner row announcing a new topic (e.g.
    "Food & Drink").

    OPENPYXL GOTCHA worth flagging: `merge_cells()` makes every cell in
    the merged range *except the top-left one* a read-only MergedCell.
    That's why the topic name is written to `col_es` (the left half of
    the pair) only, while `col_en` (the right half) only ever has its
    fill set, never a `.value` — writing a value there after merging
    would raise an AttributeError.
    """

    def __init__(self, topic_name: str):
        self.topic_name = topic_name

    def render(self, worksheet, row_number, col_es, col_en, theme):
        worksheet.merge_cells(
            start_row=row_number, start_column=col_es,
            end_row=row_number, end_column=col_en,
        )
        cell = worksheet.cell(row=row_number, column=col_es, value=self.topic_name)
        cell.font = theme.topic_font
        cell.fill = theme.topic_fill
        # indent=1 nudges the text a touch right of the cell edge — purely
        # cosmetic, so the banner text doesn't butt up against the column edge.
        cell.alignment = Alignment(horizontal="left", vertical="center", indent=1)
        worksheet.cell(row=row_number, column=col_en).fill = theme.topic_fill


class WordRow(Row):
    """
    An ordinary Spanish/English row. Spanish is bolded — it's the "key"
    a reader scans for — English is regular weight.
    """

    def __init__(self, word: WordEntry):
        self.word = word

    def render(self, worksheet, row_number, col_es, col_en, theme):
        es_cell = worksheet.cell(row=row_number, column=col_es, value=self.word.spanish)
        es_cell.font = theme.spanish_word_font
        es_cell.border = theme.word_row_border

        en_cell = worksheet.cell(row=row_number, column=col_en, value=self.word.english)
        en_cell.font = theme.english_word_font
        en_cell.border = theme.word_row_border


class RowSequenceBuilder:
    """
    Flattens an ordered list of Topics into one flat sequence of Row
    objects: a TopicHeaderRow, then a WordRow per word, for each topic
    in order.

    GRASP Creator + Information Expert: this is the class best
    positioned to create Row objects, because it's the one holding the
    Topic/WordEntry data a Row is built *from*. A single static method
    is enough — there's no state to track between calls — so this is a
    "namespace for one job," not a class that needs instances.
    """

    @staticmethod
    def build(topics: List[Topic]) -> List[Row]:
        rows: List[Row] = []
        for topic in topics:
            rows.append(TopicHeaderRow(topic.name))
            rows.extend(WordRow(word) for word in topic.words)
        return rows


class ColumnFolder:
    """
    Splits a flat row sequence into N side-by-side chunks — e.g. the 3
    Spanish/English column pairs the user asked for — filling the
    first chunk completely before starting the second, the way a
    printed dictionary or glossary appendix splits a long list across
    multiple print columns on a page.

    GRASP Pure Fabrication: there's no "column folder" in the
    real-world domain of Spanish vocabulary lists — this class was
    invented purely to isolate one narrow job (splitting a sequence
    into N chunks) away from both Row rendering and sheet assembly, so
    each of those stays simple and can be reasoned about (or tested)
    independently of how many columns a particular workbook happens to
    use.

    `num_columns` is a constructor parameter, not a hardcoded "3",
    specifically so a future caller could ask for a 2-column or
    4-column layout without this class changing at all — only the
    composition root (build.py) would need a different argument.
    """

    def __init__(self, num_columns: int = 3):
        self._num_columns = num_columns

    def fold(self, rows: List[Row]) -> List[List[Row]]:
        if not rows:
            return [[] for _ in range(self._num_columns)]

        # Round UP, not down: this keeps the *first* columns full and
        # only ever leaves the *last* column shorter. Plain floor
        # division (`len(rows) // num_columns`) would instead make the
        # earlier columns slightly too short and dump the remainder
        # entirely into the final column.
        rows_per_column = math.ceil(len(rows) / self._num_columns)

        chunks = [
            rows[i:i + rows_per_column]
            for i in range(0, len(rows), rows_per_column)
        ]

        # Defensive padding: with very few rows relative to num_columns,
        # slicing could produce fewer than num_columns chunks. Appending
        # empty lists guarantees the caller always gets back exactly
        # `num_columns` chunks (possibly empty ones), so it never has to
        # special-case "what if there weren't enough rows."
        while len(chunks) < self._num_columns:
            chunks.append([])

        return chunks
