# -*- coding: utf-8 -*-
"""
pipeline.py — SpanishWordWorkbookBuilder, the GRASP Controller for this
whole package: the one object that knows the overall use case ("turn a
raw word list into a finished workbook") as a *sequence of steps*, but
does none of those steps' actual work itself.

Every step is delegated to a collaborator handed to it at construction
time — a WordListRepository, a CurationPipeline, a TopicSorter, a
ColumnFolder, a list of SheetWriters. That means
SpanishWordWorkbookBuilder.build() can be read top to bottom as a plain
description of the *process*, independent of how any individual step is
implemented:

    load -> curate -> validate the count -> sort -> build rows
         -> fold into columns -> render each sheet -> return the workbook

It's also what makes the design easy to reconfigure or test: swap in a
repository that reads a CSV, a curation pipeline with different steps,
or an extra SheetWriter, and this class doesn't change at all
(Dependency Inversion + Open/Closed). The one place that *does* choose
which concrete classes to use is build.py, one directory up — see its
module docstring for why that split matters.
"""
from datetime import date
from typing import Callable, Sequence

from openpyxl import Workbook

from .context import RenderContext
from .curation import CurationPipeline
from .layout import ColumnFolder, RowSequenceBuilder
from .rendering import SheetWriter
from .repository import WordListRepository
from .sorting import TopicSorter
from .styling import Theme


class SpanishWordWorkbookBuilder:
    def __init__(
        self,
        repository: WordListRepository,
        curation: CurationPipeline,
        sorter: TopicSorter,
        column_folder: ColumnFolder,
        sheet_writers: Sequence[SheetWriter],
        theme: Theme,
        target_total: int,
        date_provider: Callable[[], date] = date.today,
    ):
        self._repository = repository
        self._curation = curation
        self._sorter = sorter
        self._column_folder = column_folder
        self._sheet_writers = list(sheet_writers)
        self._theme = theme
        self._target_total = target_total
        # Injecting "how to get today's date," rather than calling
        # date.today() directly inside build(), means a caller (e.g. a
        # test) can pass a fixed function like `lambda: date(2026, 1, 1)`
        # and get a deterministic, reproducible workbook. Calling
        # date.today() inline would make the Overview sheet's
        # "Generated on ..." line different every day the script runs,
        # with no way to pin it down for a repeatable test.
        self._date_provider = date_provider

    def build(self) -> Workbook:
        topics = self._repository.load()
        topics = self._curation.apply(topics)

        actual_total = sum(len(topic) for topic in topics)
        if actual_total != self._target_total:
            # Re-verify the *result*, not just trust the inputs: the
            # repository and curation steps each validate their own
            # piece (see TopicCapper), but checking the final total
            # here too catches any bug in how those steps compose —
            # for example, a CurationPipeline built with the steps in
            # the wrong order.
            raise ValueError(
                f"Expected {self._target_total} words after curation, got {actual_total}"
            )

        self._sorter.sort(topics)

        rows = RowSequenceBuilder.build(topics)
        columns = self._column_folder.fold(rows)

        context = RenderContext(
            topics=topics,
            columns=columns,
            theme=self._theme,
            target_total=self._target_total,
            generated_on=self._date_provider(),
        )

        workbook = Workbook()
        # A fresh Workbook() always starts with one default sheet
        # ("Sheet"). Removing it up front, then letting each SheetWriter
        # create its own named sheet, means the writers never need to
        # know whether they're first (and should reuse the default
        # sheet) or not — every writer does exactly the same thing
        # (`workbook.create_sheet(...)`), regardless of position in the
        # `sheet_writers` list.
        workbook.remove(workbook.active)
        for writer in self._sheet_writers:
            writer.write(workbook, context)

        return workbook
