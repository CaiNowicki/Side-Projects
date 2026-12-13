# -*- coding: utf-8 -*-
"""
build.py — the composition root.

Every file inside spanish_words/ only ever talks about *interfaces* —
WordListRepository, CurationStep, SortKeyStrategy, Row, SheetWriter —
and constructs a concrete class only for the one thing it directly
needs (e.g. Theme builds its own Font/PatternFill objects, but nothing
else does). This script is the one deliberate exception: dependency
injection has to bottom out *somewhere*, in a single place that knows
about every concrete type and wires the real object graph together.

Keeping that "somewhere" to this one short script — rather than letting
concrete classes construct each other deep inside the package — is what
makes every class in spanish_words/ swappable and testable in
isolation. For example, a test of SpanishWordWorkbookBuilder.build()
could construct it with a tiny in-memory WordListRepository and a
single no-op CurationStep, never touching this file or data.py at all.
See TEACHING_GUIDE.md for the full walkthrough.
"""
from data import TOPICS
from spanish_words.config import FONT_NAME, TARGET_TOTAL, TOPIC_SIZE_TARGETS
from spanish_words.curation import CurationPipeline, Deduplicator, TopicCapper
from spanish_words.layout import ColumnFolder
from spanish_words.pipeline import SpanishWordWorkbookBuilder
from spanish_words.rendering import OverviewSheetWriter, WordListSheetWriter
from spanish_words.repository import StaticWordListRepository
from spanish_words.sorting import AccentInsensitiveSpanishSort, TopicSorter
from spanish_words.styling import Theme

OUTPUT_FILENAME = "Spanish_1000_Word_Frequency_List.xlsx"


def main() -> None:
    builder = SpanishWordWorkbookBuilder(
        repository=StaticWordListRepository(TOPICS),
        curation=CurationPipeline([
            Deduplicator(),
            TopicCapper(TOPIC_SIZE_TARGETS),
        ]),
        sorter=TopicSorter(AccentInsensitiveSpanishSort()),
        column_folder=ColumnFolder(num_columns=3),
        sheet_writers=[OverviewSheetWriter(), WordListSheetWriter()],
        theme=Theme(font_name=FONT_NAME),
        target_total=TARGET_TOTAL,
    )

    workbook = builder.build()
    workbook.save(OUTPUT_FILENAME)
    print(f"Saved {OUTPUT_FILENAME}")


if __name__ == "__main__":
    main()
