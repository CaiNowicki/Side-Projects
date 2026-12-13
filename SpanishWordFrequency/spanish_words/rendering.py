# -*- coding: utf-8 -*-
"""
rendering.py — the two SheetWriter implementations that actually draw
cells into the workbook: one for the human-readable "Overview" sheet,
one for the "Word List" table itself.

Both share the same interface (SheetWriter) and the same input
(RenderContext, from context.py), so the Controller
(pipeline.SpanishWordWorkbookBuilder) can treat them interchangeably —
it just loops over "whatever sheet writers it was given," never knowing
there happen to be exactly two, or what either one draws. That's what
lets a future third sheet (say, a per-topic breakdown, or a printable
flash-card layout) be added as a new SheetWriter subclass passed into
the Controller's constructor, with no change to the Controller itself
(Open/Closed Principle).
"""
from abc import ABC, abstractmethod

from openpyxl import Workbook
from openpyxl.styles import Alignment
from openpyxl.utils import get_column_letter

from .context import RenderContext
from .styling import Theme


class SheetWriter(ABC):
    """
    Interface: "something that can add one sheet to a workbook, given a
    RenderContext." One method — a writer's only job is drawing its own
    sheet; it never decides *when* it runs relative to other writers,
    or what data feeds into the context it's handed.
    """

    @abstractmethod
    def write(self, workbook: Workbook, context: RenderContext) -> None:
        ...


class OverviewSheetWriter(SheetWriter):
    """
    Writes the prose explanation sheet — methodology, how the list is
    organized, and a per-topic word count — that a reader should see
    before the raw Word List table.

    Its only job is drawing *this* sheet; it has no idea how the Word
    List sheet works, and doesn't need to. Within the class, each
    private `_write_*` method also has exactly one job (writing the
    title block, writing one labeled paragraph, writing the topic
    list) — breaking `write()` into small, single-purpose steps rather
    than one long block of statements.
    """

    SHEET_TITLE = "Overview"
    COLUMN_WIDTH = 100
    # Excel/LibreOffice don't auto-size a row to fit wrapped text, so
    # this is a trial-and-error estimate of how tall each wrapped
    # paragraph will render at the column width above — a small,
    # hardcoded assumption, flagged here rather than left unexplained.
    WRAPPED_PARAGRAPH_ROW_HEIGHT = 90

    METHODOLOGY = (
        "This list was compiled using an LLM's (Claude's) trained knowledge of Spanish "
        "vocabulary, informed by the general shape of published Spanish word-frequency "
        "research (e.g. RAE corpora, Mark Davies' 'A Frequency Dictionary of Spanish'). "
        "It is a knowledge-based approximation, not the output of a live statistical "
        "frequency count run against a specific text corpus -- no such corpus-analysis "
        "tool was executed for this task. The ~1000 words selected represent core, "
        "high-frequency Spanish vocabulary spanning function words (pronouns, "
        "prepositions, conjunctions), the most common verbs and adjectives, and "
        "everyday nouns across common life topics."
    )
    ORGANIZATION = (
        "Words are grouped into topical sections (e.g. Family & People, Food & Drink, "
        "Verbs - Core Actions). Within each topic, words are sorted alphabetically by "
        "the Spanish term (accent-insensitive). The 'Word List' sheet lays the full "
        "topic-by-topic list out across three side-by-side Spanish/English column "
        "pairs, reading top-to-bottom within the first pair, then continuing at the "
        "top of the second pair, then the third -- a compact, newspaper-style layout "
        "for a list this long. A topic's word block may therefore continue from the "
        "bottom of one column pair to the top of the next."
    )

    def write(self, workbook: Workbook, context: RenderContext) -> None:
        worksheet = workbook.create_sheet(self.SHEET_TITLE)
        worksheet.sheet_view.showGridLines = False  # a prose page reads cleaner without them
        worksheet.column_dimensions["A"].width = self.COLUMN_WIDTH

        next_row = self._write_title_and_prose(worksheet, context.theme, context)
        self._write_topic_breakdown(worksheet, next_row, context)

    def _write_title_and_prose(self, worksheet, theme: Theme, context: RenderContext) -> int:
        row = 1
        worksheet.cell(row=row, column=1, value="1000 Most Common Spanish Words, by Topic").font = theme.title_font
        row += 2

        row = self._write_paragraph(worksheet, row, "Methodology", self.METHODOLOGY, theme)
        row = self._write_paragraph(worksheet, row, "Organization", self.ORGANIZATION, theme)

        worksheet.cell(row=row, column=1, value="Contents").font = theme.heading_font
        row += 1
        worksheet.cell(row=row, column=1, value=f"Total words: {context.target_total}").font = theme.body_font
        row += 1
        worksheet.cell(row=row, column=1, value=f"Topics: {len(context.topics)}").font = theme.body_font
        row += 2
        return row

    def _write_paragraph(self, worksheet, row: int, heading: str, text: str, theme: Theme) -> int:
        worksheet.cell(row=row, column=1, value=heading).font = theme.heading_font
        row += 1
        cell = worksheet.cell(row=row, column=1, value=text)
        cell.font = theme.body_font
        # wrap_text=True lets Excel/LibreOffice wrap this long string within
        # the (wide) column; it does NOT insert its own line breaks or
        # resize the row, which is why WRAPPED_PARAGRAPH_ROW_HEIGHT above
        # has to be set manually.
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        worksheet.row_dimensions[row].height = self.WRAPPED_PARAGRAPH_ROW_HEIGHT
        return row + 2

    def _write_topic_breakdown(self, worksheet, row: int, context: RenderContext) -> None:
        theme = context.theme
        worksheet.cell(row=row, column=1, value="Topic sections (in list order):").font = theme.heading_font
        row += 1
        for topic in context.topics:
            # Read back from `context.topics` (post-curation) rather
            # than from config.TOPIC_SIZE_TARGETS — i.e. this reports
            # what the workbook *actually* contains, not what the
            # configuration *asked for*. The two are guaranteed equal
            # by the Controller's own check before rendering ever
            # starts, but computing it here means this line can never
            # silently drift out of sync with the Word List sheet, even
            # if the curation logic changes later.
            worksheet.cell(row=row, column=1, value=f"  • {topic.name}  ({len(topic)} words)").font = theme.body_font
            row += 1
        row += 1
        worksheet.cell(row=row, column=1, value=f"Generated {context.generated_on.isoformat()}.").font = theme.note_font


class WordListSheetWriter(SheetWriter):
    """
    Writes the actual 3-column-pair Spanish/English table.

    This class only knows how to lay out *already-computed* rows and
    columns (from context.columns) into the sheet — it has no idea how
    those rows were built, sorted, or chosen. Rendering one row's
    *content* is delegated to that row object's own `render()` method
    (see layout.Row) — this class just tells each row where on the
    sheet it goes.
    """

    SHEET_TITLE = "Word List"
    COLUMN_PAIRS = [(1, 2), (3, 4), (5, 6)]  # (A,B), (C,D), (E,F)
    SPANISH_COLUMN_WIDTH = 22
    # English translations run noticeably longer than Spanish words,
    # hence the wider second column in each pair.
    ENGLISH_COLUMN_WIDTH = 34

    def write(self, workbook: Workbook, context: RenderContext) -> None:
        worksheet = workbook.create_sheet(self.SHEET_TITLE)
        worksheet.sheet_view.showGridLines = False

        self._write_column_captions(worksheet, context.theme)

        # Freeze the header row so it stays visible while scrolling down
        # through ~340 rows of words — "A2" means "everything from row
        # 2 down can scroll; row 1 (and no columns) stays pinned."
        worksheet.freeze_panes = "A2"
        worksheet.row_dimensions[1].height = 20

        self._write_rows(worksheet, context.columns, context.theme)

        # If this workbook is ever printed, repeat row 1 (the
        # Spanish/English captions) at the top of every printed page —
        # otherwise only page 1 would show which column is which.
        worksheet.print_title_rows = "1:1"

    def _write_column_captions(self, worksheet, theme: Theme) -> None:
        for col_es, col_en in self.COLUMN_PAIRS:
            for column, label in ((col_es, "Spanish"), (col_en, "English")):
                cell = worksheet.cell(row=1, column=column, value=label)
                cell.font = theme.caption_font
                cell.fill = theme.caption_fill
                cell.alignment = Alignment(horizontal="left", vertical="center")
            worksheet.column_dimensions[get_column_letter(col_es)].width = self.SPANISH_COLUMN_WIDTH
            worksheet.column_dimensions[get_column_letter(col_en)].width = self.ENGLISH_COLUMN_WIDTH

    def _write_rows(self, worksheet, columns, theme: Theme) -> None:
        # zip() walks the already-folded row chunks together with their
        # column-pair positions, so chunk 1 goes into columns A/B, chunk
        # 2 into C/D, chunk 3 into E/F — in one loop, rather than three
        # nearly-identical copy-pasted blocks. Each Row renders itself
        # (layout.Row.render) — this method only ever decides *where*
        # a row goes, never *what* it draws.
        for column_rows, (col_es, col_en) in zip(columns, self.COLUMN_PAIRS):
            for offset, row in enumerate(column_rows):
                row_number = offset + 2  # row 1 is the caption row; data starts at row 2
                row.render(worksheet, row_number, col_es, col_en, theme)
