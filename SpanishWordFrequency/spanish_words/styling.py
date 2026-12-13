# -*- coding: utf-8 -*-
"""
styling.py — Theme: the single place every visual choice in the
generated workbook (font, color, border, which columns are wide) gets
defined.

GRASP Information Expert: the object that holds styling *data* (a font
name, a handful of colors) is also the object responsible for building
and handing out the ready-to-use openpyxl Font/PatternFill/Border
*objects* built from that data. Neither the Row classes in layout.py
nor the SheetWriters in rendering.py ever construct a Font(...) or
PatternFill(...) themselves — they ask a Theme for e.g. "the font a
topic header should use." That means changing the whole workbook's
color scheme, or swapping Arial for another font, is a one-class edit
here, not a search-and-replace through every file that draws a cell.
"""
from dataclasses import dataclass, field

from openpyxl.styles import Border, Font, PatternFill, Side


@dataclass
class Theme:
    """
    Constructed from a handful of raw choices (font name, a few hex
    colors) — see the fields below — and derives every specific
    Font/PatternFill/Border object it hands out from those few inputs,
    in `__post_init__`. Callers only ever set the raw fields; the
    derived style objects (`caption_font`, `topic_fill`, etc.) are
    computed, not passed in.
    """

    # --- raw inputs --------------------------------------------------------
    font_name: str = "Arial"
    accent_color: str = "1F4E78"       # deep blue: headings, captions, topic text
    topic_fill_color: str = "DDEBF7"   # pale blue: topic-header banner background
    border_color: str = "D9D9D9"       # faint gray: rule under each word row
    muted_text_color: str = "595959"   # gray: the "Generated on ..." footnote

    # --- derived style objects, filled in by __post_init__ below -----------
    # Declared with `init=False` so they can't be passed into the
    # constructor by mistake — they only ever come from the raw fields
    # above, never set independently.
    caption_font: Font = field(init=False, repr=False)
    caption_fill: PatternFill = field(init=False, repr=False)
    topic_font: Font = field(init=False, repr=False)
    topic_fill: PatternFill = field(init=False, repr=False)
    spanish_word_font: Font = field(init=False, repr=False)
    english_word_font: Font = field(init=False, repr=False)
    word_row_border: Border = field(init=False, repr=False)
    title_font: Font = field(init=False, repr=False)
    heading_font: Font = field(init=False, repr=False)
    body_font: Font = field(init=False, repr=False)
    note_font: Font = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Word List sheet styles
        self.caption_font = Font(name=self.font_name, size=11, bold=True, color="FFFFFF")
        self.caption_fill = PatternFill("solid", fgColor=self.accent_color)
        self.topic_font = Font(name=self.font_name, size=11, bold=True, color=self.accent_color)
        self.topic_fill = PatternFill("solid", fgColor=self.topic_fill_color)
        self.spanish_word_font = Font(name=self.font_name, size=11, bold=True)
        self.english_word_font = Font(name=self.font_name, size=11)
        self.word_row_border = Border(bottom=Side(style="thin", color=self.border_color))

        # Overview sheet styles
        self.title_font = Font(name=self.font_name, size=16, bold=True, color=self.accent_color)
        self.heading_font = Font(name=self.font_name, size=12, bold=True, color=self.accent_color)
        self.body_font = Font(name=self.font_name, size=11)
        self.note_font = Font(name=self.font_name, size=10, italic=True, color=self.muted_text_color)
