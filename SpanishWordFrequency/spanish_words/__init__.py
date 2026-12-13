"""
spanish_words — turns the raw, hand-authored word list in ../data.py
into a formatted .xlsx workbook, organized as a small set of
single-purpose, interface-driven classes rather than one long script.

This package exists to be read, not just run. Each module below has a
docstring explaining what it's responsible for and, where relevant,
which object-oriented design principle (SOLID or GRASP) shaped that
choice:

    models.py      -- WordEntry, Topic: plain data, no behavior.
    config.py      -- the numbers that define *what* the finished list
                       looks like (word counts), separate from *how*
                       they're enforced or rendered.
    repository.py  -- WordListRepository interface + the concrete
                       adapter that reads data.py's raw dict.
    curation.py    -- CurationStep interface + Deduplicator/TopicCapper,
                       chained by CurationPipeline.
    sorting.py     -- SortKeyStrategy interface + the accent-insensitive
                       rule, applied by TopicSorter.
    layout.py      -- Row interface + TopicHeaderRow/WordRow, plus the
                       classes that arrange Topics into rows and fold
                       rows into side-by-side columns.
    styling.py      -- Theme: every font/color/border choice, in one place.
    context.py      -- RenderContext: the bundle of computed data every
                       SheetWriter reads from.
    rendering.py   -- SheetWriter interface + the two concrete sheet
                       writers (Overview, Word List).
    pipeline.py    -- SpanishWordWorkbookBuilder: the Controller that
                       runs load -> curate -> sort -> lay out -> render,
                       delegating every step to a collaborator.

The composition root -- the one place that constructs concrete classes
and wires them together -- is ../build.py, not this package. See
TEACHING_GUIDE.md (one directory up) for the full walkthrough, including
a section mapping each SOLID/GRASP principle to the classes that
demonstrate it.
"""
