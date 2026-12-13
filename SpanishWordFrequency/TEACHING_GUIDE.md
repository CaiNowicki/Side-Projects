# Teaching Guide: Spanish Word Frequency List

This branch (`claude/spanish-word-frequency-teaching`) takes the same project as
`master` — a 1000-word Spanish/English vocabulary spreadsheet — and rebuilds its
code as a worked example of **object-oriented analysis and design (OOAD)**:
single-responsibility classes, small interfaces, and dependency injection, applied
to a real, non-trivial, still-small program. If you're comfortable with Python but
want to see *why* a codebase gets split into this many small pieces instead of one
script, read this top to bottom. It also doubles as ordinary documentation of what
the code does and why — the two goals turned out to be the same document.

The code itself is also written to be read, not just run: every module has a
docstring, and the trickier decisions are explained inline, right where they
happen. This guide is the map; the files are the territory.

## Where to start

```
SpanishWordFrequency/
├── data.py              # raw word list: {topic_name: [(spanish, english), ...]}
├── build.py             # composition root — run this
├── spanish_words/       # the package that does the actual work
│   ├── models.py        # WordEntry, Topic — plain data
│   ├── config.py        # the numbers (word counts) that define "what"
│   ├── repository.py    # reads data.py's raw dict into Topic objects
│   ├── curation.py       # dedupe + cap each topic to its target size
│   ├── sorting.py        # alphabetize, accent-insensitively
│   ├── layout.py         # arrange Topics into rows, fold rows into columns
│   ├── styling.py        # every font/color/border, in one place
│   ├── context.py       # bundle of data every sheet-writer needs
│   ├── rendering.py     # draw the Overview sheet and Word List sheet
│   └── pipeline.py      # the Controller that runs the whole sequence
└── Spanish_1000_Word_Frequency_List.xlsx
```

Run it with:

```
python3 -m pip install openpyxl
python3 build.py
```

Read it in roughly this order: `models.py` → `repository.py` → `curation.py` →
`sorting.py` → `layout.py` → `styling.py` → `context.py` → `rendering.py` →
`pipeline.py` → `build.py`. That's the order data flows through the system, and
it's also dependency order — nothing early in that list imports from anything
later in it.

## The problem, in one paragraph

Turn a hand-written, over-generous list of ~1125 unique Spanish words (grouped
into 27 topics) into a workbook containing *exactly* 1000 words — deduplicated,
with a deliberately chosen number kept from each topic, alphabetized within each
topic, and laid out across 3 side-by-side Spanish/English column pairs (per the
user's spec), plus an "Overview" sheet explaining how the list was built. Nothing
about that problem *requires* object orientation — a single script can do it (an
earlier, heavily-commented version on this same branch did, before this
rewrite). The OOAD version exists to demonstrate how to decompose that script
into pieces that are each easy to understand, test, and change in isolation.

## Before and after, at a glance

`master`'s `build.py` is one file: a flat sequence of module-level statements
that does every job below, in order, with no class boundaries between them. The
teaching branch splits the same eight jobs into eight collaborators, each
reachable only through the Controller (`pipeline.py`) that the composition root
(`build.py`) builds:

```mermaid
flowchart TB
    subgraph BEFORE["BEFORE — master/build.py (one script, no class boundaries)"]
        M["build.py<br/>━━━━━━━━━━━━━━━━━━━━<br/>1. dedupe words (keep first)<br/>2. cap each topic to a target size<br/>3. alphabetize, accent-insensitively<br/>4. build header + word rows<br/>5. fold rows into 3 columns<br/>6. define fonts / fills / borders<br/>7. draw the Overview sheet<br/>8. draw the Word List sheet<br/>...then save the .xlsx"]
    end

    subgraph AFTER["AFTER — teaching branch: one class per job"]
        direction TB
        BB["build.py<br/>(composition root —<br/>constructs everything below)"] --> P["pipeline.py<br/>SpanishWordWorkbookBuilder<br/><i>(Controller — runs the sequence)</i>"]
        P -->|"1. load()"| R["repository.py<br/>WordListRepository"]
        P -->|"2+3. apply()"| C["curation.py<br/>Deduplicator, TopicCapper<br/>→ CurationPipeline"]
        P -->|"4. sort()"| S["sorting.py<br/>TopicSorter"]
        P -->|"5+6. build(), fold()"| L["layout.py<br/>RowSequenceBuilder, ColumnFolder<br/>TopicHeaderRow, WordRow"]
        P -->|"7+8. write()"| RE["rendering.py<br/>OverviewSheetWriter<br/>WordListSheetWriter"]
        RE -->|"style lookups"| T["styling.py<br/>Theme"]
    end

    BEFORE -. "refactored into" .-> AFTER
```

The numbers on the "AFTER" arrows line up with the numbered jobs inside the
"BEFORE" box — same work, now one class per job, each reachable only through
the interface it implements (`WordListRepository`, `CurationStep`,
`SortKeyStrategy`, `Row`, `SheetWriter`). The sections below walk through each
box on the right in the order data flows through it.

## Walking through the pipeline

### 1. `models.py` — the nouns

`WordEntry` (one Spanish/English pair) and `Topic` (a named list of `WordEntry`)
are *plain data* — no sorting, no file I/O, no rendering. Every other module
passes these two shapes around. Keeping "what a word/topic *is*" separate from
"what happens to it" means the rest of the package can be organized around
*verbs* (`Deduplicator`, `TopicSorter`, `ColumnFolder`) instead of growing a
`Topic` class with sort methods, render methods, dedupe methods, and so on
bolted onto it.

`WordEntry` is an immutable (`frozen=True`) dataclass: once built from a raw
tuple, nothing downstream should edit it in place, only read or reorder it.
`Topic` stays mutable, because `TopicSorter` genuinely does reorder `topic.words`
later — the mutability is intentional and limited to that one operation.

### 2. `repository.py` — reading the raw data

`WordListRepository` is an **interface** (an `abc.ABC` with one abstract method,
`load()`) and `StaticWordListRepository` is its only implementation, wrapping
`data.py`'s hardcoded dict. Nothing past this point in the pipeline — not
`CurationPipeline`, not `TopicSorter`, not either `SheetWriter` — knows or cares
that the data came from a Python dict in a file called `data.py`. If the word
list ever moved to a CSV file, a spreadsheet, or a small database, only this one
module would need a new implementation of `WordListRepository`; every other class
in the package is written against the interface, not the concrete source.

### 3. `curation.py` — cleaning the list down to size

Two rules, each its own class implementing `CurationStep` (another one-method
interface):

- **`Deduplicator`** drops a Spanish word if it already appeared earlier under
  another topic. This matters because a few words are genuine homonyms — "bajo"
  means both "under" (preposition) and "short/low" (adjective); "frío" means both
  "cold" (noun) and "cold" (adjective) — and both meanings got written down once
  each while drafting the raw list. Whichever topic lists the word *first* wins;
  later repeats are silently dropped. That's a simple, predictable rule, not the
  only possible one (a different project might instead merge both glosses into
  one cell) — it was chosen for simplicity.

- **`TopicCapper`** trims each topic down to an exact, pre-chosen size, using a
  table of target sizes it's handed (not computed itself). The target numbers
  live in `config.py`; `TopicCapper` just enforces whatever mapping it's given.
  This split matters because of a real mistake made and then corrected while
  building this project: an earlier version of the capping logic repeatedly
  trimmed one word from whichever topic was *currently* the largest, until the
  total matched. That sounds fair, but a topic that starts largest (Verbs,
  Adjectives) *stays* largest for most of the trimming, so it absorbs almost all
  the cuts — in practice, "Verbs - Core Actions" got shrunk from 159 words down to
  76, cutting essential everyday verbs for no reason other than that category
  having been drafted with more entries. Real Spanish word frequency doesn't work
  that way: verbs and adjectives genuinely make up a larger share of the top
  1000 words than, say, sports vocabulary. The fix was to stop computing sizes
  algorithmically and instead hand-pick them (see `config.TOPIC_SIZE_TARGETS`),
  with `TopicCapper` reduced to just *enforcing* a table someone else decided —
  a clean split between "what the numbers should be" and "how a cap gets
  applied."

`CurationPipeline` just runs a list of `CurationStep`s in order, each one's
output feeding the next one's input. It has no idea what a "duplicate" or a
"cap" is — it's a **GRASP Pure Fabrication**: there's no real-world "curation
pipeline" object in the domain of Spanish vocabulary; this class was invented
purely to keep "run steps in sequence" out of the steps themselves, so each step
stays focused on its own one rule and never needs to know whether it's first,
last, or alone.

### 4. `sorting.py` — accent-insensitive alphabetizing

Plain Python string sorting is byte-by-byte on Unicode code points, which would
sort "ángel" *after* every unaccented word (since "á" has a higher code point
than "z") — not how a Spanish dictionary, or a learner, expects a word list
ordered. `AccentInsensitiveSpanishSort` fixes this with
`unicodedata.normalize("NFKD", ...)`, which decomposes "á" into "a" plus a
separate combining accent-mark character; stripping those marks out gives a key
where "á" and "a" compare equal.

It's worth being honest about a shortcut here: official RAE dictionary order also
treats "ñ" as its own letter, sorted after all of "n" and before "o" — this
simple accent-stripping rule doesn't model that, intermixing "ñ" words with plain
"n" words instead. That was judged not worth the extra complexity for this list,
which has only a handful of ñ-words. If it mattered later, it would become a
*second* implementation of `SortKeyStrategy` (the interface), not a rewrite of
the first — `TopicSorter` depends on the interface, never on one hardcoded
notion of "alphabetical," so a different strategy slots in with no change to
`TopicSorter` itself.

### 5. `layout.py` — rows, and folding them into columns

Two unrelated jobs, two sets of classes:

- `Row` is an interface with one method, `render(worksheet, row_number, col_es,
  col_en, theme)`. `TopicHeaderRow` (a merged, shaded banner) and `WordRow` (an
  ordinary Spanish/English pair) both implement it. This replaces what would
  otherwise be an `if row.kind == "header": ... else: ...` branch inside the
  rendering loop with polymorphism: the loop just calls `row.render(...)` and
  the right behavior happens, whichever subclass it is.

- `RowSequenceBuilder` flattens a list of `Topic`s into one flat list of `Row`
  objects (a header, then its words, per topic). `ColumnFolder` then splits that
  flat list into `N` side-by-side chunks — filling the first chunk completely
  before starting the next, like a printed glossary splitting a long list across
  multiple columns on a page. `ColumnFolder` has no real-world counterpart in the
  Spanish-vocabulary domain this is modeling — it's a **GRASP Pure
  Fabrication**, invented purely to isolate "split a sequence into N parts" away
  from both row-rendering and sheet-assembly.

One consequence worth knowing, not a bug: because this is a mechanical
"first third / second third / final third" split of one continuous list, a topic
that straddles a column boundary has its header in one column and its last few
words continuing at the top of the next, with no repeated header — the same way
a newspaper article "continues on the next column" without reprinting its
headline.

### 6. `styling.py` — one place for every visual choice

`Theme` takes a handful of raw inputs (a font name, a few hex colors) and
derives every specific `Font`/`PatternFill`/`Border` object from them in
`__post_init__`. Neither `Row` subclass nor either `SheetWriter` ever constructs
an openpyxl style object itself — they ask `Theme` for, say, "the font a topic
header should use." Changing the whole color scheme is a one-class edit here, not
a find-and-replace through every file that draws a cell.

### 7. `context.py` — why this tiny file exists at all

`RenderContext` is just a frozen dataclass bundling the data every sheet writer
needs: the curated/sorted topics, the folded columns, the `Theme`, and a couple
of bookkeeping values. It gets its *own* module, separate from both
`pipeline.py` (which builds it) and `rendering.py` (which consumes it), to avoid
a circular import: `pipeline.py` needs to know about `SheetWriter` (it accepts a
list of them), and `rendering.py`'s writers need to know about `RenderContext`.
If `RenderContext` lived inside `pipeline.py`, `rendering.py` would have to
import `pipeline.py` while `pipeline.py` imports `rendering.py` — a cycle.
Putting the shared shape in its own leaf module, depending on neither, lets both
of the others depend on *it* instead of on each other.

### 8. `rendering.py` — drawing the two sheets

`SheetWriter` is the interface (`write(workbook, context)`); `OverviewSheetWriter`
and `WordListSheetWriter` are its two implementations. Each one only knows how to
draw *its own* sheet — `OverviewSheetWriter` has no idea the Word List sheet
exists, and vice versa. Inside `OverviewSheetWriter`, `write()` itself is broken
into three small private helpers (`_write_title_and_prose`, `_write_paragraph`,
`_write_topic_breakdown`), each doing exactly one job, rather than one long
method with every statement inlined.

### 9. `pipeline.py` — the Controller

`SpanishWordWorkbookBuilder` is the **GRASP Controller**: the one object that
knows the overall use case as a sequence of steps, but performs none of them
itself. Its constructor takes every collaborator it needs (a repository, a
curation pipeline, a sorter, a column folder, a list of sheet writers, a theme, a
target total, and even — see below — a way to get today's date), and `build()`
reads almost like pseudocode:

```python
topics = self._repository.load()
topics = self._curation.apply(topics)
# ...verify the total...
self._sorter.sort(topics)
rows = RowSequenceBuilder.build(topics)
columns = self._column_folder.fold(rows)
# ...build a RenderContext, create a Workbook, run each SheetWriter...
```

The `date_provider` parameter (defaulting to `date.today`) is a small but real
example of **dependency injection for testability**: calling `date.today()`
directly inside `build()` would make the Overview sheet's "Generated on ..."
line different every time the script runs, with no way to pin it down in a
test. Accepting *a function that returns a date* instead means a test can pass
`lambda: date(2026, 1, 1)` and get a reproducible result.

### 10. `build.py` — the composition root

Every file inside `spanish_words/` talks only in interfaces. Something,
somewhere, has to actually write `Deduplicator()` and `TopicCapper(...)` and
hand them to a `CurationPipeline` — dependency injection has to bottom out in one
concrete place. `build.py` is that place, and the *only* one: it's a short
script whose entire job is constructing real objects and wiring them together,
then calling `.build()` and saving the result. Nothing inside `spanish_words/`
imports `build.py`, and `build.py` is the only file that imports `data.py`
directly.

## OOAD lens: SOLID and GRASP in this codebase

### SOLID

**Single Responsibility Principle.** Every class in `spanish_words/` has one
reason to change: `Deduplicator` changes only if the dedup rule changes;
`TopicCapper` only if the capping rule changes; `AccentInsensitiveSpanishSort`
only if the sort rule changes; `Theme` only if a visual choice changes;
`ColumnFolder` only if the column-splitting rule changes. Compare this to the
single-script version of this project (still visible in this branch's git
history): one file did data loading, deduping, capping, sorting, row-building,
column-folding, *and* two sheets' worth of rendering, all as one linear
sequence of top-level statements — a change to any one concern risked touching
code for an unrelated one.

**Open/Closed Principle.** New behavior is added by writing a *new* class, not
editing an existing one. A third kind of row (say, a section divider) would be a
new `Row` subclass — `WordListSheetWriter`'s rendering loop, which just calls
`row.render(...)`, needs no change. A new curation rule is a new `CurationStep`
subclass, dropped into the list passed to `CurationPipeline` — `Deduplicator`
and `TopicCapper` are untouched. A different sort rule (one that treats "ñ"
specially) is a new `SortKeyStrategy` — `TopicSorter` doesn't change.

**Liskov Substitution Principle.** Anywhere a `Row` is expected,
`TopicHeaderRow` and `WordRow` are interchangeable — the caller never
special-cases which one it has. Same for `CurationStep`'s two implementations
inside `CurationPipeline`, and for `SheetWriter`'s two implementations inside
`SpanishWordWorkbookBuilder`.

**Interface Segregation Principle.** Every interface in this package
(`WordListRepository`, `CurationStep`, `SortKeyStrategy`, `Row`, `SheetWriter`)
has exactly **one** abstract method. None of them force an implementer to
support behavior it doesn't need — a `SheetWriter` is never asked to also know
how to sort, and a `CurationStep` is never asked to also know how to render.

**Dependency Inversion Principle.** The high-level policy classes depend on
abstractions, not on concrete detail: `TopicSorter` depends on
`SortKeyStrategy`, not on a specific accent-stripping function;
`SpanishWordWorkbookBuilder` depends on `WordListRepository`, `CurationPipeline`,
`TopicSorter`, `ColumnFolder`, and `SheetWriter`, never on
`StaticWordListRepository`, `Deduplicator`, or `OverviewSheetWriter` by name. The
concrete choices are made exactly once, in `build.py`.

### GRASP

**Information Expert.** `Theme` owns every styling value, so it's the class
responsible for producing ready-to-use `Font`/`PatternFill`/`Border` objects —
no other class reaches in and builds its own. `Topic` owns its word list, so it
answers `len(topic)` itself rather than some other class reaching into
`topic.words`.

**Creator.** `RowSequenceBuilder` is the class that creates `Row` objects,
because it's the one holding the `Topic`/`WordEntry` data a `Row` is built
*from* — the same object that has the data needed to construct something is the
one that constructs it.

**Controller.** `SpanishWordWorkbookBuilder` is the single entry point for the
"build the workbook" use case — a caller (`build.py`) talks to this one object,
which coordinates every specialist collaborator, rather than the caller having
to orchestrate seven different classes itself.

**Low Coupling / High Cohesion.** `layout.py`'s row-rendering classes
(`TopicHeaderRow`, `WordRow`) know nothing about `ColumnFolder`, and
`ColumnFolder` knows nothing about how a row draws itself — each stays cohesive
(one clear job) and loosely coupled to the rest (connected only through the
small `Row` interface and plain lists).

**Pure Fabrication.** `CurationPipeline` and `ColumnFolder` don't correspond to
anything in the real-world domain of "a Spanish vocabulary list" — no person
would describe a vocabulary list as having a "curation pipeline" or a "column
folder" inside it. Both were invented purely to keep one narrow technical
responsibility (sequencing steps; splitting a list into N parts) out of classes
that otherwise would have had to absorb it.

**Indirection / Protected Variations.** `WordListRepository` sits between the
pipeline and `data.py`'s actual on-disk shape. If that shape changed entirely —
a CSV file, a database — every other class in the package is protected from
that change, because none of them talk to `data.py` directly; they talk to the
`WordListRepository` interface.

**Polymorphism.** The `if kind == "header": ... else: ...` branch that existed
in the original single-script version is gone, replaced by `Row.render()` being
implemented differently by `TopicHeaderRow` and `WordRow`. The caller doesn't
branch on type; it just calls the method.

## A caveat worth repeating from the Overview sheet

This word list was compiled from an LLM's (Claude's) trained knowledge of
Spanish vocabulary, shaped by the general patterns of published frequency
research — not generated by running an actual corpus-frequency tool over a body
of Spanish text. The *data* carries that caveat (on the workbook's Overview
sheet); this guide is about the *code* that turns that data into a spreadsheet,
and the two concerns are intentionally kept separate — a reader interested in
one doesn't have to wade through the other.
