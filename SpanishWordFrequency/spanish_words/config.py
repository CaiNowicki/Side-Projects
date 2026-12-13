# -*- coding: utf-8 -*-
"""
config.py — the few numbers that define *what* the finished word list
should look like (how many words total, how many from each topic),
kept apart from *how* those numbers get enforced (that logic lives in
curation.TopicCapper) and *how* the workbook gets drawn (styling.Theme,
rendering.py).

Separating "what" from "how" like this means adjusting, say, how many
Verbs make the final cut is a one-line edit to the dictionary below,
with zero risk of needing to touch any curation or rendering code — and
conversely, changing *how* capping works (the algorithm in TopicCapper)
never requires touching these numbers.
"""

# Font used everywhere in the workbook. Professional, universally
# installed, and the project's default choice unless asked otherwise.
FONT_NAME = "Arial"

# How many words the finished workbook must contain, in total. The user
# asked for "the 1000 most common words" — a hard requirement, not a
# rough target.
TARGET_TOTAL = 1000

# Explicit, hand-picked per-topic caps. See curation.TopicCapper's
# docstring for the full reasoning behind these specific numbers —
# in short: small, closed-class grammar categories (pronouns,
# prepositions, ...) are barely trimmed, because every member of those
# short lists really is high-frequency; verbs and adjectives keep the
# largest allowances, because they make up an outsized share of any
# real frequency-ranked Spanish word list; narrower topics (sports,
# technology, colors) get smaller allowances.
TOPIC_SIZE_TARGETS = {
    "Pronouns": 34,
    "Articles & Determiners": 15,
    "Conjunctions": 20,
    "Prepositions": 25,
    "Question Words": 12,
    "Numbers": 35,
    "Time & Calendar": 45,
    "Adverbs": 52,
    "Adjectives - Descriptive": 95,
    "Verbs - Core Actions": 130,
    "Family & People": 34,
    "Body & Health": 42,
    "Emotions & Mind": 32,
    "Food & Drink": 55,
    "Colors": 13,
    "Clothing": 20,
    "Home & Household": 42,
    "Nature & Weather": 40,
    "Animals": 30,
    "Places, Geography & Directions": 36,
    "Transportation & Travel": 28,
    "Society, Government & Law": 28,
    "Work, Business & Money": 30,
    "Education & Language": 22,
    "Technology & Communication": 22,
    "Sports, Leisure & Entertainment": 20,
    "Abstract Concepts & Miscellaneous Nouns": 43,
}

# Fail fast, at import time, if this table and TARGET_TOTAL above ever
# drift apart — e.g. someone adds a topic, or nudges one number, without
# updating the other. Catching that here, with a message naming the
# actual sum, beats discovering it later as a confusing mismatch deep
# inside TopicCapper or the Controller.
_actual_sum = sum(TOPIC_SIZE_TARGETS.values())
assert _actual_sum == TARGET_TOTAL, (
    f"TOPIC_SIZE_TARGETS sums to {_actual_sum}, expected TARGET_TOTAL ({TARGET_TOTAL})"
)
