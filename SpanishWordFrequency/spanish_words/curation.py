# -*- coding: utf-8 -*-
"""
curation.py — cleans and shapes the raw word list before it's sorted
and rendered: removing accidental duplicates, then trimming each topic
down to its intended size.

Each cleaning rule is its own class (a CurationStep), and
CurationPipeline runs a list of them in order. Modeling it this way —
rather than one long function that does both jobs — means a new rule
can be added later as a new CurationStep subclass, without touching
Deduplicator, TopicCapper, or CurationPipeline itself (Single
Responsibility + Open/Closed). It's also why CurationPipeline can be
built fresh in a test with just one step, or with the two steps in a
different order, with no change to either step's code.
"""
from abc import ABC, abstractmethod
from typing import Dict, List, Sequence

from .models import Topic, WordEntry


class CurationStep(ABC):
    """
    Interface: "something that takes a list of Topics and returns a
    (possibly smaller) list of Topics." One method, one job — any
    cleaning rule that fits this shape can be dropped into a
    CurationPipeline.
    """

    @abstractmethod
    def apply(self, topics: List[Topic]) -> List[Topic]:
        ...


class Deduplicator(CurationStep):
    """
    Drops any Spanish word that has already appeared earlier in the
    topic list (case-insensitively).

    WHY THIS STEP EXISTS: data.py is hand-written, one topic at a time.
    A few Spanish words are genuine homonyms with two unrelated
    meanings — e.g. "bajo" means both "under" (a preposition) and
    "short/low" (an adjective); "frío" means both "cold" (a noun, in
    weather contexts) and "cold" (an adjective). Both meanings got
    written down once under each topic they belong to while drafting —
    fine for a human reading the draft, but a bug in the final
    spreadsheet: a frequency list shouldn't claim a word is "one of the
    1000 most common" twice, using up two of the 1000 slots for one
    word.

    WHY "KEEP FIRST OCCURRENCE, DROP THE REST": there's no single
    correct way to merge two different glosses for the same spelling
    into one row. The simplest, most predictable rule — applied here —
    is: whichever topic lists the word *first* (in the order topics
    were passed in, i.e. the order they appear in data.py) wins, and
    later repeats of the same Spanish word are silently dropped. That's
    a judgment call, not a law of nature; a different project might
    instead combine both glosses into one cell ("under / short, low").
    Keep-first was chosen for simplicity.
    """

    def apply(self, topics: List[Topic]) -> List[Topic]:
        seen: set = set()  # Spanish words (lowercased) already placed in the output
        curated: List[Topic] = []
        for topic in topics:
            kept: List[WordEntry] = []
            for word in topic.words:
                key = word.spanish.lower()  # case-insensitive: "Él"/"él" collide too
                if key in seen:
                    continue  # already used this Spanish word under an earlier topic
                seen.add(key)
                kept.append(word)
            # A new Topic, not a mutated one: apply() always returns a
            # fresh list rather than editing its input in place, so a
            # caller holding a reference to the original `topics` list
            # (e.g. in a test) still sees the pre-curation data.
            curated.append(Topic(topic.name, kept))
        return curated


class TopicCapper(CurationStep):
    """
    Trims each topic down to an explicit, pre-chosen size.

    WHY THIS STEP EXISTS: after Deduplicator runs, data.py still holds
    more unique words than the target total (roughly 1125, for a target
    of 1000) — by design. The list was authored generously so that
    trimming down to the final count could be a *deliberate editorial
    choice* about which topics deserve more of the slots, rather than
    an accident of whichever topic happened to run long while it was
    being drafted.

    THE NAIVE APPROACH THAT WAS TRIED AND REJECTED: an earlier version
    of this trimming logic just repeatedly removed one word from
    whichever topic was currently the largest, until the total matched.
    That sounds fair — always shrink the biggest offender — but it has
    a bad side effect: a topic that starts out the largest (Verbs,
    Adjectives) *stays* the largest for many rounds of trimming, so it
    absorbs almost all of the cuts. In practice that shrank
    "Verbs - Core Actions" from 159 words down to 76 — cutting
    genuinely essential, everyday verbs just because that category
    happened to be drafted with the most entries. Real Spanish usage
    doesn't work that way: verbs and adjectives really are a much
    larger share of the top 1000 words than, say, sports vocabulary, so
    an algorithm that flattens every topic toward the same size
    misrepresents actual word frequency.

    THE FIX: this class takes an explicit `target_sizes` mapping
    (topic name -> how many words to keep) instead of computing sizes
    itself. The actual numbers live in config.TOPIC_SIZE_TARGETS, where
    they were hand-picked by reasoning about how much of real
    high-frequency Spanish each topic should occupy — but TopicCapper
    itself doesn't know or care where the numbers came from; it just
    enforces whatever mapping it's handed. That separation is what lets
    the *numbers* change (config.py) without the *enforcement logic*
    (this class) ever needing to change, and vice versa.
    """

    def __init__(self, target_sizes: Dict[str, int]):
        self._target_sizes = dict(target_sizes)

    @property
    def target_total(self) -> int:
        """The total word count this capper will produce, once applied."""
        return sum(self._target_sizes.values())

    def apply(self, topics: List[Topic]) -> List[Topic]:
        topic_names = {topic.name for topic in topics}
        target_names = set(self._target_sizes)
        if topic_names != target_names:
            # Guard rail: the caller's topics and this capper's target-size
            # table must name the exact same set of topics. Without this
            # check, a typo'd or renamed topic in one place but not the
            # other would fail confusingly later (a KeyError deep in a
            # loop) instead of here, with a message naming the mismatch.
            raise ValueError(f"Topic/target mismatch: {topic_names ^ target_names}")

        capped: List[Topic] = []
        for topic in topics:
            cap = self._target_sizes[topic.name]
            if len(topic) < cap:
                # This would mean the caller's data doesn't actually have
                # enough *unique* words in this topic to meet the cap we
                # promised — i.e. target_sizes is lying about what's
                # available. Fail loudly rather than silently shipping a
                # topic short of its stated size.
                raise ValueError(f"{topic.name}: only {len(topic)} unique words, need {cap}")
            # Keep the first `cap` entries. Why the *first* ones, not a
            # random sample? data.py was authored with the most
            # essential, everyday words listed first within each topic,
            # and progressively more specialized/rare ones added
            # afterward — so "keep the first N" approximates "keep the
            # N most essential," the same reasoning Deduplicator applies
            # above.
            capped.append(Topic(topic.name, topic.words[:cap]))
        return capped


class CurationPipeline:
    """
    Runs a sequence of CurationStep objects, in order, each one's output
    feeding the next one's input.

    GRASP Pure Fabrication: there's no real-world "curation pipeline"
    object in the domain being modeled (Spanish vocabulary) — this
    class exists purely to keep one responsibility (running steps in
    order) out of the CurationStep subclasses themselves, so each of
    *those* can stay focused on its own single rule and never needs to
    know whether it's the first step, the last step, or the only step.
    """

    def __init__(self, steps: Sequence[CurationStep]):
        self._steps = list(steps)

    def apply(self, topics: List[Topic]) -> List[Topic]:
        for step in self._steps:
            topics = step.apply(topics)
        return topics
