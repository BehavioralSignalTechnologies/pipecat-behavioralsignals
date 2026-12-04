#
# Copyright (c) 2026, Behavioral Signal Technologies, Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The signals sent to the LLM, and how a Behavioral Signals result becomes one."""

from dataclasses import dataclass

from behavioralsignals.models import ResultItem
from pipecat.expressive.perception import (
    PerceptionTerm,
    PerceptionSignal,
    PerceptionCapabilities,
)


_FROM_VOICE = "Read from the voice, not the words, over the whole turn."

# Each signal has the name of its Behavioral Signals task, except emotion, which is
# voice_emotion: Pipecat Tone's emotion is read from the words, and merging would mix them.
_SIGNAL_NAMES = {"emotion": "voice_emotion"}

CAPABILITIES = PerceptionCapabilities(
    signals=[
        PerceptionTerm(
            "voice_emotion",
            f"The emotion in the voice. {_FROM_VOICE}",
            ["happy", "angry", "sad", "neutral"],
        ),
        PerceptionTerm(
            "strength",
            f"Arousal: the energy in the voice. {_FROM_VOICE}",
            ["strong", "weak", "neutral"],
        ),
        PerceptionTerm(
            "positivity",
            f"Valence: how positive the tone of voice is. {_FROM_VOICE}",
            ["positive", "negative", "neutral"],
        ),
        PerceptionTerm(
            "speaking_rate",
            f"How fast the user speaks, compared to speakers in general. {_FROM_VOICE}",
            ["fast", "slow", "normal"],
        ),
        PerceptionTerm(
            "hesitation",
            f"Whether the user sounds hesitant. {_FROM_VOICE}",
            ["yes", "no"],
        ),
        PerceptionTerm(
            "engagement",
            f"Whether the user sounds involved or detached. {_FROM_VOICE}",
            ["engaged", "withdrawn", "neutral"],
        ),
        PerceptionTerm(
            "intensity",
            f"How intense the emotion is, from 0 to 1, whichever emotion it is. {_FROM_VOICE}",
        ),
    ]
)

# The least audio a reading must share with a turn to count for it, so that a reading that ends
# just past a turn's end does not become the reading of a short next turn.
MIN_OVERLAP_S = 0.1
# A label other than neutral that reaches this in one reading of a turn counts at that peak, not
# at its mean over the turn, so that a short burst in a long calm turn is not averaged away.
PEAK_THRESHOLD = 0.5
# The least share of a reading that must lie inside a turn for its peak to count, so that the
# reading of a long turn's end does not set the peak of a short reply after it.
MIN_PEAK_SHARE = 0.5

_NEUTRAL = "neutral"
_PEAK_SIGNALS = {"voice_emotion", "strength", "positivity", "engagement"}

_TASK_NAMES = {signal: task for task, signal in _SIGNAL_NAMES.items()}
_TASKS = {_TASK_NAMES.get(term.name, term.name) for term in CAPABILITIES.signals}


@dataclass(frozen=True)
class Reading:
    """One signal read over a span of the user's audio, in seconds from the first audio.

    Parameters:
        start: Where the span starts.
        end: Where the span ends.
        signal: The signal read over the span.
    """

    start: float
    end: float
    signal: PerceptionSignal

    def overlap(self, start: float, end: float) -> float:
        """How much audio this reading's span shares with the span from `start` to `end`.

        Args:
            start: Where the other span starts.
            end: Where the other span ends.

        Returns:
            The shared seconds, 0.0 when none.
        """
        return max(0.0, min(self.end, end) - max(self.start, start))


def merge_readings(readings: list[Reading], start: float, end: float) -> list[PerceptionSignal]:
    """One signal per signal name, merged from the readings that count for a span.

    A reading counts with the seconds it shares with the span, and not at all under
    `MIN_OVERLAP_S`. A value is the weighted mean. A label is its weighted mean, except that a
    label of emotion, strength, positivity or engagement other than neutral takes its highest
    confidence in a reading with at least `MIN_PEAK_SHARE` of it inside the span, when that
    reaches `PEAK_THRESHOLD`. Labels are sorted by score, so such a label keeps its peak score
    but comes after neutral when neutral's mean is higher.

    Args:
        readings: The readings to merge, in any order.
        start: Where the span starts.
        end: Where the span ends.

    Returns:
        The merged signals in the order of `CAPABILITIES`, labels likeliest first, every number
        rounded to two decimals. Empty when no reading counts.
    """
    counted: dict[str, list[tuple[float, bool, PerceptionSignal]]] = {}
    for reading in readings:
        weight = reading.overlap(start, end)
        if weight >= MIN_OVERLAP_S:
            peaks = weight >= MIN_PEAK_SHARE * (reading.end - reading.start)
            counted.setdefault(reading.signal.name, []).append((weight, peaks, reading.signal))
    return [
        _merged(term.name, counted[term.name])
        for term in CAPABILITIES.signals
        if term.name in counted
    ]


def _merged(name: str, weighted: list[tuple[float, bool, PerceptionSignal]]) -> PerceptionSignal:
    total = sum(weight for weight, _, _ in weighted)
    if weighted[0][2].value is not None:
        value = sum(weight * signal.value for weight, _, signal in weighted) / total
        return PerceptionSignal(name, value=round(value, 2))
    mean: dict[str, float] = {}
    peak: dict[str, float] = {}
    for weight, peaks, signal in weighted:
        for label, confidence in signal.labels:
            mean[label] = mean.get(label, 0.0) + weight * confidence / total
            if peaks:
                peak[label] = max(peak.get(label, 0.0), confidence)
    if name in _PEAK_SIGNALS:
        for label, highest in peak.items():
            if label != _NEUTRAL and highest >= PEAK_THRESHOLD:
                mean[label] = highest
    labels = [(label, round(score, 2)) for label, score in mean.items()]
    return PerceptionSignal(name, labels=sorted(labels, key=lambda label: -label[1]))


def reading_of(item: ResultItem, offset: float) -> Reading | None:
    """The reading of a result, moved by `offset` seconds.

    Args:
        item: A result of the stream.
        offset: Where the stream's audio starts, in seconds from the first audio.

    Returns:
        The reading, or None for a task that is not sent, a result that is not of a segment, or
        a result with a value missing.
    """
    if item.task not in _TASKS or item.st is None or item.et is None or not _complete(item):
        return None
    if item.level is not None and item.level != "segment":
        return None
    return Reading(offset + item.st, offset + item.et, _signal_of(item))


def _complete(item: ResultItem) -> bool:
    """Whether the result has every value its signal needs."""
    if not item.prediction:
        return False
    if item.task == "intensity":
        return item.prediction[0].score is not None
    return all(p.label is not None and p.posterior is not None for p in item.prediction)


def _signal_of(item: ResultItem) -> PerceptionSignal:
    if item.task == "intensity":
        return PerceptionSignal("intensity", value=float(item.prediction[0].score))
    labels = [(p.label, float(p.posterior)) for p in item.prediction]
    name = _SIGNAL_NAMES.get(item.task, item.task)
    return PerceptionSignal(name, labels=sorted(labels, key=lambda label: -label[1]))
