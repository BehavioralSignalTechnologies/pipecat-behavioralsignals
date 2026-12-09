import pytest
from pipecat.expressive.perception import PerceptionSignal

from pipecat_behavioralsignals.signals import Reading, merge_readings


def labelled(name: str, start: float, end: float | None = None, **labels: float) -> Reading:
    """A `name` reading from `start` to `end`, 2 s by default."""
    end = start + 2 if end is None else end
    return Reading(start, end, PerceptionSignal(name, labels=list(labels.items())))


def emotion(start: float, end: float | None = None, **labels: float) -> Reading:
    return labelled("voice_emotion", start, end, **labels)


def intensity(start: float, value: float, seconds: float = 2) -> Reading:
    return Reading(start, start + seconds, PerceptionSignal("intensity", value=value))


def test_labels_take_the_mean_over_the_turn():
    readings = [
        emotion(0, neutral=0.8, angry=0.1),
        emotion(2, angry=0.8, neutral=0.1),
        emotion(4, neutral=0.8, angry=0.1),
    ]

    (merged,) = merge_readings(readings, 0, 6)

    assert merged == PerceptionSignal("voice_emotion", labels=[("neutral", 0.57), ("angry", 0.33)])


def test_a_turn_of_neutral_readings_stays_neutral():
    readings = [emotion(start, neutral=0.7, happy=0.2) for start in (0, 2, 4)]

    (merged,) = merge_readings(readings, 0, 6)

    assert merged.labels[0] == ("neutral", 0.7)


def test_a_value_is_the_mean_over_the_turn():
    readings = [intensity(0, 0.2), intensity(2, 0.8), intensity(4, 0.2)]

    assert merge_readings(readings, 0, 6) == [PerceptionSignal("intensity", value=0.4)]


def test_a_reading_counts_for_the_audio_it_shares_with_the_turn():
    readings = [intensity(0, 0.0), intensity(2, 1.0)]  # the second is half outside

    assert merge_readings(readings, 0, 3) == [PerceptionSignal("intensity", value=0.33)]


def test_labels_take_the_mean_weighted_by_the_audio_of_each_reading():
    hesitant = PerceptionSignal("hesitation", labels=[("yes", 0.8)])
    unsure = PerceptionSignal("hesitation", labels=[("yes", 0.2)])
    readings = [Reading(0, 1, hesitant), Reading(1, 4, unsure)]

    assert merge_readings(readings, 0, 4) == [
        PerceptionSignal("hesitation", labels=[("yes", 0.35)])
    ]


@pytest.mark.parametrize("start, value", [(1.9, 0.05), (1.91, 0.0)])
def test_a_reading_counts_from_a_tenth_of_a_second_in_the_turn(start, value):
    readings = [intensity(0, 1.0), intensity(2, 0.0)]

    assert merge_readings(readings, start, 4) == [PerceptionSignal("intensity", value=value)]


def test_a_reading_with_too_little_audio_in_the_turn_is_left_out():
    readings = [emotion(0, angry=0.9), intensity(2, 0.5)]  # the emotion has 0.05 s inside

    assert merge_readings(readings, 1.95, 4) == [PerceptionSignal("intensity", value=0.5)]


def test_a_span_with_no_reading_gives_nothing():
    assert merge_readings([], 0, 6) == []
