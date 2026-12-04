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


def test_a_short_peak_in_a_long_turn_keeps_its_score():
    readings = [
        emotion(0, neutral=0.8, angry=0.1),
        emotion(2, angry=0.8, neutral=0.1),
        emotion(4, neutral=0.8, angry=0.1),
    ]

    (merged,) = merge_readings(readings, 0, 6)

    assert merged == PerceptionSignal("voice_emotion", labels=[("angry", 0.8), ("neutral", 0.57)])


def test_a_peak_below_the_mean_of_neutral_comes_after_it():
    readings = [emotion(start, neutral=0.9, angry=0.1) for start in range(0, 18, 2)]
    readings.append(emotion(18, angry=0.6, neutral=0.4))

    (merged,) = merge_readings(readings, 0, 20)

    assert merged.labels == [("neutral", 0.85), ("angry", 0.6)]


@pytest.mark.parametrize(
    "name, label",
    [
        ("voice_emotion", "angry"),
        ("strength", "strong"),
        ("positivity", "negative"),
        ("engagement", "engaged"),
    ],
)
@pytest.mark.parametrize("confidence, score", [(0.5, 0.5), (0.49, 0.23)])
def test_a_label_takes_its_peak_from_the_threshold_on(name, label, confidence, score):
    readings = [
        labelled(name, 0, neutral=0.9, **{label: 0.1}),
        labelled(name, 2, neutral=1 - confidence, **{label: confidence}),
        labelled(name, 4, neutral=0.9, **{label: 0.1}),
    ]

    (merged,) = merge_readings(readings, 0, 6)

    assert dict(merged.labels)[label] == score


def test_the_peak_of_a_reading_mostly_outside_the_turn_does_not_count():
    readings = [
        emotion(0.15, angry=0.9, neutral=0.1),  # 0.15 s of it inside
        emotion(2.0, 2.75, neutral=0.9, angry=0.1),
    ]

    (merged,) = merge_readings(readings, 2.0, 2.75)

    assert merged.labels == [("neutral", 0.77), ("angry", 0.23)]


@pytest.mark.parametrize("start, angry", [(1.0, 0.9), (1.01, 0.36)])
def test_the_peak_of_a_reading_half_inside_the_turn_counts(start, angry):
    readings = [emotion(0, angry=0.9, neutral=0.1), emotion(2, neutral=0.9, angry=0.1)]

    (merged,) = merge_readings(readings, start, 4)

    assert dict(merged.labels)["angry"] == angry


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


def test_labels_other_than_the_peak_signals_take_the_mean():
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
