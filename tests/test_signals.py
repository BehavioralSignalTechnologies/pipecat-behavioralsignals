from pipecat.expressive.perception import PerceptionSignal

from pipecat_behavioralsignals.signals import Reading, merge_readings


def emotion(start: float, **labels: float) -> Reading:
    """A 2 s voice_emotion reading from `start`."""
    return Reading(start, start + 2, PerceptionSignal("voice_emotion", labels=list(labels.items())))


def intensity(start: float, value: float, seconds: float = 2) -> Reading:
    return Reading(start, start + seconds, PerceptionSignal("intensity", value=value))


def test_a_short_peak_in_a_long_turn_comes_first():
    readings = [
        emotion(0, neutral=0.8, angry=0.1),
        emotion(2, angry=0.8, neutral=0.1),
        emotion(4, neutral=0.8, angry=0.1),
    ]

    (merged,) = merge_readings(readings, 0, 6)

    assert merged == PerceptionSignal("voice_emotion", labels=[("angry", 0.8), ("neutral", 0.57)])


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


def test_a_reading_with_too_little_audio_in_the_turn_is_left_out():
    readings = [emotion(0, angry=0.9), intensity(2, 0.5)]  # the emotion has 0.05 s inside

    assert merge_readings(readings, 1.95, 4) == [PerceptionSignal("intensity", value=0.5)]


def test_a_span_with_no_reading_gives_nothing():
    assert merge_readings([], 0, 6) == []
