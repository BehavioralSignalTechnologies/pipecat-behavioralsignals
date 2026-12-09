import math
import time
import threading
from types import SimpleNamespace

import pytest
from behavioralsignals import END_OF_TURN
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.frames.frames import (
    Frame,
    EndFrame,
    ErrorFrame,
    CancelFrame,
    STTMetadataFrame,
    InputAudioRawFrame,
    TranscriptionFrame,
    EagerTranscriptionFrame,
    PerceptionMetadataFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    TranscriptionFinalizedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from behavioralsignals.models import ResultItem, ModelPredictions, StreamingResultResponse
from pipecat.pipeline.pipeline import Pipeline
from pipecat.expressive.perception import PerceptionTerm, PerceptionSignal, PerceptionCapabilities
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregatorParams,
    LLMContextAggregatorPair,
)
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import (
    SpeechTimeoutUserTurnStopStrategy,
)

from pipecat_behavioralsignals import stream, perception
from pipecat_behavioralsignals.signals import CAPABILITIES
from pipecat_behavioralsignals.perception import BehavioralSignalsPerceptionService


SAMPLE_RATE = 16000
ONE_SECOND = b"\0" * SAMPLE_RATE * 2  # 16-bit mono
WAIT = SleepFrame(sleep=0.2)  # time for the stream thread to read the audio

ANGRY = ResultItem(
    task="emotion",
    startTime="0.2",
    endTime="0.8",
    level="segment",
    prediction=[
        ModelPredictions(label="neutral", posterior="0.2"),
        ModelPredictions(label="angry", posterior="0.7"),
        ModelPredictions(label="sad", posterior="0.1"),
    ],
)
INTENSITY = ResultItem(
    task="intensity",
    startTime="0.2",
    endTime="0.8",
    level="segment",
    prediction=[ModelPredictions(score="0.6123")],
)
LATER_STRENGTH = ResultItem(
    task="strength",
    startTime="1.2",
    endTime="1.8",
    level="segment",
    prediction=[ModelPredictions(label="strong", posterior="0.9")],
)
AGE = ResultItem(
    task="age",
    startTime="0.2",
    endTime="0.8",
    level="segment",
    prediction=[ModelPredictions(label="23 - 30", posterior="0.9")],
)


def fake_client(results: list[ResultItem]):
    """A client whose stream reads the first audio, answers with `results`, then reads the rest."""

    def stream_audio(audio, options):
        next(audio)
        yield StreamingResultResponse(result=results)
        for _ in audio:
            pass

    return SimpleNamespace(stream_audio=stream_audio, close=lambda: None)


def failing_client(stream_audio):
    """A client whose every stream reads the first audio, then runs `stream_audio`."""

    def streams(audio, options):
        next(audio)
        yield from stream_audio()

    return SimpleNamespace(stream_audio=streams, close=lambda: None)


def use_client(monkeypatch, client) -> None:
    monkeypatch.setattr(perception, "Behavioral", lambda cid, api_key: client)


def audio(channels: int = 1) -> InputAudioRawFrame:
    return InputAudioRawFrame(
        audio=ONE_SECOND * channels, sample_rate=SAMPLE_RATE, num_channels=channels
    )


def transcription(text: str, finalized: bool = False) -> TranscriptionFrame:
    return TranscriptionFrame(text=text, user_id="user", timestamp="", finalized=finalized)


def of_type(frames, frame_type) -> list:
    return [frame for frame in frames if isinstance(frame, frame_type)]


async def test_a_reading_goes_to_the_transcription_it_overlaps(monkeypatch):
    use_client(monkeypatch, fake_client([ANGRY, INTENSITY, LATER_STRENGTH, AGE]))
    # Audio is a system frame, so it overtakes a queued transcription: wait after each one.
    frames = [audio(), WAIT, transcription("first"), WAIT, audio(), WAIT, transcription("second")]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    first, second = of_type(down, TranscriptionFrame)
    assert first.perception == [  # its audio is 0-1 s
        PerceptionSignal("voice_emotion", labels=[("angry", 0.7), ("neutral", 0.2), ("sad", 0.1)]),
        PerceptionSignal("intensity", value=0.61),
    ]
    assert second.perception == [  # its audio is 1-2 s
        PerceptionSignal("strength", labels=[("strong", 0.9)]),
    ]


async def test_a_transcription_with_no_new_audio_reads_the_previous_audio(monkeypatch):
    use_client(monkeypatch, fake_client([ANGRY]))
    frames = [audio(), WAIT, transcription("first"), WAIT, transcription("second")]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    first, second = of_type(down, TranscriptionFrame)
    assert first.perception
    assert second.perception == first.perception


async def test_an_empty_transcription_is_not_read_and_does_not_end_the_span(monkeypatch):
    use_client(monkeypatch, fake_client([ANGRY]))
    frames = [audio(), WAIT, transcription(" "), WAIT, audio(), WAIT, transcription("first")]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    empty, first = of_type(down, TranscriptionFrame)
    assert empty.perception is None
    assert first.perception  # its audio is 0-2 s


async def test_results_with_missing_values_are_skipped(monkeypatch):
    no_posterior = ResultItem(
        task="strength",
        startTime="0.2",
        endTime="0.8",
        prediction=[ModelPredictions(label="strong", posterior=None)],
    )
    no_label = ResultItem(
        task="positivity",
        startTime="0.2",
        endTime="0.8",
        prediction=[ModelPredictions(label=None, posterior="0.9")],
    )
    no_score = ResultItem(
        task="intensity", startTime="0.2", endTime="0.8", prediction=[ModelPredictions()]
    )
    use_client(monkeypatch, fake_client([no_posterior, no_label, no_score, ANGRY]))
    frames = [audio(), WAIT, transcription("first")]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    assert [signal.name for signal in of_type(down, TranscriptionFrame)[0].perception] == [
        "voice_emotion"
    ]


async def test_a_reading_is_added_to_the_one_the_transcription_carries(monkeypatch):
    use_client(monkeypatch, fake_client([ANGRY]))
    tone = PerceptionSignal("tone", labels=[("calm", 0.8)])
    read_before = TranscriptionFrame(text="first", user_id="user", timestamp="", perception=[tone])
    frames = [audio(), WAIT, read_before]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    assert [s.name for s in of_type(down, TranscriptionFrame)[0].perception] == [
        "tone",
        "voice_emotion",
    ]


async def test_a_transcription_with_no_reading_keeps_the_one_it_carries(monkeypatch):
    use_client(monkeypatch, fake_client([]))
    tone = PerceptionSignal("tone", labels=[("calm", 0.8)])
    read_before = TranscriptionFrame(text="first", user_id="user", timestamp="", perception=[tone])

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=[read_before])

    assert of_type(down, TranscriptionFrame)[0].perception == [tone]


TONE = PerceptionCapabilities([PerceptionTerm("tone", "The tone of the words.", ["calm"])])


async def test_signals_declared_before_are_declared_again_with_ours(monkeypatch):
    use_client(monkeypatch, fake_client([]))
    declared_before = PerceptionMetadataFrame(service_name="tone", perception=TONE)

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=[declared_before])

    declared = of_type(down, PerceptionMetadataFrame)
    assert declared[-1].perception == TONE.merge(CAPABILITIES)
    assert declared_before not in declared


async def test_a_declaration_going_upstream_passes_on_unchanged(monkeypatch):
    use_client(monkeypatch, fake_client([]))
    declared_after = PerceptionMetadataFrame(service_name="tone", perception=TONE)

    _, up = await run_test(
        BehavioralSignalsPerceptionService(),
        frames_to_send=[declared_after],
        frames_to_send_direction=FrameDirection.UPSTREAM,
    )

    assert [frame.perception for frame in of_type(up, PerceptionMetadataFrame)][-1] == TONE


async def test_signals_declared_before_pass_on_when_login_failed(monkeypatch):
    def failing_client(cid, api_key):
        raise ValueError("Missing cid")

    monkeypatch.setattr(perception, "Behavioral", failing_client)
    declared_before = PerceptionMetadataFrame(service_name="tone", perception=TONE)

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=[declared_before])

    assert [frame.perception for frame in of_type(down, PerceptionMetadataFrame)] == [TONE]


def raises():
    raise RuntimeError("UNAUTHENTICATED")
    yield


def answers_without_results():
    yield StreamingResultResponse(result=[])


@pytest.mark.parametrize("stream_audio", [raises, answers_without_results])
async def test_a_stream_that_keeps_failing_is_reported_once(monkeypatch, stream_audio):
    monkeypatch.setattr(stream, "FIRST_RETRY_S", 0.01)
    monkeypatch.setattr(stream, "MAX_RETRY_S", 0.01)
    use_client(monkeypatch, failing_client(stream_audio))
    frames = [audio(), SleepFrame(sleep=0.05)] * 10

    _, up = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    errors = of_type(up, ErrorFrame)
    assert len(errors) == 1
    assert "still retrying" in errors[0].error


async def test_audio_that_is_not_mono_is_reported_and_not_read(monkeypatch):
    use_client(monkeypatch, fake_client([ANGRY]))
    frames = [audio(channels=2), WAIT, transcription("first")]

    down, up = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    assert of_type(down, TranscriptionFrame)[0].perception is None
    assert "mono" in of_type(up, ErrorFrame)[0].error


async def test_an_eager_transcription_does_not_end_the_span(monkeypatch):
    use_client(monkeypatch, fake_client([ANGRY]))
    eager = EagerTranscriptionFrame(text="first", user_id="user", timestamp="")
    frames = [audio(), WAIT, eager, WAIT, audio(), WAIT, transcription("first second")]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    assert of_type(down, EagerTranscriptionFrame)[0].perception
    assert of_type(down, TranscriptionFrame)[0].perception  # its audio is 0-2 s


async def test_an_empty_eager_transcription_is_not_read(monkeypatch):
    use_client(monkeypatch, fake_client([ANGRY]))
    eager = EagerTranscriptionFrame(text=" ", user_id="user", timestamp="")
    frames = [audio(), WAIT, eager]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    assert of_type(down, EagerTranscriptionFrame)[0].perception is None


async def test_the_signals_are_declared_once_at_start(monkeypatch):
    use_client(monkeypatch, fake_client([ANGRY]))
    frames = [audio(), WAIT, transcription("first")]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    assert isinstance(down[0], PerceptionMetadataFrame)
    assert len(of_type(down, PerceptionMetadataFrame)) == 1
    assert down[0].perception == CAPABILITIES


async def test_a_failed_login_is_reported_and_frames_pass_unread(monkeypatch):
    def failing_client(cid, api_key):
        raise ValueError("Missing cid")

    monkeypatch.setattr(perception, "Behavioral", failing_client)
    frames = [audio(), transcription("first"), UserStoppedSpeakingFrame()]

    down, up = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    assert not of_type(down, PerceptionMetadataFrame)
    assert of_type(down, TranscriptionFrame)[0].perception is None
    assert of_type(down, UserStoppedSpeakingFrame)
    assert "Missing cid" in of_type(up, ErrorFrame)[0].error


async def test_readings_of_a_new_stream_are_timed_from_its_first_audio(monkeypatch):
    monkeypatch.setattr(stream, "FIRST_RETRY_S", 0.01)
    calls = []

    def stream_audio(audio, options):
        next(audio)
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("UNAVAILABLE")
        yield StreamingResultResponse(result=[ANGRY])  # 0.2-0.8 s into this stream
        for _ in audio:
            pass

    use_client(monkeypatch, SimpleNamespace(stream_audio=stream_audio, close=lambda: None))
    frames = [audio(), WAIT, transcription("first"), WAIT, audio(), WAIT, transcription("second")]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    first, second = of_type(down, TranscriptionFrame)
    assert first.perception is None
    assert second.perception  # the new stream started at 1 s, so its reading is 1.2-1.8 s


async def test_every_frame_is_passed_on(monkeypatch):
    use_client(monkeypatch, fake_client([ANGRY]))
    frames = [audio(), WAIT, transcription("first")]

    await run_test(
        BehavioralSignalsPerceptionService(),
        frames_to_send=frames,
        expected_down_frames=[PerceptionMetadataFrame, InputAudioRawFrame, TranscriptionFrame],
    )
    await run_test(
        BehavioralSignalsPerceptionService(),
        frames_to_send=[transcription("first")],
        frames_to_send_direction=FrameDirection.UPSTREAM,
        expected_up_frames=[PerceptionMetadataFrame, TranscriptionFrame],
    )


async def test_the_stream_and_the_client_are_closed_at_the_end(monkeypatch):
    closed = []
    stream_ended = threading.Event()

    def stream_audio(audio, options):
        for _ in audio:
            pass
        closed.append("stream")
        stream_ended.set()
        yield from ()

    use_client(
        monkeypatch,
        SimpleNamespace(stream_audio=stream_audio, close=lambda: closed.append("client")),
    )

    await run_test(BehavioralSignalsPerceptionService(), frames_to_send=[audio(), WAIT])
    stream_ended.wait(2)  # the stream ends in its own thread

    assert sorted(closed) == ["client", "stream"]


def recording_client(items: list):
    """A client whose stream records every item of its audio, and answers nothing."""

    def stream_audio(audio, options):
        items.extend(audio)
        yield from ()

    return SimpleNamespace(stream_audio=stream_audio, close=lambda: None)


class TurnEnd(FrameProcessor):
    """Ends the user's turn after each final transcription, as the user aggregator does."""

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame):
            await self.broadcast_frame(UserStoppedSpeakingFrame)


async def test_the_turn_end_from_the_user_aggregator_sends_one_marker_and_passes_on(monkeypatch):
    items = []
    use_client(monkeypatch, recording_client(items))
    service = BehavioralSignalsPerceptionService()
    frames = [audio(), WAIT, transcription("first"), WAIT]

    _, up = await run_test(Pipeline([service, TurnEnd()]), frames_to_send=frames)

    assert items == [ONE_SECOND, END_OF_TURN]
    assert len(of_type(up, UserStoppedSpeakingFrame)) == 1


async def test_a_turn_with_two_final_transcriptions_sends_one_marker_at_its_end(monkeypatch):
    items = []
    use_client(monkeypatch, recording_client(items))
    frames = [audio(), WAIT, transcription("first"), WAIT, audio(), WAIT, transcription("second")]
    frames += [WAIT, UserStoppedSpeakingFrame(), WAIT]

    await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    assert items == [ONE_SECOND, ONE_SECOND, END_OF_TURN]


async def test_a_final_transcription_sends_no_marker(monkeypatch):
    items = []
    use_client(monkeypatch, recording_client(items))
    frames = [audio(), WAIT, transcription("first"), WAIT]

    await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    assert items == [ONE_SECOND]


async def test_an_eager_transcription_sends_no_marker(monkeypatch):
    items = []
    use_client(monkeypatch, recording_client(items))
    eager = EagerTranscriptionFrame(text="first", user_id="user", timestamp="")
    frames = [audio(), WAIT, eager, WAIT]

    await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    assert items == [ONE_SECOND]


def answers_on_marker(results: list[ResultItem]):
    """A client whose stream answers with `results` when it reads an end-of-turn marker."""

    def stream_audio(audio, options):
        for item in audio:
            if item is END_OF_TURN:
                yield StreamingResultResponse(result=results)

    return SimpleNamespace(stream_audio=stream_audio, close=lambda: None)


async def test_the_reading_of_a_turn_end_does_not_go_to_the_next_turn(monkeypatch):
    # Read up to the marker at 2 s, and given to 0.01 s, so it ends just past it.
    up_to_the_turn_end = ResultItem(
        task="emotion",
        startTime="0.2",
        endTime="2.01",
        level="segment",
        prediction=[ModelPredictions(label="angry", posterior="0.7")],
    )
    use_client(monkeypatch, answers_on_marker([up_to_the_turn_end]))
    frames = [audio(), WAIT, transcription("first"), WAIT, audio(), WAIT]
    frames += [UserStoppedSpeakingFrame(), WAIT, audio(), WAIT, transcription("second")]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    first, second = of_type(down, TranscriptionFrame)
    assert first.perception is None  # the reading arrives after it
    assert second.perception is None  # its audio is 2-3 s


async def test_the_reading_of_a_turn_end_goes_to_a_late_final_of_that_turn(monkeypatch):
    up_to_the_turn_end = ResultItem(
        task="emotion",
        startTime="0.2",
        endTime="2.01",
        level="segment",
        prediction=[ModelPredictions(label="angry", posterior="0.7")],
    )
    use_client(monkeypatch, answers_on_marker([up_to_the_turn_end]))
    frames = [audio(), WAIT, transcription("first"), WAIT, audio(), WAIT]
    frames += [UserStoppedSpeakingFrame(), WAIT, transcription("late"), WAIT]
    frames += [audio(), WAIT, transcription("second")]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    first, late, second = of_type(down, TranscriptionFrame)
    assert first.perception is None
    assert names(late) == ["voice_emotion"]  # its audio is 1-2 s
    assert second.perception is None


def result(task: str, start: float, level: str = "segment", end: float | None = None) -> ResultItem:
    """A result from `start` to `end`, 0.6 s by default."""
    return ResultItem(
        task=task,
        startTime=str(start),
        endTime=str(end if end is not None else round(start + 0.6, 1)),
        level=level,
        prediction=[ModelPredictions(label="neutral", posterior="0.9")],
    )


def names(frame: TranscriptionFrame) -> list[str] | None:
    return [signal.name for signal in frame.perception] if frame.perception else None


async def test_two_turns_each_read_their_own_audio(monkeypatch):
    use_client(monkeypatch, fake_client([result("emotion", 0.2), result("strength", 1.2)]))
    frames = []
    for text in ["first", "second"]:
        frames += [UserStartedSpeakingFrame(), audio(), WAIT, UserStoppedSpeakingFrame(), WAIT]
        frames += [transcription(text), WAIT]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    first, second = of_type(down, TranscriptionFrame)
    assert names(first) == ["voice_emotion"]
    assert names(second) == ["strength"]


async def test_a_turn_with_no_transcription_is_not_read_by_the_next_one(monkeypatch):
    use_client(monkeypatch, fake_client([result("emotion", 0.2), result("strength", 1.2)]))
    frames = [UserStartedSpeakingFrame(), audio(), WAIT, UserStoppedSpeakingFrame(), WAIT]
    frames += [UserStartedSpeakingFrame(), audio(), WAIT, transcription("one"), WAIT]
    frames += [UserStoppedSpeakingFrame(), WAIT]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    assert names(of_type(down, TranscriptionFrame)[0]) == ["strength"]


async def test_with_no_start_frames_only_a_turn_with_no_transcription_goes_to_the_next(
    monkeypatch,
):
    results = [result("emotion", 0.2), result("strength", 1.2)]
    results += [result("positivity", 2.2), result("engagement", 3.2)]
    use_client(monkeypatch, fake_client(results))
    frames = [audio(), WAIT, UserStoppedSpeakingFrame(), WAIT]
    for text in ["one", "two", "three"]:
        frames += [audio(), WAIT, transcription(text), WAIT, UserStoppedSpeakingFrame(), WAIT]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    one, two, three = of_type(down, TranscriptionFrame)
    assert names(one) == ["voice_emotion", "strength"]
    assert names(two) == ["positivity"]
    assert names(three) == ["engagement"]


async def test_a_late_final_transcription_reads_its_whole_turn(monkeypatch):
    use_client(monkeypatch, fake_client([result("emotion", 0.2), result("strength", 1.2)]))
    frames = [UserStartedSpeakingFrame(), audio(), WAIT, transcription("a"), WAIT, audio(), WAIT]
    frames += [UserStoppedSpeakingFrame(), WAIT, transcription("b"), WAIT]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    a, b = of_type(down, TranscriptionFrame)
    assert names(a) == ["voice_emotion"]
    assert names(b) == ["voice_emotion", "strength"]


async def test_the_readings_of_a_turn_become_one_signal(monkeypatch):
    windows = [result("emotion", start, end=start + 2) for start in (0, 2, 4)]
    windows[1] = ANGRY.model_copy(update={"startTime": "2", "endTime": "4"})
    use_client(monkeypatch, fake_client(windows))
    frames = [audio() for _ in range(6)] + [WAIT, transcription("first")]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    assert of_type(down, TranscriptionFrame)[0].perception == [
        PerceptionSignal(
            "voice_emotion", labels=[("neutral", 0.67), ("angry", 0.23), ("sad", 0.03)]
        )
    ]


async def test_an_utterance_result_is_not_read(monkeypatch):
    use_client(monkeypatch, fake_client([result("emotion", 0.2, level="utterance")]))
    frames = [audio(), WAIT, transcription("first")]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    assert of_type(down, TranscriptionFrame)[0].perception is None


class Arrivals(FrameProcessor):
    """Records when each frame reaches it, and in which direction."""

    def __init__(self):
        super().__init__()
        self.frames: list[tuple[float, Frame, FrameDirection]] = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        self.frames.append((time.monotonic(), frame, direction))
        await self.push_frame(frame, direction)

    def at(self, frame_type, direction=FrameDirection.DOWNSTREAM) -> list[float]:
        return [t for t, f, d in self.frames if isinstance(f, frame_type) and d == direction]

    def of(self, frame_type) -> list:
        return [f for _, f, d in self.frames if isinstance(f, frame_type)]

    def order(self) -> list[type]:
        return [type(f) for _, f, d in self.frames if d == FrameDirection.DOWNSTREAM]


async def run_through(service, frames) -> Arrivals:
    """Run the frames through the service, and record when they come out of it."""
    arrivals = Arrivals()
    await run_test(Pipeline([service, arrivals]), frames_to_send=frames)
    return arrivals


def speech() -> list:
    """The user says one second of words, then the VAD hears them stop."""
    return [VADUserStartedSpeakingFrame(), audio(), WAIT, VADUserStoppedSpeakingFrame()]


def records_and_answers_on_marker(items: list, results: list[ResultItem]):
    """A client whose stream records every item of its audio, and answers on a marker."""

    def stream_audio(audio, options):
        for item in audio:
            items.append(item)
            if item is END_OF_TURN:
                yield StreamingResultResponse(result=results)

    return SimpleNamespace(stream_audio=stream_audio, close=lambda: None)


async def test_a_held_transcription_goes_on_with_the_reading_of_the_speech_end(monkeypatch):
    items = []
    up_to_the_end = result("emotion", 0.2, end=1.0)
    use_client(monkeypatch, records_and_answers_on_marker(items, [up_to_the_end]))
    frames = speech() + [transcription("first"), SleepFrame(sleep=1)]

    arrivals = await run_through(BehavioralSignalsPerceptionService(reading_timeout=5), frames)

    assert items == [ONE_SECOND, END_OF_TURN]
    assert names(arrivals.of(TranscriptionFrame)[0]) == ["voice_emotion"]
    waited = arrivals.at(TranscriptionFrame)[0] - arrivals.at(VADUserStoppedSpeakingFrame)[0]
    assert waited < 0.5


async def test_a_held_transcription_goes_on_without_a_reading_after_the_timeout(monkeypatch):
    use_client(monkeypatch, recording_client([]))
    frames = speech() + [transcription("first"), SleepFrame(sleep=0.8)]

    arrivals = await run_through(BehavioralSignalsPerceptionService(reading_timeout=0.3), frames)

    assert arrivals.of(TranscriptionFrame)[0].perception is None
    waited = arrivals.at(TranscriptionFrame)[0] - arrivals.at(VADUserStoppedSpeakingFrame)[0]
    assert 0.3 <= waited <= 0.5


async def test_a_held_transcription_goes_on_when_the_user_speaks_again(monkeypatch):
    use_client(monkeypatch, recording_client([]))
    frames = speech() + [transcription("first"), SleepFrame(sleep=0.1)]
    frames += [VADUserStartedSpeakingFrame(), SleepFrame(sleep=0.5)]

    arrivals = await run_through(BehavioralSignalsPerceptionService(reading_timeout=5), frames)

    spoke_again = arrivals.at(VADUserStartedSpeakingFrame)[1]
    assert arrivals.at(TranscriptionFrame)[0] - spoke_again < 0.3


async def test_an_eager_transcription_is_not_held_and_reads_the_turn_so_far(monkeypatch):
    use_client(monkeypatch, fake_client([ANGRY]))
    eager = EagerTranscriptionFrame(text="first", user_id="user", timestamp="")
    frames = speech() + [eager, WAIT]

    arrivals = await run_through(BehavioralSignalsPerceptionService(), frames)

    assert arrivals.of(EagerTranscriptionFrame)[0].perception
    waited = arrivals.at(EagerTranscriptionFrame)[0] - arrivals.at(VADUserStoppedSpeakingFrame)[0]
    assert waited < 0.1


def timeout_turns(count: int) -> list:
    frames = []
    for index in range(count):
        frames += speech() + [transcription(f"turn {index}"), SleepFrame(sleep=0.4)]
    return frames


def waits(arrivals: Arrivals) -> list[float]:
    """How long after each speech end each final transcription came out."""
    ends = arrivals.at(VADUserStoppedSpeakingFrame)
    return [out - end for out, end in zip(arrivals.at(TranscriptionFrame), ends)]


async def test_the_hold_pauses_after_three_timeouts_in_a_row(monkeypatch):
    use_client(monkeypatch, recording_client([]))

    service = BehavioralSignalsPerceptionService(reading_timeout=0.2)
    arrivals = await run_through(service, timeout_turns(4))

    *held, fourth = waits(arrivals)
    assert all(wait >= 0.2 for wait in held)
    assert fourth < 0.1


def answers_on_audio(count: int, results: list[ResultItem]):
    """A client whose stream answers with `results` when it reads its `count`th audio."""

    def stream_audio(audio, options):
        read = 0
        for item in audio:
            read += item is not END_OF_TURN
            if item is not END_OF_TURN and read == count:
                yield StreamingResultResponse(result=results)

    return SimpleNamespace(stream_audio=stream_audio, close=lambda: None)


def answers_on_marker_with_the_speech_end(markers: set[int], delay: float = 0.0):
    """A client whose stream answers its markers in `markers`, after `delay` seconds, each with
    a reading of the last 0.8 s of audio before it."""

    def stream_audio(audio, options):
        seconds = marker = 0
        for item in audio:
            if item is not END_OF_TURN:
                seconds += 1
                continue
            marker += 1
            if marker in markers:
                time.sleep(delay)
                read = result("emotion", round(seconds - 0.8, 1), end=seconds)
                yield StreamingResultResponse(result=[read])

    return SimpleNamespace(stream_audio=stream_audio, close=lambda: None)


async def test_a_reading_of_the_speech_end_in_time_ends_the_pause_of_the_hold(monkeypatch):
    use_client(monkeypatch, answers_on_marker_with_the_speech_end({4}))

    service = BehavioralSignalsPerceptionService(reading_timeout=0.2)
    arrivals = await run_through(service, timeout_turns(5))

    *paused_by, _, fifth = waits(arrivals)
    assert all(wait >= 0.2 for wait in paused_by)
    assert fifth >= 0.2


async def test_a_reading_of_the_middle_of_the_speech_does_not_end_the_pause(monkeypatch):
    use_client(monkeypatch, answers_on_audio(4, [ANGRY]))

    service = BehavioralSignalsPerceptionService(reading_timeout=0.2)
    arrivals = await run_through(service, timeout_turns(5))

    *paused_by, fourth, fifth = waits(arrivals)
    assert all(wait >= 0.2 for wait in paused_by)
    assert fourth < 0.1
    assert fifth < 0.1


async def test_readings_that_keep_arriving_late_do_not_end_the_pause(monkeypatch):
    use_client(monkeypatch, answers_on_marker_with_the_speech_end(set(range(1, 7)), delay=0.3))

    service = BehavioralSignalsPerceptionService(reading_timeout=0.2)
    arrivals = await run_through(service, timeout_turns(6))

    held = waits(arrivals)
    assert all(wait >= 0.2 for wait in held[:3])
    assert all(wait < 0.1 for wait in held[3:])


async def test_held_transcriptions_go_on_before_the_end_frame(monkeypatch):
    use_client(monkeypatch, recording_client([]))
    frames = speech() + [transcription("first")]

    arrivals = await run_through(BehavioralSignalsPerceptionService(reading_timeout=5), frames)

    order = arrivals.order()
    assert order.index(TranscriptionFrame) < order.index(EndFrame)
    assert arrivals.at(EndFrame)[0] - arrivals.at(VADUserStoppedSpeakingFrame)[0] < 1


def stt_metadata() -> STTMetadataFrame:
    return STTMetadataFrame(service_name="stt", ttfs_p99_latency=0.4)


async def test_the_stt_latency_includes_the_reading_timeout(monkeypatch):
    use_client(monkeypatch, fake_client([]))

    arrivals = await run_through(BehavioralSignalsPerceptionService(), [stt_metadata()])

    assert arrivals.of(STTMetadataFrame)[0].ttfs_p99_latency == pytest.approx(1.4)


async def test_a_reading_timeout_of_0_holds_nothing_and_keeps_the_stt_latency(monkeypatch):
    use_client(monkeypatch, recording_client([]))
    frames = [stt_metadata()] + speech() + [transcription("first"), WAIT]

    arrivals = await run_through(BehavioralSignalsPerceptionService(reading_timeout=0), frames)

    assert arrivals.of(STTMetadataFrame)[0].ttfs_p99_latency == pytest.approx(0.4)
    waited = arrivals.at(TranscriptionFrame)[0] - arrivals.at(VADUserStoppedSpeakingFrame)[0]
    assert waited < 0.1


async def test_a_finalized_confirmation_goes_on_after_the_held_transcription(monkeypatch):
    use_client(monkeypatch, recording_client([]))
    confirmation = TranscriptionFinalizedFrame(user_id="user")
    frames = speech() + [transcription("first"), confirmation, SleepFrame(sleep=0.8)]

    arrivals = await run_through(BehavioralSignalsPerceptionService(reading_timeout=0.3), frames)

    order = arrivals.order()
    assert order.index(TranscriptionFrame) < order.index(TranscriptionFinalizedFrame)
    stopped = arrivals.at(VADUserStoppedSpeakingFrame)[0]
    assert 0.3 <= arrivals.at(TranscriptionFinalizedFrame)[0] - stopped <= 0.5


async def test_a_finalized_confirmation_with_nothing_held_goes_on_at_once(monkeypatch):
    use_client(monkeypatch, recording_client([]))
    frames = speech() + [TranscriptionFinalizedFrame(user_id="user"), WAIT]

    arrivals = await run_through(BehavioralSignalsPerceptionService(), frames)

    stopped = arrivals.at(VADUserStoppedSpeakingFrame)[0]
    assert arrivals.at(TranscriptionFinalizedFrame)[0] - stopped < 0.1


async def test_with_vad_frames_the_marker_goes_at_the_speech_end_only(monkeypatch):
    items = []
    use_client(monkeypatch, recording_client(items))
    frames = speech() + [transcription("first"), UserStoppedSpeakingFrame(), WAIT]

    await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    assert items == [ONE_SECOND, END_OF_TURN]


async def test_the_user_aggregator_ends_a_held_turn_soon_after_the_timeout(monkeypatch):
    use_client(monkeypatch, recording_client([]))
    stop = SpeechTimeoutUserTurnStopStrategy()
    user_aggregator, _ = LLMContextAggregatorPair(
        LLMContext(),
        user_params=LLMUserAggregatorParams(user_turn_strategies=UserTurnStrategies(stop=[stop])),
    )
    arrivals = Arrivals()
    service = BehavioralSignalsPerceptionService(reading_timeout=0.3)
    frames = speech() + [transcription("first"), SleepFrame(sleep=1.5)]

    await run_test(Pipeline([arrivals, service, user_aggregator]), frames_to_send=frames)

    final = arrivals.at(TranscriptionFrame)[0]
    turn_end = arrivals.at(UserStoppedSpeakingFrame, FrameDirection.UPSTREAM)[0]
    assert turn_end - final < 0.8


async def test_the_user_aggregator_ends_a_held_turn_at_the_stt_latency_it_was_told(monkeypatch):
    use_client(monkeypatch, recording_client([]))
    stop = SpeechTimeoutUserTurnStopStrategy()
    user_aggregator, _ = LLMContextAggregatorPair(
        LLMContext(),
        user_params=LLMUserAggregatorParams(user_turn_strategies=UserTurnStrategies(stop=[stop])),
    )
    arrivals = Arrivals()
    frames = [stt_metadata()] + speech() + [transcription("first"), SleepFrame(sleep=2.5)]

    await run_test(
        Pipeline([arrivals, BehavioralSignalsPerceptionService(), user_aggregator]),
        frames_to_send=frames,
    )

    speech_end = arrivals.at(VADUserStoppedSpeakingFrame)[0]
    turn_end = arrivals.at(UserStoppedSpeakingFrame, FrameDirection.UPSTREAM)[0]
    assert turn_end - speech_end == pytest.approx(1.4, abs=0.25)  # 0.4 s STT latency + 1 s


async def test_held_transcriptions_go_on_together_with_the_last_one_finalized(monkeypatch):
    use_client(monkeypatch, fake_client([result("emotion", 0.0, end=0.5)]))  # not of the end
    frames = speech() + [transcription("a", finalized=True), transcription("b")]
    frames += [SleepFrame(sleep=0.6)]

    arrivals = await run_through(BehavioralSignalsPerceptionService(reading_timeout=0.3), frames)

    a, b = arrivals.of(TranscriptionFrame)
    assert (a.text, a.finalized, b.text, b.finalized) == ("a", False, "b", True)
    assert names(a) == names(b) == ["voice_emotion"]
    stopped = arrivals.at(VADUserStoppedSpeakingFrame)[0]
    assert all(0.3 <= out - stopped <= 0.5 for out in arrivals.at(TranscriptionFrame))


async def test_when_the_user_speaks_again_held_transcriptions_are_not_finalized(monkeypatch):
    use_client(monkeypatch, recording_client([]))
    confirmation = TranscriptionFinalizedFrame(user_id="user")
    frames = speech() + [transcription("first", finalized=True), confirmation]
    frames += [SleepFrame(sleep=0.1), VADUserStartedSpeakingFrame(), SleepFrame(sleep=0.3)]

    arrivals = await run_through(BehavioralSignalsPerceptionService(reading_timeout=5), frames)

    assert arrivals.of(TranscriptionFrame)[0].finalized is False
    assert not arrivals.of(TranscriptionFinalizedFrame)


async def test_when_the_user_speaks_again_the_stop_strategy_is_not_left_finalized(monkeypatch):
    use_client(monkeypatch, recording_client([]))
    stop = SpeechTimeoutUserTurnStopStrategy()
    user_aggregator, _ = LLMContextAggregatorPair(
        LLMContext(),
        user_params=LLMUserAggregatorParams(user_turn_strategies=UserTurnStrategies(stop=[stop])),
    )
    finalized = []

    class Watch(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)
            if isinstance(frame, InputAudioRawFrame):
                finalized.append(stop._transcript_finalized)

    frames = speech() + [transcription("first", finalized=True), SleepFrame(sleep=0.1)]
    frames += [VADUserStartedSpeakingFrame(), SleepFrame(sleep=0.3), audio(), WAIT]
    service = BehavioralSignalsPerceptionService(reading_timeout=5)

    await run_test(Pipeline([service, user_aggregator, Watch()]), frames_to_send=frames)

    assert finalized[-1] is False  # read on the audio after the user spoke again


async def test_a_held_final_reads_its_own_turn_when_the_next_one_starts_first(monkeypatch):
    use_client(monkeypatch, fake_client([result("emotion", 0.0, end=0.5)]))  # not of the end
    frames = [VADUserStartedSpeakingFrame(), UserStartedSpeakingFrame(), audio(), WAIT]
    frames += [VADUserStoppedSpeakingFrame(), UserStoppedSpeakingFrame(), transcription("late")]
    frames += [SleepFrame(sleep=0.05), VADUserStartedSpeakingFrame(), UserStartedSpeakingFrame()]
    frames += [WAIT]

    arrivals = await run_through(BehavioralSignalsPerceptionService(reading_timeout=5), frames)

    assert names(arrivals.of(TranscriptionFrame)[0]) == ["voice_emotion"]


async def test_the_wait_counts_from_the_speech_end_before_the_vad_stop(monkeypatch):
    use_client(monkeypatch, recording_client([]))
    frames = [VADUserStartedSpeakingFrame(), audio(), WAIT]
    frames += [VADUserStoppedSpeakingFrame(stop_secs=0.2), transcription("first")]
    frames += [SleepFrame(sleep=0.8)]

    arrivals = await run_through(BehavioralSignalsPerceptionService(reading_timeout=0.5), frames)

    waited = arrivals.at(TranscriptionFrame)[0] - arrivals.at(VADUserStoppedSpeakingFrame)[0]
    assert 0.3 <= waited <= 0.45


async def test_a_reading_timeout_within_the_vad_stop_secs_holds_nothing(monkeypatch):
    use_client(monkeypatch, recording_client([]))
    frames = []
    for stop_secs in [0.2, 0.2, 0.2, 0.2, 0.0]:
        frames += [VADUserStartedSpeakingFrame(), audio(), WAIT]
        frames += [VADUserStoppedSpeakingFrame(stop_secs=stop_secs), transcription("words")]
        frames += [SleepFrame(sleep=0.4)]
    service = BehavioralSignalsPerceptionService(reading_timeout=0.2)

    arrivals = await run_through(service, frames)

    *not_held, held = waits(arrivals)
    assert all(wait < 0.1 for wait in not_held)
    assert held >= 0.2  # the turns before counted no timeout, so the hold did not pause


async def test_held_transcriptions_are_dropped_on_cancel(monkeypatch):
    use_client(monkeypatch, recording_client([]))
    frames = speech() + [transcription("first"), WAIT, CancelFrame()]

    arrivals = Arrivals()
    await run_test(
        Pipeline([BehavioralSignalsPerceptionService(reading_timeout=5), arrivals]),
        frames_to_send=frames,
        send_end_frame=False,
    )

    assert not arrivals.of(TranscriptionFrame)
    assert arrivals.of(CancelFrame)


class UpstreamOnAudio(FrameProcessor):
    """Sends a transcription and its confirmation upstream when the second audio reaches it."""

    def __init__(self):
        super().__init__()
        self.audio = 0

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            self.audio += 1
            if self.audio == 2:
                await self.push_frame(transcription("up"), FrameDirection.UPSTREAM)
                upstream = TranscriptionFinalizedFrame(user_id="user")
                await self.push_frame(upstream, FrameDirection.UPSTREAM)


async def test_frames_going_upstream_are_not_held(monkeypatch):
    use_client(monkeypatch, recording_client([]))
    frames = speech() + [transcription("first"), WAIT, audio(), WAIT]
    before, after = Arrivals(), Arrivals()
    service = BehavioralSignalsPerceptionService(reading_timeout=5)

    await run_test(Pipeline([before, service, UpstreamOnAudio(), after]), frames_to_send=frames)

    up = FrameDirection.UPSTREAM
    released = after.at(TranscriptionFrame)[0]
    assert before.at(TranscriptionFrame, up)[0] < released
    assert before.at(TranscriptionFinalizedFrame, up)[0] < released


@pytest.mark.parametrize("reading_timeout", [-1, math.inf, math.nan])
def test_a_reading_timeout_that_cannot_work_is_refused(reading_timeout):
    with pytest.raises(ValueError):
        BehavioralSignalsPerceptionService(reading_timeout=reading_timeout)
