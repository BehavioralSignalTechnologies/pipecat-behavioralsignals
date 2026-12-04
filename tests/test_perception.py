import threading
from types import SimpleNamespace

import pytest
from behavioralsignals import END_OF_TURN
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    TranscriptionFrame,
    EagerTranscriptionFrame,
    PerceptionMetadataFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from behavioralsignals.models import ResultItem, ModelPredictions, StreamingResultResponse
from pipecat.pipeline.pipeline import Pipeline
from pipecat.expressive.perception import PerceptionTerm, PerceptionSignal, PerceptionCapabilities
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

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


def transcription(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(text=text, user_id="user", timestamp="")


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


def result(task: str, start: float, level: str = "segment") -> ResultItem:
    """A result of 0.6 s, from `start`."""
    return ResultItem(
        task=task,
        startTime=str(start),
        endTime=str(round(start + 0.6, 1)),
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


async def test_an_utterance_result_is_not_read(monkeypatch):
    use_client(monkeypatch, fake_client([result("emotion", 0.2, level="utterance")]))
    frames = [audio(), WAIT, transcription("first")]

    down, _ = await run_test(BehavioralSignalsPerceptionService(), frames_to_send=frames)

    assert of_type(down, TranscriptionFrame)[0].perception is None
