#
# Copyright (c) 2026, Behavioral Signal Technologies, Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The service that reads how the user spoke with Behavioral Signals."""

import time
import asyncio

from loguru import logger
from behavioralsignals import Behavioral
from pipecat.frames.frames import (
    Frame,
    EndFrame,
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
from pipecat.services.settings import ServiceSettings
from pipecat.services.ai_service import AIService
from pipecat.expressive.perception import (
    PerceptionSignal,
    PerceptionCapabilities,
    merge_perception,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup

from pipecat_behavioralsignals.turns import Turns
from pipecat_behavioralsignals.stream import BehavioralSignalsStream
from pipecat_behavioralsignals.signals import CAPABILITIES, Reading, merge_readings


# A reading that ends this close to the end of the user's speech covers its last words.
END_TOLERANCE_S = 0.3
# After this many held transcriptions in a row went on with no reading of their speech's end, it
# holds none until a reading arrives, so a stream that stopped answering does not slow every turn.
TIMEOUTS_TO_PAUSE = 3


class BehavioralSignalsPerceptionService(AIService):
    """Reads how the user spoke from their voice with Behavioral Signals.

    Goes between the STT service and the user aggregator. It streams the user's
    audio, which the STT service passes on, to the Behavioral Signals streaming
    API. On each final transcription it adds to ``perception`` one reading
    per signal, merged from every reading that shares at least 0.1 s with the
    transcription's turn, each weighted by the seconds it shares. Values and
    labels take the weighted mean, except that a label of emotion, strength,
    positivity or engagement other than neutral takes its highest score when
    that reaches 0.5. A turn's audio runs from the end of the previous turn to
    its own end, which a ``UserStoppedSpeakingFrame`` marks. With no such
    frames, each final transcription ends a turn, and one with no new audio
    reads the previous turn again. A final transcription reads the turn so
    far while its turn is open, and the whole turn once it ended. An eager
    transcription reads the turn so far, and ends nothing. Signals with no
    such reading are left out, and with none at all ``perception`` stays as it
    was. Transcriptions with no text pass through unread. A reading a producer
    before it set, such as ``PipecatToneReader``, is kept, merged with
    ``merge_perception``.

    On each ``VADUserStoppedSpeakingFrame``, which the user aggregator sends
    back through it when its VAD hears the user stop, it tells the API that
    the speech ended, so the API reads the last words at once. A final
    transcription that arrives while the user is silent then waits for the
    reading of those words. It goes on when that reading arrives, when the
    user speaks again, or ``reading_timeout`` seconds after the speech ended.
    So that the stop strategies wait that much longer, the service adds
    ``reading_timeout`` to the STT latency that ``STTMetadataFrame`` reports.
    After three waits in a row that ran out, it holds no transcription until a
    reading arrives again. A ``TranscriptionFinalizedFrame`` that arrives
    meanwhile goes on right after the held transcriptions, and an ``EndFrame``
    lets them go on at once. ``reading_timeout=0`` holds nothing.

    With no VAD frames, as when the user aggregator has no VAD analyzer, it
    holds nothing, and it tells the API that the turn ended on each
    ``UserStoppedSpeakingFrame`` instead. With neither, the API waits for
    silence.

    It reads mono audio only. On audio with more channels it reports an error
    and stops reading. When the stream keeps failing, it reports an error
    once and keeps retrying.

    At start it broadcasts a ``PerceptionMetadataFrame`` that declares its
    signals. A ``PerceptionMetadataFrame`` from a producer before it is
    declared again with its signals, since the LLM keeps the last one only.
    It logs in to Behavioral Signals while the pipeline is set up; if
    that fails, it reports an error that leaves it unusable, and frames pass
    through unread.

    Part of expressive conversation (alpha): turn it on with
    ``PipelineParams(enable_expressive_conversation=True)`` for the LLM to read
    the turns.

    Example::

        pipeline = Pipeline([transport.input(), stt, BehavioralSignalsPerceptionService(),
                             user_aggregator, llm, ...])
    """

    def __init__(
        self,
        *,
        cid: str | None = None,
        api_key: str | None = None,
        reading_timeout: float = 1.0,
        **kwargs,
    ):
        """Initialize the service.

        Args:
            cid: Your Behavioral Signals client ID. Defaults to the
                ``BEHAVIORALSIGNALS_CID`` environment variable.
            api_key: Your Behavioral Signals API key. Defaults to the
                ``BEHAVIORALSIGNALS_API_KEY`` environment variable.
            reading_timeout: The most seconds after the user stopped speaking
                that a final transcription waits for the reading of the last
                words. 0 holds no transcription.
            **kwargs: Additional arguments passed to the parent.

        Raises:
            ValueError: If ``reading_timeout`` is negative.
        """
        if reading_timeout < 0:
            raise ValueError(f"reading_timeout must be 0 or more, not {reading_timeout}")
        super().__init__(settings=ServiceSettings(model=None), **kwargs)
        self._cid = cid
        self._api_key = api_key
        self._reading_timeout = reading_timeout
        self._client: Behavioral | None = None
        self._stream: BehavioralSignalsStream | None = None
        self._seconds = 0.0  # the user's audio so far
        self._turns = Turns()
        self._readings: list[Reading] = []  # oldest first
        self._declared_before: PerceptionCapabilities | None = None  # by producers before it
        self._vad_seen = False
        self._speaking = False
        self._speech_end = 0.0  # on the clock of the user's audio
        self._speech_end_at = 0.0  # on time.monotonic()
        # Final transcriptions, and the confirmations that follow them, waiting for a reading.
        self._held: list[TranscriptionFrame | TranscriptionFinalizedFrame] = []
        self._release_task: asyncio.Task | None = None
        self._wake = asyncio.Event()  # set when the held transcriptions may be able to go on
        self._ending = False
        self._timeouts = 0  # held transcriptions in a row that went on with no reading
        self._paused = False

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the service and log in to Behavioral Signals.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        try:
            self._client = await asyncio.to_thread(Behavioral, self._cid, self._api_key)
        except Exception as e:  # noqa: BLE001 - any login failure makes it unusable
            await self.push_error(
                f"{self}: couldn't log in to Behavioral Signals: {e}",
                e,
                force_treat_as_permanent=True,
            )
            return
        self._stream = BehavioralSignalsStream(self._client, self._report, self._on_reading)

    def service_metadata_frame(self) -> PerceptionMetadataFrame | None:
        """The signals this service reports, or None when it couldn't log in.

        Returns:
            The metadata frame to broadcast at start.
        """
        if not self._stream:
            return None
        return PerceptionMetadataFrame(service_name=self.name, perception=self._capabilities())

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Stream the user's audio and its turn ends, and set the perception of transcriptions.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, InputAudioRawFrame):
            await self._send(frame)
        elif isinstance(frame, EagerTranscriptionFrame) and frame.text.strip():
            self._add_reading(frame, self._perceive(*self._turns.so_far(self._seconds)))
        elif isinstance(frame, TranscriptionFrame) and frame.text.strip():
            if direction == FrameDirection.DOWNSTREAM and self._holds():
                self._hold(frame)
                return
            self._add_reading(frame, self._perceive(*self._turns.final(self._seconds)))
        elif (
            isinstance(frame, TranscriptionFinalizedFrame)
            and direction == FrameDirection.DOWNSTREAM
            and self._held
        ):
            # Confirms the transcriptions before it, so it must not overtake them.
            self._hold(frame)
            return
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            self._vad_seen = True
            self._speaking = True
            self._wake.set()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._vad_seen = True
            self._speaking = False
            self._speech_end = self._seconds - frame.stop_secs
            self._speech_end_at = time.monotonic() - frame.stop_secs
            if self._stream:
                self._stream.end_turn()
        elif isinstance(frame, UserStartedSpeakingFrame):
            self._turns.started()
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._turns.stopped(self._seconds)
            if self._stream and not self._vad_seen:
                self._stream.end_turn()
        elif (
            isinstance(frame, STTMetadataFrame)
            and direction == FrameDirection.DOWNSTREAM
            and self._stream
        ):
            # Transcriptions reach the user aggregator up to this much later than the STT sends them.
            frame.ttfs_p99_latency += self._reading_timeout
        elif (
            isinstance(frame, PerceptionMetadataFrame)
            and direction == FrameDirection.DOWNSTREAM
            and self._stream
        ):
            # Declared again with its signals: the LLM keeps the last declaration only.
            self._declared_before = frame.perception
            frame = self.service_metadata_frame()
        await self.push_frame(frame, direction)

    async def stop(self, frame: EndFrame):
        """Pass the held transcriptions on, and close the stream.

        Args:
            frame: The end frame.
        """
        if self._release_task:
            self._ending = True
            self._wake.set()
            await self._release_task
        await super().stop(frame)
        self._close()

    async def cancel(self, frame: CancelFrame):
        """Drop the held transcriptions, and close the stream.

        Args:
            frame: The cancel frame.
        """
        await super().cancel(frame)
        await self._drop_held()
        self._close()

    async def cleanup(self):
        """Drop the held transcriptions, and close the stream and the client."""
        await super().cleanup()
        await self._drop_held()
        self._close()
        if self._client:
            self._client.close()
            self._client = None

    async def _send(self, frame: InputAudioRawFrame) -> None:
        if self._stream and frame.num_channels != 1:
            self._close()  # its readings would be mistimed
            await self.push_error(
                f"{self}: Behavioral Signals reads mono audio only, "
                f"but got {frame.num_channels} channels; stopped reading"
            )
        if self._stream:
            self._stream.send(frame.audio, frame.sample_rate, self._seconds)
        self._seconds += frame.num_frames / frame.sample_rate

    def _holds(self) -> bool:
        """Whether a final transcription waits for the reading of the speech's last words."""
        if self._held:
            return True  # it must not overtake them
        return bool(
            self._stream
            and self._reading_timeout > 0
            and self._vad_seen
            and not self._speaking
            and not self._paused
        )

    def _hold(self, frame: TranscriptionFrame | TranscriptionFinalizedFrame) -> None:
        self._held.append(frame)
        if not self._release_task:
            self._release_task = self.create_task(self._release_transcriptions())

    async def _release_transcriptions(self) -> None:
        """Push the held transcriptions on with their readings, in order."""
        try:
            while self._held:
                await self._wait_for_release()
                held, self._held = self._held, []
                for frame in held:
                    if isinstance(frame, TranscriptionFrame):
                        span = self._turns.final(self._seconds)
                        self._add_reading(frame, self._perceive(*span))
                    await self.push_frame(frame)
        finally:
            self._release_task = None

    async def _wait_for_release(self) -> None:
        """Wait until the user speaks again, the speech's end is read, or the wait runs out."""
        while True:
            self._wake.clear()
            if self._speaking or self._ending:
                return
            self._drain()
            if any(r.end >= self._speech_end - END_TOLERANCE_S for r in self._readings):
                self._timeouts = 0
                return
            left = self._speech_end_at + self._reading_timeout - time.monotonic()
            if left <= 0:
                self._timeouts += 1
                logger.debug(
                    f"{self}: no reading of the speech's end after {self._reading_timeout}s"
                )
                if self._timeouts >= TIMEOUTS_TO_PAUSE:
                    logger.warning(
                        f"{self}: no reading of the speech's end {self._timeouts} times in a row, "
                        "holding no transcription until a reading arrives"
                    )
                    self._paused = True
                return
            try:
                await asyncio.wait_for(self._wake.wait(), left)
            except TimeoutError:
                pass

    async def _drop_held(self) -> None:
        if self._release_task:
            await self.cancel_task(self._release_task)
            self._release_task = None
        self._held = []

    def _capabilities(self) -> PerceptionCapabilities:
        """The signals declared before it, then its own."""
        if self._declared_before:
            return self._declared_before.merge(CAPABILITIES)
        return CAPABILITIES

    def _add_reading(
        self,
        frame: TranscriptionFrame | EagerTranscriptionFrame,
        reading: list[PerceptionSignal] | None,
    ) -> None:
        """Add the reading to the one the transcription carries, if any."""
        if reading:
            frame.perception = merge_perception(frame.perception, reading)

    def _drain(self) -> None:
        if self._stream:
            self._readings.extend(self._stream.drain())

    def _perceive(self, start: float, end: float) -> list[PerceptionSignal] | None:
        """The readings that count for the span merged per signal, or None when none does."""
        self._drain()
        # No transcription reads audio before the last turn.
        self._readings = [r for r in self._readings if r.end >= self._turns.last[0]]
        return merge_readings(self._readings, start, end) or None

    def _on_reading(self) -> None:
        """Wake the held transcriptions. Called from the stream's thread."""
        self.get_event_loop().call_soon_threadsafe(self._reading_arrived)

    def _reading_arrived(self) -> None:
        if self._paused:
            self._paused = False
            self._timeouts = 0
        self._wake.set()

    def _report(self, message: str) -> None:
        """Report a stream error upstream. Called from the stream's thread."""
        coroutine = self.push_error(f"{self}: {message}")
        asyncio.run_coroutine_threadsafe(coroutine, self.get_event_loop())

    def _close(self) -> None:
        if self._stream:
            self._stream.close()
            self._stream = None
