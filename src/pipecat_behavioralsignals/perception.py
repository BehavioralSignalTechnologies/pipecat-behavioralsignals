#
# Copyright (c) 2026, Behavioral Signal Technologies, Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The service that reads how the user spoke with Behavioral Signals."""

import math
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

from pipecat_behavioralsignals.turns import Span, Turns
from pipecat_behavioralsignals.stream import BehavioralSignalsStream
from pipecat_behavioralsignals.signals import CAPABILITIES, Reading, merge_readings


# A reading that ends this close to the end of the user's speech covers its last words.
END_TOLERANCE_S = 0.3
# After this many waits in a row ran out with no reading of the speech's end, it holds nothing
# until such a reading arrives in time, so a stream that stopped answering does not slow every turn.
TIMEOUTS_TO_PAUSE = 3


class BehavioralSignalsPerceptionService(AIService):
    """Reads how the user spoke from their voice with Behavioral Signals.

    Goes between the STT service and the user aggregator. It streams the user's
    audio, which the STT service passes on, to the Behavioral Signals streaming
    API. On each final or eager transcription with text it adds to
    ``perception`` one reading per signal, which ``merge_readings`` merges
    from the readings of the audio that ``Turns`` gives the transcription.
    With no such reading ``perception`` stays as it was. Transcriptions with
    no text pass through unread. A reading a producer before it set, such as
    ``PipecatToneReader``, is kept, merged with ``merge_perception``.

    On each ``VADUserStoppedSpeakingFrame``, which the user aggregator sends
    back through it when its VAD hears the user stop, it tells the API that
    the speech ended, so the API reads the last words at once. A final
    transcription that arrives while the user is silent then waits for the
    reading of those words. It goes on when that reading arrives, when the
    user speaks again, or ``reading_timeout`` seconds after the speech ended.
    So that the stop strategies wait that much longer, the service adds
    ``reading_timeout`` to the STT latency that ``STTMetadataFrame`` reports.
    After a few waits in a row that ran out, it holds nothing until the
    reading of a speech's end arrives in time again. A
    ``TranscriptionFinalizedFrame`` that arrives meanwhile goes on right
    after the held transcriptions, and an ``EndFrame`` lets them go on at
    once. When the user speaks again, the held transcriptions go on with
    ``finalized`` off, and the confirmation is dropped, since more words are
    coming. ``reading_timeout=0`` holds nothing.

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
                ``BEHAVIORALSIGNALS_CID`` environment variable. Not needed:
                without it, the API takes the client from your API key.
            api_key: Your Behavioral Signals API key. Defaults to the
                ``BEHAVIORALSIGNALS_API_KEY`` environment variable.
            reading_timeout: The most seconds after the user stopped speaking
                that a final transcription waits for the reading of the last
                words. 0 holds no transcription.
            **kwargs: Additional arguments passed to the parent.

        Raises:
            ValueError: If ``reading_timeout`` is negative or not finite.
        """
        if not math.isfinite(reading_timeout) or reading_timeout < 0:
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
        self._can_wait = True  # whether the deadline is still ahead when the VAD hears the stop
        self._warned_stop_secs = False
        # Final transcriptions with the audio they read, and the confirmations that follow them,
        # waiting for a reading. A frame stays here until it has been pushed.
        self._held: list[tuple[TranscriptionFrame | TranscriptionFinalizedFrame, Span | None]] = []
        self._release_task: asyncio.Task | None = None
        self._wake = asyncio.Event()  # set when the held transcriptions may be able to go on
        self._ending = False
        self._timeouts = 0  # waits in a row that ran out with no reading of the speech's end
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
            span = self._turns.final(self._seconds)
            if direction == FrameDirection.DOWNSTREAM and self._holds():
                self._hold(frame, span)
                return
            self._add_reading(frame, self._perceive(*span))
        elif (
            isinstance(frame, TranscriptionFinalizedFrame)
            and direction == FrameDirection.DOWNSTREAM
            and self._held
        ):
            # Confirms the transcriptions before it, so it must not overtake them.
            self._hold(frame, None)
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
            self._can_wait = self._reading_timeout > frame.stop_secs
            if self._reading_timeout > 0 and not self._can_wait and not self._warned_stop_secs:
                self._warned_stop_secs = True
                logger.warning(
                    f"{self}: reading_timeout ({self._reading_timeout}s) is not more than the "
                    f"VAD's stop_secs ({frame.stop_secs}s), so it ran out before the VAD heard "
                    "the user stop; holding no transcription"
                )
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
            and self._can_wait
            and not self._speaking
            and not self._paused
        )

    def _hold(
        self, frame: TranscriptionFrame | TranscriptionFinalizedFrame, span: Span | None
    ) -> None:
        self._held.append((frame, span))
        if not self._release_task:
            self._release_task = self.create_task(self._release_transcriptions())

    async def _release_transcriptions(self) -> None:
        """Push the held transcriptions on with their readings, in order."""
        try:
            while self._held:
                await self._wait_for_release()
                spoke_again = self._speaking and not self._ending
                batch = list(self._held)
                readings = [self._perceive(*span) if span else None for _, span in batch]
                transcriptions = [f for f, _ in batch if isinstance(f, TranscriptionFrame)]
                finalized = any(f.finalized for f in transcriptions)
                for (frame, _), reading in zip(batch, readings):
                    if isinstance(frame, TranscriptionFrame):
                        self._add_reading(frame, reading)
                        # The stop strategies end the turn at once on a finalized transcription.
                        frame.finalized = (
                            finalized and not spoke_again and frame is transcriptions[-1]
                        )
                    if not (spoke_again and isinstance(frame, TranscriptionFinalizedFrame)):
                        await self.push_frame(frame)
                    self._held.pop(0)
        finally:
            self._release_task = None

    async def _wait_for_release(self) -> None:
        """Wait until the user speaks again, the speech's end is read, or the wait runs out."""
        while True:
            self._wake.clear()
            if self._speaking or self._ending:
                return
            self._drain()
            if self._speech_end_read():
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
                        "holding no transcription until one arrives in time"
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

    def _prune(self, start: float) -> None:
        """Drop the readings that end before the last turn, `start` and every held span."""
        keep_from = min([self._turns.last[0], start] + [s[0] for _, s in self._held if s])
        self._readings = [r for r in self._readings if r.end >= keep_from]

    def _speech_end_read(self) -> bool:
        return any(r.end >= self._speech_end - END_TOLERANCE_S for r in self._readings)

    def _perceive(self, start: float, end: float) -> list[PerceptionSignal] | None:
        """The readings that count for the span merged per signal, or None when none does."""
        self._drain()
        self._prune(start)
        return merge_readings(self._readings, start, end) or None

    def _on_reading(self) -> None:
        """Wake the held transcriptions. Called from the stream's thread."""
        self.get_event_loop().call_soon_threadsafe(self._reading_arrived)

    def _reading_arrived(self) -> None:
        self._drain()
        self._prune(self._turns.last[0])
        in_time = time.monotonic() <= self._speech_end_at + self._reading_timeout
        if self._paused and in_time and self._speech_end_read():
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
