#
# Copyright (c) 2026, Behavioral Signal Technologies, Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Which audio of the user's turns each transcription reads."""

from pipecat_behavioralsignals.signals import MIN_OVERLAP_S


# A span of the user's audio: where it starts and ends, in seconds from the first audio.
Span = tuple[float, float]


class Turns:
    """The user's turns, from the turn frames and the final transcriptions that pass.

    A turn's audio runs from the end of the previous turn to its own end. A
    ``UserStoppedSpeakingFrame`` ends a turn. With no turn frames, each final
    transcription does.
    """

    def __init__(self):
        """Start with no audio and no turn."""
        self.start = 0.0  # where the open turn's audio starts
        self.last: Span = (0.0, 0.0)  # the audio of the turn that ended last
        self._open = False
        self._seen_start = False
        self._seen_stop = False
        self._open_read = False  # whether a final transcription read the open turn
        self._last_read = False  # whether a final transcription read the last turn

    def started(self) -> None:
        """Record a ``UserStartedSpeakingFrame``: a turn is open."""
        self._open = True
        self._seen_start = True

    def stopped(self, at: float) -> None:
        """Record a ``UserStoppedSpeakingFrame``: the open turn ends.

        Args:
            at: The user's audio so far, in seconds.
        """
        self._open = False
        self._seen_stop = True
        if at > self.start:
            self.last = (self.start, at)
            self.start = at
            self._last_read, self._open_read = self._open_read, False
        else:  # no audio since the last turn end, so the turn that ended is still the last one
            self._last_read = self._last_read or self._open_read
            self._open_read = False

    def final(self, at: float) -> Span:
        """The audio a final transcription with text reads.

        Args:
            at: The user's audio so far, in seconds.

        Returns:
            The span the transcription reads.
        """
        span = self._final(at)
        # One that comes right after a stop frame holds none of the open turn.
        if not self._seen_stop or at - self.start >= MIN_OVERLAP_S:
            self._open_read = True
        return span

    def so_far(self, at: float) -> Span:
        """The audio an eager transcription reads: the turn so far.

        Args:
            at: The user's audio so far, in seconds.

        Returns:
            The span the transcription reads.
        """
        if self._seen_start and not self._open:
            return self.last
        return (self.start, at)

    def _final(self, at: float) -> Span:
        if not self._seen_start and not self._seen_stop:
            if at > self.start:
                self.last = (self.start, at)
                self.start = at
            return self.last
        if self._seen_start:
            return (self.start, at) if self._open else self.last
        # Stop frames but no start frames: nothing tells a late final from the next turn's.
        if not self._last_read:
            self._last_read = True
            return (self.last[0], at)
        if at - self.start < MIN_OVERLAP_S:
            return self.last
        return (self.start, at)
