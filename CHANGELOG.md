# Changelog

## 0.5.2 (2027-01-02)

- Supports Pipecat 1.19 as well as 1.18 (`>=1.18.0,<1.20`).

## 0.5.1 (2026-12-23)

- Needs only your API key: requires `behavioralsignals>=1.7.0`, which takes the client from the
  key. `cid` and `BEHAVIORALSIGNALS_CID` still work but are not needed.

## 0.5.0 (2026-12-09)

- Requires Pipecat 1.18 (`>=1.18.0,<1.19`). On Pipecat 1.17, use 0.4.0.

## 0.4.0 (2026-12-09)

- A final transcription reads its own turn: from the end of the previous turn to the
  `UserStoppedSpeakingFrame` that ends it. The reading of a turn's last words no longer goes to a
  short reply after it, and a turn with no transcription is no longer read by the next one.
- With `UserStoppedSpeakingFrame` but no `UserStartedSpeakingFrame`, a final transcription that
  arrives 0.1 s of audio or more after a turn ended reads that turn, and also counts as the first
  final of the next turn. So of two late finals in a row, the second reads only the audio after its
  own turn's end, where 0.3.0 read the whole turn.
- A final transcription carries one reading per signal, merged from every reading of its turn,
  instead of the latest reading that had arrived. Each reading counts with the seconds it shares
  with the turn, and not at all under 0.1 s. Values and label scores take the mean weighted by
  those seconds, and labels are sorted by that mean. When a turn has several final transcriptions,
  each carries the turn so far, and Pipecat's user aggregator keeps the highest of each label and
  value across them.
- Tells the API that the speech ended on each `VADUserStoppedSpeakingFrame`, so at each pause the
  VAD reports. Without VAD frames it does so on each `UserStoppedSpeakingFrame`, as before.
- A final transcription that arrives while the user is silent waits for the reading of the
  speech's last words, at most `reading_timeout` seconds after the speech ended (new argument,
  1.0 by default, 0 turns it off; it must be finite and longer than the VAD's `stop_secs` to hold
  anything). After three waits in a row that ran out, it holds nothing until the reading of a
  speech's end arrives in time. Without VAD frames nothing is held.
- When the user speaks again, held transcriptions go on with `finalized` off and a held
  `TranscriptionFinalizedFrame` is dropped. Of several transcriptions held to the speech's end,
  only the last keeps `finalized`.
- Adds `reading_timeout` to the STT latency that `STTMetadataFrame` reports, so the stop strategies
  wait for a held transcription. This applies also when nothing is held, so set
  `reading_timeout=0` when the user aggregator has no VAD analyzer.
- A `TranscriptionFinalizedFrame` waits behind the held transcriptions it confirms, and held
  transcriptions go on before an `EndFrame`.
- Skips API results that are not of a segment.
- The signal descriptions tell the LLM a reading covers the whole turn.

## 0.3.0 (2026-11-27)

- When the user aggregator ends the user's turn (a `UserStoppedSpeakingFrame`), tells the API that
  the turn ended, so the API reads the turn's last words at once instead of waiting for silence.
  Final and eager transcriptions don't end the turn.
- Requires behavioralsignals 1.2.0 (`>=1.2.0,<2`), the first SDK that sends the end of a turn.
- Requires Pipecat 1.17 (`>=1.17.0,<1.18`). On Pipecat 1.16, use 0.2.1.

## 0.2.1 (2026-11-17)

- The Documentation link (PyPI, README badge, GitHub issue page) now points to
  docs.behavioralsignals.com instead of behavioralsignals.readme.io.

## 0.2.0 (2026-11-12)

- Requires Pipecat 1.16 (`>=1.16.0,<1.17`). On Pipecat 1.15, use 0.1.0.
- Adds its reading to the one a transcription already carries, as Pipecat 1.16 producers do,
  instead of replacing it. Signals declared by a producer before it are declared again with its own.
- Renamed the `emotion` signal to `voice_emotion`, so it is not merged with Pipecat Tone's
  `emotion`, which is read from the words.
- An eager transcription with no text is no longer read, like a final one.
- The signal descriptions tell the LLM a reading covers a recent part of the turn, often not its
  end, instead of its latest part.
- README: names `PipecatVoiceReader`; removed the "Known limits" section, reordered the signals
  in the example reading, and fixed the example's wording.

## 0.1.0 (2026-11-11)

- `BehavioralSignalsPerceptionService`: streams the user's voice to Behavioral Signals and sets
  the `perception` of each transcription, for Pipecat 1.15's expressive conversation (RCS).
