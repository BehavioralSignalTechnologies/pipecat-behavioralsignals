# pipecat-behavioralsignals

<p align="center">
  <img src="https://raw.githubusercontent.com/BehavioralSignalTechnologies/behavioralsignals-python/main/assets/logo.png" alt="Behavioral Signal Technologies"/>
</p>

<div align="center">

[![Discord](https://badgen.net/discord/members/fxjRrbMH3Q/?color=8978cc&icon=discord)](https://discord.com/invite/fxjRrbMH3Q)
[![readme.io](https://badgen.net/badge/readme.io/Documentation/?color=black)](https://docs.behavioralsignals.com/)
[![CI](https://github.com/BehavioralSignalTechnologies/pipecat-behavioralsignals/actions/workflows/ci.yml/badge.svg)](https://github.com/BehavioralSignalTechnologies/pipecat-behavioralsignals/actions/workflows/ci.yml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![PyPI](https://badgen.net/pypi/v/pipecat-behavioralsignals)](https://pypi.org/project/pipecat-behavioralsignals/)
[![Python](https://badgen.net/pypi/python/pipecat-behavioralsignals)](https://pypi.org/project/pipecat-behavioralsignals/)
[![Pipecat](https://badgen.net/badge/Pipecat/1.17/blue)](https://github.com/pipecat-ai/pipecat)
[![License](https://badgen.net/badge/license/BSD-2-Clause/blue)](https://github.com/BehavioralSignalTechnologies/pipecat-behavioralsignals/blob/main/LICENSE)
[![Contributor Covenant](https://badgen.net/badge/Contributor%20Covenant/2.1/4baaaa)](https://github.com/BehavioralSignalTechnologies/pipecat-behavioralsignals/blob/main/CODE_OF_CONDUCT.md)

</div>

Lets a [Pipecat](https://github.com/pipecat-ai/pipecat) voice agent hear how the user speaks, not
just what they say. It streams the user's voice to the
[Behavioral Signals](https://behavioralsignals.com/) API and adds what it reads, such as emotion,
energy and hesitation, to each user turn. The LLM reads it with the user's words.

It uses Pipecat's Real-Time Context Standard (RCS): it is a perception producer. Pipecat ships
its own too: `PipecatToneReader` reads the words, and `PipecatVoiceReader` reads the voice with a
Pipecat model. This one reads the voice with the Behavioral Signals API, and can run with them.

Maintained by Behavioral Signal Technologies, the company behind the Behavioral Signals API.

## Installation

```bash
uv add pipecat-behavioralsignals
```

Or with pip:

```bash
pip install pipecat-behavioralsignals
```

Requires Python 3.12 or later and Pipecat 1.17.

## Prerequisites

A Behavioral Signals account. Create one and an API key in the
[Behavioral Signals portal](https://portal.behavioralsignals.com/). Set your client ID (CID) and API key:

```bash
export BEHAVIORALSIGNALS_CID=...
export BEHAVIORALSIGNALS_API_KEY=...
```

You can also pass them to the service as `cid` and `api_key`.

The service streams all of the user's input audio for the whole call, silence included, and
streaming is billed by the minute. See the portal for prices.

## Usage

Put `BehavioralSignalsPerceptionService` right after your STT service, and turn on expressive
conversation:

```python
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker

from pipecat_behavioralsignals import BehavioralSignalsPerceptionService

perception = BehavioralSignalsPerceptionService()

pipeline = Pipeline([
    transport.input(),
    stt,
    perception,
    user_aggregator,
    llm,
    tts,
    transport.output(),
    assistant_aggregator,
])

worker = PipelineWorker(pipeline, params=PipelineParams(enable_expressive_conversation=True))
```

Things to know:

- It reads the audio that the STT service passes on. STT services do that by default; do not set
  `audio_passthrough=False`.
- It expects 16-bit mono audio, which is what Pipecat transports give by default. On audio with
  more channels it reports an error and stops reading.
- It adds its reading to the one a transcription already carries, such as from a `PipecatToneReader`
  placed before it, and declares that producer's signals again with its own.
- Without `enable_expressive_conversation=True`, the LLM does not see the readings.
- Give the user aggregator a VAD analyzer, as the example does with
  `LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())`. Without one, the service cannot wait
  for the reading of a turn's last words, so set `reading_timeout=0`. See
  [How it works](#how-it-works).
- A final transcription can reach the user aggregator up to `reading_timeout` seconds later than
  the STT service sends it, 1 second by default. `reading_timeout=0` turns that wait off.
- The service adds `reading_timeout` to the STT latency that the stop strategies wait for, also
  when it holds nothing. With an STT service that does not mark its transcriptions finalized, each
  turn can then end up to `reading_timeout` seconds later. That is why a setup with no VAD analyzer
  should set `reading_timeout=0`.
- `reading_timeout` must be longer than the VAD's `stop_secs` (0.2 s by default), since the wait
  counts from when the user stopped speaking and the VAD reports that `stop_secs` later. With a
  shorter one the service warns once and holds nothing.

## What the LLM sees

At start, the service declares its signals in a `PerceptionMetadataFrame`. Pipecat uses it to tell
the LLM how to read them. Then each user message starts with the reading, like this:

```
([voice_emotion angry=0.71, neutral=0.20, sad=0.06, happy=0.03],[positivity negative=0.72, neutral=0.20, positive=0.08],[strength strong=0.64, neutral=0.30, weak=0.06],[speaking_rate fast=0.50, normal=0.40, slow=0.10],[hesitation no=0.80, yes=0.20],[engagement engaged=0.55, neutral=0.35, withdrawn=0.10],[intensity value=0.61]) I already told you, I was charged twice.
```

The signals have the names of the Behavioral Signals tasks, except `voice_emotion` (the `emotion`
task), which is kept apart from Pipecat Tone's `emotion`, read from the words:

| Signal | What it reads | Labels |
|---|---|---|
| `voice_emotion` | The emotion in the voice | `happy`, `angry`, `sad`, `neutral` |
| `strength` | Arousal: the energy in the voice | `strong`, `weak`, `neutral` |
| `positivity` | Valence: how positive the tone of voice is | `positive`, `negative`, `neutral` |
| `speaking_rate` | How fast the user speaks, compared to speakers in general | `fast`, `slow`, `normal` |
| `hesitation` | Whether the user sounds hesitant | `yes`, `no` |
| `engagement` | Whether the user sounds involved or detached | `engaged`, `withdrawn`, `neutral` |
| `intensity` | How intense the emotion is, whichever emotion it is | a value from 0 to 1 |

Each label has its score over the whole turn, from 0 to 1, likeliest first. How a turn's scores
are worked out is under [How it works](#how-it-works).
The API's speaker signals (age and gender) are not sent.

## How it works

Behavioral Signals reads the voice in short windows of about 2 seconds, and each reading arrives
about 1 to 2.5 seconds after its audio. The service keeps every reading from the turn that ended
last on. On each final transcription it merges the readings of the transcription's turn into one
reading per signal, so that the reading covers the whole turn:

- Each reading counts with the seconds of audio it shares with the turn. A reading that shares
  less than 0.1 seconds with the turn does not count, so the reading of a long turn's end does not
  become the reading of a short reply after it.
- `intensity`, `speaking_rate` and `hesitation` take the mean over the turn.
- `voice_emotion`, `strength`, `positivity` and `engagement` take the mean too, except that a label
  other than `neutral` takes its highest score in any one window that lies at least half inside
  the turn, when that score reaches 0.5. So a short angry moment in a long calm turn keeps a score
  of 0.5 or more, where the mean would bring it down. Labels are listed by score, so the angry
  moment comes first only when its score is higher than the mean of `neutral`.

A turn with no reading, such as a very short one, gives a message with no reading at the start.

A turn's audio runs from the end of the previous turn to the end of its own:

- When the user aggregator sends `UserStartedSpeakingFrame` and `UserStoppedSpeakingFrame`, which
  it does by default, a `UserStoppedSpeakingFrame` ends the turn. A final transcription reads the
  turn so far while the turn is open, and the whole turn once it has ended. When a turn has several
  final transcriptions, each carries the turn so far, and Pipecat merges them into the turn's
  message.
- With `UserStoppedSpeakingFrame` but no `UserStartedSpeakingFrame`, nothing tells a late final
  transcription from the first one of the next turn. A final that arrives 0.1 seconds of audio or
  more after a turn ended reads that turn, and also counts as the first final of the next turn. So a
  second late final in a row reads only the audio after its own turn's end. For example, with turn
  ends at 5 and 9 seconds and finals at 5.5 and 9.5 seconds, the second final reads 9 to 9.5 seconds
  and not 5 to 9.5 seconds. Send both frames to avoid it.
- With no such frames, each final transcription ends a turn, and one with no new audio reads the
  previous turn again.
- An eager transcription reads the turn so far and ends nothing.

The last words of a turn are read last, so the service waits for their reading. When the VAD of
the user aggregator hears the user stop, it sends a `VADUserStoppedSpeakingFrame` back through the
service, and the service tells the API that the speech ended. The API then reads the last words at
once instead of waiting for silence. A final transcription that arrives while the user is silent is
held until the reading that reaches the end of the speech arrives. It goes on sooner when the user
speaks again, and at the latest `reading_timeout` seconds after the speech ended, 1 second by
default. When the wait runs out three times in a row, the service holds nothing until the reading
of a speech's end arrives within `reading_timeout` again, so a stream that stopped answering, or
that keeps answering late, does not slow down every turn. Set `reading_timeout=0` to hold nothing.

When the user speaks again while transcriptions are held, they go on with `finalized` off, and a
held `TranscriptionFinalizedFrame` is dropped, because the stop strategies must not take the
transcription as complete while the user is still speaking. When several transcriptions are held
until the speech's end, only the last one keeps `finalized`.

The hold needs a VAD analyzer on the user aggregator (`LLMUserAggregatorParams(vad_analyzer=...)`).
Without one, no `VADUserStoppedSpeakingFrame` passes through the service. It then holds nothing,
and tells the API that the turn ended on each `UserStoppedSpeakingFrame` instead, so the reading of
a turn's last words usually arrives after its transcription has passed. A setup with neither frame
never tells the API that the speech ended, and the API waits for silence to close each piece.

The service tells the API that the speech ended at each pause the VAD reports, and a turn can have
several. A final transcription does not tell it, because STT services such as Deepgram send one at
each short pause.

A held transcription keeps the turn open, because Pipecat's stop strategies end a turn only once
they have its transcription. Some stop strategies also wait after the speech ends, for as long as
the STT latency that `STTMetadataFrame` reports, in case more of the transcription is coming. The
service adds `reading_timeout` to that latency, because a transcription can reach them that much
later.

## Your users' audio

The service sends the user's audio to the Behavioral Signals API. The
[SDK README](https://github.com/BehavioralSignalTechnologies/behavioralsignals-python) says a
stream's results are saved there and can be fetched later. Tell your users, and check that this
fits your privacy terms.

## Running the example

[examples/bot.py](https://github.com/BehavioralSignalTechnologies/pipecat-behavioralsignals/blob/main/examples/bot.py) is a voice agent you talk to in the browser. It uses Deepgram
for speech to text and text to speech, and OpenAI for the LLM.

```bash
git clone https://github.com/BehavioralSignalTechnologies/pipecat-behavioralsignals.git
cd pipecat-behavioralsignals
uv sync
cp examples/env.example .env   # then fill in the keys
uv run examples/bot.py
```

Open http://localhost:7860/client and talk. The bot logs each turn's reading, as `Voice: ...`.

## Compatibility

Tested with Pipecat v1.17.0 and behavioralsignals 1.2.1. RCS is an alpha in Pipecat, so its types
may change between releases.

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run ruff format --check
```

The tests need no credentials: the Behavioral Signals client is faked. See
[CONTRIBUTING.md](https://github.com/BehavioralSignalTechnologies/pipecat-behavioralsignals/blob/main/CONTRIBUTING.md) for more, and
[SECURITY.md](https://github.com/BehavioralSignalTechnologies/pipecat-behavioralsignals/blob/main/SECURITY.md) to report a security problem.

## License

BSD 2-Clause. See [LICENSE](https://github.com/BehavioralSignalTechnologies/pipecat-behavioralsignals/blob/main/LICENSE).
