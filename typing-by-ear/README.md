# typing-by-ear

Acoustic keystroke recovery: work out which keys were pressed from the sound of typing.
Part of the MASINT side-channel collection. **Use it on your own keyboard only.**

You record yourself typing prompted sentences while the tool logs your key presses on the same
clock as the audio, so every keystroke sound comes out labelled automatically.

## Setup (macOS, Python 3.10–3.12)

```bash
cd typing-by-ear
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[cnn,test]'
pytest -q                       # synthetic tests, no microphone needed
typing-by-ear demo              # whole pipeline on synthetic audio
```

The first `capture` run prompts for **Microphone** and **Input Monitoring** access for your
terminal (System Settings → Privacy & Security). Restart the terminal after granting them.

## Workflow

```bash
typing-by-ear capture --prompts 20      # ~4 min; repeat for several sessions
typing-by-ear segment                   # data/sessions/* -> data/keystrokes-<mic>.npz per mic
typing-by-ear train --dataset data/keystrokes-macbook.npz --model both
```

With two or more sessions, the last session is the test set. That's the honest number,
since it measures a recording the model has never heard.

Tips: use a quiet room, keep the laptop in the same spot, and type at your normal speed.
Record at least 3 sessions on different days. `data/` is git-ignored.

## Multiple microphones

One session can record several mics at once, so they share the same keystroke labels. This lets
you compare mics and test transfer (train on one, test on another).

```bash
typing-by-ear capture --list-devices                      # see indices and names
typing-by-ear capture --device "MacBook" --device "AirPods"   # record both live
```

- **iPhone, live:** enable it as a Continuity Camera mic, then add `--device "iPhone"`.
- **iPhone, Voice Memo:** record on the phone during the session, AirDrop the file over, then
  align it automatically (no clapper needed):

  ```bash
  typing-by-ear import-recording data/sessions/<session> memo.m4a --name iPhone
  ```

  Import recovers the start offset and clock drift by correlating the recording's energy with the
  key log, and adds the phone as another microphone. `.m4a` needs `afconvert` (built into macOS)
  or `ffmpeg`; `.wav` needs neither.

If opening several independent input streams misbehaves, make an **Aggregate Device** in
**Audio MIDI Setup** (combine the mics you want) and record that one device instead.

`segment` writes one dataset per mic, each resampled to 48 kHz so they're comparable. Cross-mic
transfer — how well a model trained on one mic works on another:

```bash
typing-by-ear train --dataset data/keystrokes-macbook.npz --test-dataset data/keystrokes-iphone.npz
```

## How it works

| Stage | Method |
|---|---|
| Capture | one `sounddevice` stream per mic logs (sample index, ADC time); `pynput` stamps every key on every stream's clock |
| Alignment | linear fit of clock pairs, then the key-to-click delay by averaging energy over all key-downs, refined against nearby onsets |
| Import | cross-correlate an external recording's energy with the key log for start offset, then a per-chunk line for drift |
| Onsets | 2 ms frame energy 10 dB above a rolling 250 ms median noise floor |
| Features | 150 ms clips → 64-band log-mel (5 ms hop); flattened MFCCs for the baseline |
| Models | Standardised logistic regression; 3-block CNN with SpecAugment-style masking |

Labels: a–z, 0–9 and space (37 classes).

## Roadmap

1. Distance and channel tests: phone across the room, Zoom recordings.
2. Language-model decoding from per-key probabilities to words.
3. Unsupervised attack: clustering plus language model, no labels.
4. Defences: noise masking and typing style.

## Privacy

The key logger is system-wide while `capture` runs. Stay in the terminal and type only the
prompts, never passwords or private text. Recordings stay on your machine.
