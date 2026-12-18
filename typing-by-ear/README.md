# typing-by-ear

Acoustic keystroke recovery: work out which keys were pressed from the sound of typing.
Part of the MASINT side-channel collection. **Use it on your own keyboard only.**

You record yourself typing prompted sentences while the tool logs your key presses on the same
clock as the audio, so every keystroke sound comes out labelled automatically.

## Setup (macOS, Python 3.10–3.12)

```bash
cd typing-by-ear
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[live,rerank,test]'
pytest -q                       # synthetic tests, no microphone needed
typing-by-ear demo              # whole pipeline on synthetic audio
```

The first `capture` run prompts for **Microphone** and **Input Monitoring** access for your
terminal (System Settings → Privacy & Security). Restart the terminal after granting them.

## Live demo

```bash
typing-by-ear fit        # train on every session, save data/live-macbook.joblib (needs PyTorch)
typing-by-ear listen     # no key logger: type in another window and watch
typing-by-ear replay session-20261218-5-two --output data/replay.html
```

Checklist for a live test:

1. Built-in mic (not AirPods), same laptop, desk and room as the recordings, quiet.
2. Notes on the left half of the screen, this terminal on the right. Start `listen`, click into Notes.
3. Type ordinary sentences at your usual speed, Enter after each. Never anything private: the mic hears it.
4. Good output: letters appear as you type, the press count tracks your keystrokes, and words settle on
   each space. Expect about half the words right on a good day, not a clean transcript.
   Dim letters are unsure ones; grey italic text is a suggested completion that was never heard.
5. A heard Enter, or a pause over 2 s, starts a new line. The "raw presses" row shows one symbol per
   detected press (`?` = unsure): a key missing there was never heard; a wrong one was misread.
6. Ctrl-C to stop (`--transcript file.txt` saves what was heard).

`listen` does not use GPT-2; only `evaluate --rerank` does.

`listen --teacher` also runs the key logger to show live accuracy and saves the session for training.
**It logs keys system-wide.** Afterwards run `typing-by-ear diagnose <session>` (results by position in
the sentence, while the model has not seen it), then `fit` again to train on it.
Only open model files you made yourself: joblib files can run code when loaded.

## Results

`typing-by-ear evaluate --rerank`, MacBook mic, leave-one-session-out (train on the other three).
Same person, keyboard, room and day, so expect worse on another day. Guessing the most common key
scores about 19% per key. Sessions: S2 `131421`, S3 `3-half`, S4 `4-one`, S5 `5-two`.

| Held out | S2 | S3 | S4 (tuning) | **S5** |
|---|---|---|---|---|
| Press precision / recall (±15 ms) | 86 / 90% | 91 / 93% | 93 / 95% | **90 / 92%** |
| Presses found / typed | 800 / 762 | 1382 / 1351 | 1241 / 1205 | **1328 / 1297** |
| Releases taken for presses | 50 | 52 | 45 | **82** |
| Per key, key-log timing | 49.6% | 65.6% | 70.1% | **63.5%** |
| Per key, detected presses | 51.2% | 68.5% | 70.8% | **64.9%** |
| Word / char error, key-log timing | 87 / 59% | 40 / 25% | 36 / 20% | **42 / 25%** |
| Word / char error, audio only | 85 / 60% | 47 / 29% | 47 / 25% | **57 / 36%** |

S5 with key-log timing, word / character error: per-key guesses 84 / 37%, old dictionary 53 / 28%,
beam search 42 / 24%.

The audio-only rows and the re-ranking below were measured before backspace gating (a letter can now
be read as backspace only if backspace scores at least 0.2). With a model trained on S2 and S3, that
change took audio-only character error from 34 to 27% on S4 (used to choose it) and 42 to 36% on S5.
Run `evaluate` again for current four-fold numbers.

GPT-2 re-ranking (beam run sentence by sentence, word error before → after):

| Held out | S2 | S3 | S4 (tuning) | S5 |
|---|---|---|---|---|
| Key-log timing | 85.1 → 85.8 | 38.0 → 37.6 | 34.7 → 33.5 | 42.0 → 42.4 |
| Audio only | 86.5 → 87.2 | 46.1 → 45.0 | 47.9 → 48.8 | 57.3 → 58.0 |

It gives no reliable gain, so `listen` does not use it. A one-off LLM rewrite of the S5 text
(`gpt-oss-120b`) did not help either: word error unchanged, audio-only character error 36 → 38%.

Settings (detector design and threshold, language-model and re-ranking weights) were chosen on S4
with models trained on S2 and S3. S5 was not used to choose them, but it was looked at while the
decoder was being developed.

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
| Press detector | 10 ms log-mel frames above a trailing noise floor → small dilated CNN: press / release / nothing (releases lag key-up by ~27 ms, presses key-down by ~13 ms) |
| Words | beam search with a bigram language model; optional GPT-2 re-ranking (`dhub pm openai-community/gpt2`) |

Labels: a–z, 0–9 and space (37 classes).

## Roadmap

1. Distance and channel tests: phone across the room, Zoom recordings.
2. Fewer missed and extra presses: the main gap between audio-only and key-log timing.
3. Unsupervised attack: clustering plus language model, no labels.
4. Defences: noise masking and typing style.

## Privacy

The key logger is system-wide while `capture` runs. Stay in the terminal and type only the
prompts, never passwords or private text. Recordings stay on your machine.

## Distant mics and reading text back

A distant mic's clicks sit near the noise floor, so onset detection latches onto the wrong sounds.
Let a clear mic place the clicks instead (the lag between mics is measured by cross-correlation):

```bash
typing-by-ear segment --microphones iphone --reference macbook
typing-by-ear segment --microphones macbook airpods      # AirPods: keep onset snapping, its lag wanders
```

`decode` trains on every session but one and reads the held-out one back as text, using the key log
for timing:

```bash
typing-by-ear decode --dataset data/keystrokes-macbook.npz
```

The decoder is a beam search in which each click may be a letter, space, enter or backspace, scored by
the classifier plus a word-bigram language model (`wordfreq`, and Norvig's web bigram counts,
downloaded once to `data/lm/`). Nothing in the language model comes from the typing prompts.
