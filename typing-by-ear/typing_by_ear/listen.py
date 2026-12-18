"""Live: microphone -> press detector -> classifier -> beam search, printed as you type.

No key logger runs unless --teacher is given. The same `StreamingTranscriber` can be fed recorded
audio in chunks, which is how it is tested.
"""

import datetime
import queue
import sys
import time

import numpy as np

from . import detector
from .beam import BeamDecoder
from .capture import is_bluetooth, list_input_devices, resolve_device
from .keys import ENTER_LABEL, LABEL_SET, LABEL_TO_INDEX, SPACE_LABEL
from .lm import SENTENCE_START, LanguageModel, english_model
from .pipeline import CLIP_PRE_SAMPLES, CLIP_SAMPLES, SAMPLE_RATE_HZ, TrainedBundle, clip_features, load_bundle
from .session_io import FORMAT_VERSION, microphone_slug, write_session_files, write_wav

HISTORY_SAMPLES = 2 * SAMPLE_RATE_HZ  # audio kept for cutting clips
STEP_SAMPLES = int(0.03 * SAMPLE_RATE_HZ)
LOW_CONFIDENCE = 0.5
NEW_LINE_PAUSE_SEC = 2.0   # also break the line here, since Enter is not always heard
UNSURE = 0.25              # below this the raw row shows "?" for a press
RAW_SYMBOLS = {SPACE_LABEL: "␣", ENTER_LABEL: "⏎", "backspace": "⌫"}


class StreamingTranscriber:
    """Feed audio in chunks; presses are decided once enough audio after them has arrived."""

    def __init__(self, bundle: TrainedBundle, language_model: LanguageModel):
        self.bundle = bundle
        self.language_model = language_model
        self.decoder = BeamDecoder(language_model, bundle.decoder_settings)
        self.history = np.zeros(0, np.float32)
        self.history_start = 0          # absolute sample index of history[0]
        self.processed_to = 0           # presses before this sample are settled
        self.stream = detector.FeatureStream()
        self.press_samples: list[int] = []
        self.heard: list[tuple[str, float]] = []  # best key and its probability, per press
        self.raw_lines: list[str] = [""]          # one symbol per detected press, nothing dropped
        self._unprocessed = 0

    def feed(self, chunk: np.ndarray) -> bool:
        """Add audio; True if new keys were heard."""
        self.history = np.concatenate([self.history, chunk.astype(np.float32)])
        self.stream.push(chunk)
        self._unprocessed += len(chunk)
        if self._unprocessed < STEP_SAMPLES:
            return False
        self._unprocessed = 0
        return self._process(final=False)

    def _process(self, final: bool) -> bool:
        # A press is decidable once the detector has its lookahead and the classifier its whole clip.
        lookahead = 0 if final else max(detector.CONTEXT_FRAMES * detector.HOP + detector.WINDOW,
                                        CLIP_SAMPLES - CLIP_PRE_SAMPLES)
        settled_to = self.history_start + len(self.history) - lookahead
        if settled_to <= self.processed_to:
            return False
        # Only the unsettled tail (plus the network's context) goes through the network.
        first = max(0, detector.sample_to_frame(self.processed_to) - self.stream.first_frame
                    - detector.CONTEXT_FRAMES - detector.MIN_GAP_FRAMES)
        offset = (self.stream.first_frame + first) * detector.HOP
        probabilities = detector.frame_probabilities(self.bundle.network, self.stream.features[first:])
        minimum_gap = detector.MIN_GAP_FRAMES * detector.HOP
        new = []
        for press in detector.pick_presses(probabilities, self.bundle.threshold):
            absolute = offset + press.sample
            if not self.processed_to <= absolute < settled_to:
                continue
            if self.press_samples and absolute - self.press_samples[-1] < minimum_gap:
                continue
            new.append((press, bool(self.press_samples)
                        and absolute - self.press_samples[-1] > NEW_LINE_PAUSE_SEC * SAMPLE_RATE_HZ))
            self.press_samples.append(absolute)
        self.processed_to = settled_to
        if new:
            keys = self.bundle.press_probabilities(clip_features(
                self.history, [offset + press.sample - self.history_start for press, _ in new]))
            for (press, after_pause), click in zip(new, keys):
                best = int(np.argmax(click))
                key, confidence = LABEL_SET[best], float(click[best])
                if after_pause:
                    self._break_raw_line()
                    self.decoder.new_line()
                    self.heard.append((ENTER_LABEL, 1.0))  # resets the word shown as in progress
                self.heard.append((key, confidence))
                self.raw_lines[-1] += RAW_SYMBOLS.get(key, key) if confidence >= UNSURE else "?"
                if key == ENTER_LABEL and confidence >= UNSURE:
                    self._break_raw_line()
                self.decoder.push(click, press.probability)
        excess = len(self.history) - HISTORY_SAMPLES
        if excess > 0:
            self.history = self.history[excess:]
            self.history_start += excess
        return bool(new)

    def _break_raw_line(self) -> None:
        if self.raw_lines[-1]:
            self.raw_lines.append("")

    def text_lines(self) -> list[str]:
        return [" ".join(line) for line in self.decoder.lines()]

    def finish(self) -> list[str]:
        self._process(final=True)
        return self.decoder.finish()

    def view(self) -> tuple[list[list[str]], list[tuple[str, float]], str]:
        """(decoded finished words by line, keys heard since the last space, greyed completion suffix).

        The completion is a guess about letters not yet typed. It is display only: it never
        enters the decoder, the transcript or any accuracy figure, and a space replaces it.
        """
        current: list[tuple[str, float]] = []
        for key, confidence in self.heard:
            if key in (SPACE_LABEL, ENTER_LABEL):
                current = []
            elif key == "backspace":
                current = current[:-1]
            else:
                current.append((key, confidence))
        lines = self.decoder.lines()
        if current and lines:
            lines[-1] = lines[-1][:-1]  # the last decoded word is the one still being typed
        elif self.heard and self.heard[-1][0] == ENTER_LABEL:
            lines.append([])
        partial = "".join(key for key, _ in current)
        previous = lines[-1][-1] if lines and lines[-1] else SENTENCE_START
        completion = self.language_model.complete(partial, previous) if len(partial) >= 2 else None
        return lines, current, completion[len(partial):] if completion else ""


def edit_accuracy(typed: list[str], heard: list[str]) -> float:
    """1 - character error rate, floored at zero."""
    from .decode import error_rates

    return max(0.0, 1.0 - error_rates(typed, heard)[1]) if typed else 0.0


def render(transcriber: StreamingTranscriber, header: str, teacher_line: str | None):
    from rich.console import Group
    from rich.panel import Panel
    from rich.text import Text

    lines_heard, current, completion = transcriber.view()
    text = Text("\n".join(" ".join(line) for line in lines_heard[-12:]))
    if lines_heard and lines_heard[-1]:
        text.append(" ")
    for key, confidence in current:
        text.append(key, style="bold" if confidence >= LOW_CONFIDENCE else "dim")
    text.append("▏", style="cyan")
    text.append(completion, style="bright_black italic")
    lines = [Panel(text, title="heard", subtitle=f"{len(transcriber.press_samples)} presses", padding=(1, 2)),
             Text("raw presses: " + "  |  ".join(line for line in transcriber.raw_lines[-2:] if line)[-200:],
                  style="bright_black"),
             Text("dim = unsure · grey italic = suggestion, not heard · Ctrl-C to stop", style="bright_black")]
    if teacher_line:
        lines.append(Text(teacher_line, style="yellow"))
    return Group(Text(header), *lines)


def _choose_device(requested: str | None, bundle: TrainedBundle) -> dict:
    try:
        device = resolve_device(list_input_devices(), requested)
    except ValueError as error:
        sys.exit(str(error))
    slug = microphone_slug(device["name"])
    trained_on = bundle.metadata["microphone"]
    if is_bluetooth(device["name"]):
        print("WARNING: Bluetooth microphones are narrow-band and laggy: poor for keystrokes.")
    if slug != trained_on:
        print(f"WARNING: the model was trained on '{trained_on}' but you are listening on '{device['name']}'. "
              "Expect much worse results.")
    return device


def run_listen(arguments) -> None:
    import sounddevice
    from rich.console import Console
    from rich.live import Live

    if not arguments.model.exists():
        sys.exit(f"No model at {arguments.model}. Run 'typing-by-ear fit' first.")
    bundle = load_bundle(arguments.model)
    device = _choose_device(arguments.device, bundle)
    print("Loading word frequencies (listen does not use GPT-2) ...")
    transcriber = StreamingTranscriber(bundle, english_model())
    teacher = _Teacher() if arguments.teacher else None

    chunks: queue.Queue = queue.Queue()
    stream_clock_pairs: list[list[float]] = []
    received = [0]

    def on_audio(input_frames, frame_count, time_info, status):
        stream_clock_pairs.append([received[0], time_info.inputBufferAdcTime or time_info.currentTime])
        received[0] += frame_count
        chunks.put(input_frames[:, 0].copy())

    try:
        stream = sounddevice.InputStream(samplerate=SAMPLE_RATE_HZ, channels=1, dtype="int16",
                                         device=device["index"], callback=on_audio)
        stream.start()
    except sounddevice.PortAudioError as error:
        sys.exit(f"Could not open '{device['name']}': {error}\nCheck System Settings -> Privacy & Security -> "
                 "Microphone for this terminal, then restart the terminal.")

    header = f"typing-by-ear · listening on {device['name']} · " + (
        "KEY LOGGER ON (system-wide): type only prompts or harmless sentences" if teacher
        else "no key logger running")
    recording: list[np.ndarray] = []
    silent_samples = 0
    started = time.monotonic()
    console = Console()
    try:
        if teacher:
            teacher.start(stream)
        with Live(render(transcriber, header, None), console=console, screen=True, auto_refresh=False) as live:
            while True:
                chunk = chunks.get(timeout=5)
                silent_samples = silent_samples + len(chunk) if not np.any(chunk) else 0
                if silent_samples > 3 * SAMPLE_RATE_HZ:
                    raise PermissionError
                if teacher:
                    recording.append(chunk)
                transcriber.feed(chunk.astype(np.float32) / 32768.0)
                while not chunks.empty():  # catch up before redrawing
                    chunk = chunks.get()
                    if teacher:
                        recording.append(chunk)
                    transcriber.feed(chunk.astype(np.float32) / 32768.0)
                live.update(render(transcriber, header, teacher.status(transcriber) if teacher else None),
                            refresh=True)
    except KeyboardInterrupt:
        pass
    except PermissionError:
        print("Only silence is arriving: allow Microphone access for this terminal "
              "(System Settings -> Privacy & Security), then restart it.")
    except queue.Empty:
        print("The microphone stopped sending audio.")
    finally:
        stream.stop()
        stream.close()
        if teacher:
            teacher.stop()

    words = transcriber.finish()
    text = "\n".join(transcriber.text_lines())
    raw = "\n".join(line for line in transcriber.raw_lines if line)
    report = f"{text}\n\nraw presses (? = unsure):\n{raw}\n"
    print(f"\nHeard over {time.monotonic() - started:.0f} s:\n{report}")
    if arguments.transcript:
        arguments.transcript.write_text(report, encoding="utf-8")
        print(f"Transcript saved to {arguments.transcript}")
    if teacher:
        teacher.report(words)
        if recording:
            directory = teacher.save(arguments.sessions_directory, np.concatenate(recording), device,
                                     stream_clock_pairs)
            (directory / "heard.txt").write_text(report, encoding="utf-8")
            print(f"Saved this session to {directory}.\n"
                  f"First, while the model has not seen it:  typing-by-ear diagnose {directory.name}\n"
                  "Then retrain with:                       typing-by-ear fit")


class _Teacher:
    """Opt-in key logger alongside listening, for live accuracy and new training data."""

    def __init__(self):
        self.events: list[dict] = []
        self._held: set[str] = set()
        self._listener = None

    def start(self, stream) -> None:
        from pynput import keyboard

        from .keys import normalize_key_name

        def record(kind: str, key) -> None:
            name = normalize_key_name(key)
            if kind == "down":
                if name in self._held:
                    return
                self._held.add(name)
            else:
                self._held.discard(name)
            self.events.append({"kind": kind, "key": name, "time": stream.time})

        self._listener = keyboard.Listener(on_press=lambda key: record("down", key),
                                           on_release=lambda key: record("up", key))
        self._listener.start()

    def stop(self) -> None:
        if self._listener:
            self._listener.stop()

    def typed_keys(self) -> list[str]:
        return [event["key"] for event in self.events if event["kind"] == "down" and event["key"] in LABEL_TO_INDEX]

    def status(self, transcriber: StreamingTranscriber) -> str:
        from .decode import true_words

        typed = self.typed_keys()
        recent_typed = "".join(" " if key in (SPACE_LABEL, ENTER_LABEL) else key
                               for key in typed[-60:] if key != "backspace")
        words = transcriber.decoder.words()
        accuracy = edit_accuracy(true_words(typed)[-12:], words[-12:])
        return (f"KEY LOG ON · typed {len(typed)} keys, heard {len(transcriber.press_samples)} presses · "
                f"recent character accuracy {accuracy:.0%}\ntyped: {recent_typed}")

    def report(self, words: list[str]) -> None:
        from .decode import error_rates, true_words

        truth = true_words(self.typed_keys())
        if truth:
            word, character = error_rates(truth, words)
            print(f"Against the key log: word error {word:.1%}, character error {character:.1%} "
                  f"({len(truth)} words)")

    def save(self, root, samples: np.ndarray, device: dict, clock_pairs: list[list[float]]):
        name = datetime.datetime.now().strftime("session-%Y%m%d-%H%M%S-teacher")
        directory = root / name
        directory.mkdir(parents=True, exist_ok=False)
        slug = microphone_slug(device["name"])
        write_wav(directory / f"audio-{slug}.wav", samples, SAMPLE_RATE_HZ)
        events = [{"kind": event["kind"], "key": event["key"], "stream_times_sec": {slug: event["time"]}}
                  for event in self.events]
        write_session_files(directory, events, {
            "format_version": FORMAT_VERSION, "sample_rate_hz": SAMPLE_RATE_HZ, "prompts": [],
            "keyboard": "MacBook built-in", "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "microphones": [{"slug": slug, "device_name": device["name"], "audio_file": f"audio-{slug}.wav",
                             "sample_rate_hz": SAMPLE_RATE_HZ, "clock_pairs": clock_pairs[::10],
                             "event_clock": slug, "is_bluetooth": is_bluetooth(device["name"])}],
        })
        return directory
