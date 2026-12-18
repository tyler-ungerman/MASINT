"""Record several microphones at once while logging key presses, giving self-labelled keystrokes.

Each microphone runs on its own audio clock. Every key event is stamped on every stream's clock,
so each mic can be aligned independently. macOS will ask for Microphone and Input Monitoring access.

If opening several independent input streams is unreliable on your Mac, make an Aggregate Device
in Audio MIDI Setup (combining the mics you want) and record that single device instead.
"""

import datetime
import queue
import threading
import wave
from pathlib import Path

from .keys import normalize_key_name
from .prompts import prompts_for_session, used_prompts
from .session_io import FORMAT_VERSION, microphone_slug, write_session_files

DEFAULT_SAMPLE_RATE_HZ = 48_000
CLOCK_PAIR_EVERY_N_CALLBACKS = 10
BUILT_IN_MIC_HINTS = ("macbook", "built-in")
BLUETOOTH_HINTS = ("airpods", "bluetooth", "beats", "headset", "buds")


def list_input_devices() -> list[dict]:
    import sounddevice

    return [{"index": index, "name": device["name"]} for index, device in enumerate(sounddevice.query_devices())
            if device["max_input_channels"] > 0]


def resolve_device(input_devices: list[dict], requested: str | int | None) -> dict:
    """Find the requested device, else the built-in mic, else the system default (index None)."""
    if requested is not None:
        chosen = next((device for device in input_devices if str(device["index"]) == str(requested)
                       or str(requested).lower() in device["name"].lower()), None)
        if chosen is None:
            raise ValueError(f"No input device matches {requested!r}. Run 'typing-by-ear capture --list-devices'.")
        return chosen
    built_in = next((device for device in input_devices
                     if any(hint in device["name"].lower() for hint in BUILT_IN_MIC_HINTS)), None)
    return built_in or {"index": None, "name": "system default input"}


def is_bluetooth(device_name: str) -> bool:
    return any(hint in device_name.lower() for hint in BLUETOOTH_HINTS)


class MicrophoneRecorder:
    """One input stream writing mono int16 to a WAV file, logging (sample index, ADC time) pairs."""

    def __init__(self, device: dict, slug: str, sample_rate_hz: int, wav_path: Path):
        self.device, self.slug, self.sample_rate_hz, self.wav_path = device, slug, sample_rate_hz, wav_path
        self.audio_queue: queue.Queue = queue.Queue()
        self.clock_pairs: list[list[float]] = []
        self.warnings: list[str] = []
        self._frames_recorded = 0
        self._callback_count = 0
        self._stream = None
        self._writer_thread = None

    def _on_audio(self, input_frames, frame_count, time_info, status):
        if status:
            self.warnings.append(str(status))
        if self._callback_count % CLOCK_PAIR_EVERY_N_CALLBACKS == 0:
            self.clock_pairs.append([self._frames_recorded, time_info.inputBufferAdcTime or time_info.currentTime])
        self.audio_queue.put(input_frames[:, 0].copy())
        self._frames_recorded += frame_count
        self._callback_count += 1

    def _write_until_done(self):
        with wave.open(str(self.wav_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self.sample_rate_hz)
            while (chunk := self.audio_queue.get()) is not None:
                wav_file.writeframes(chunk.astype("<i2").tobytes())

    def start(self):
        import sounddevice

        self._stream = sounddevice.InputStream(samplerate=self.sample_rate_hz, channels=1, dtype="int16",
                                               device=self.device["index"], callback=self._on_audio)
        self._writer_thread = threading.Thread(target=self._write_until_done)
        self._writer_thread.start()
        self._stream.start()

    def stream_time(self) -> float:
        return self._stream.time

    def stop(self):
        self._stream.stop()
        self._stream.close()
        self.audio_queue.put(None)
        self._writer_thread.join()

    def duration_sec(self) -> float:
        return self._frames_recorded / self.sample_rate_hz


def run_capture(output_root: Path, session_name: str | None, prompt_count: int, sample_rate_hz: int,
                requested_devices: list[str | int] | None, session_seed: int | None, assume_yes: bool = False) -> Path:
    input_devices = list_input_devices()
    requests = requested_devices if requested_devices else [None]
    chosen_devices, seen_indices = [], set()
    for request in requests:
        device = resolve_device(input_devices, request)
        if device["index"] in seen_indices:
            continue
        seen_indices.add(device["index"])
        chosen_devices.append(device)

    print("Recording from:")
    for device in chosen_devices:
        flag = "  [Bluetooth: ~11 kHz, laggy — poor for keystrokes]" if is_bluetooth(device["name"]) else ""
        print(f"  - {device['name']}{flag}")
    if any(is_bluetooth(device["name"]) for device in chosen_devices) and not assume_yes:
        if input("A Bluetooth mic is included. Continue? [y/N] ").strip().lower() != "y":
            raise SystemExit("Cancelled.")

    session_name = session_name or datetime.datetime.now().strftime("session-%Y%m%d-%H%M%S")
    session_directory = Path(output_root) / session_name
    session_directory.mkdir(parents=True, exist_ok=False)

    slugs, recorders = [], []
    for device in chosen_devices:
        slug = microphone_slug(device["name"])
        while slug in slugs:
            slug += "2"
        slugs.append(slug)
        recorders.append(MicrophoneRecorder(device, slug, sample_rate_hz, session_directory / f"audio-{slug}.wav"))

    from pynput import keyboard

    key_events: list[dict] = []
    keys_held: set[str] = set()

    def record_event(kind: str, key) -> None:
        key_name = normalize_key_name(key)
        if kind == "down":
            if key_name in keys_held:  # ignore auto-repeat
                return
            keys_held.add(key_name)
        else:
            keys_held.discard(key_name)
        key_events.append({"kind": kind, "key": key_name,
                           "stream_times_sec": {recorder.slug: recorder.stream_time() for recorder in recorders}})

    prompts = prompts_for_session(prompt_count, session_seed, exclude=used_prompts(output_root))
    print(f"\nRecording to {session_directory}")
    print("Type each sentence at your normal speed, then press Enter. Ctrl+C stops early.")
    print("Keys are logged system-wide while this runs: stay here and type only the prompts.\n")

    for recorder in recorders:
        recorder.start()
    listener = keyboard.Listener(on_press=lambda key: record_event("down", key),
                                 on_release=lambda key: record_event("up", key))
    completed_prompts: list[str] = []
    try:
        listener.start()
        for prompt_number, prompt in enumerate(prompts, start=1):
            print(f"[{prompt_number}/{len(prompts)}] {prompt}")
            input("> ")
            completed_prompts.append(prompt)
    except KeyboardInterrupt:
        print("\nStopped early; saving what was recorded.")
    finally:
        listener.stop()
        for recorder in recorders:
            recorder.stop()

    microphones = [{
        "slug": recorder.slug,
        "device_name": device["name"],
        "audio_file": recorder.wav_path.name,
        "sample_rate_hz": sample_rate_hz,
        "clock_pairs": recorder.clock_pairs,
        "event_clock": recorder.slug,
        "is_bluetooth": is_bluetooth(device["name"]),
        "stream_warnings": recorder.warnings[:50],
    } for recorder, device in zip(recorders, chosen_devices)]

    write_session_files(session_directory, key_events, {
        "format_version": FORMAT_VERSION,
        "sample_rate_hz": sample_rate_hz,
        "microphones": microphones,
        "prompts": completed_prompts,
        "keyboard": "MacBook built-in",
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
    })
    key_down_count = sum(event["kind"] == "down" for event in key_events)
    duration = recorders[0].duration_sec() if recorders else 0
    print(f"\nSaved {key_down_count} key presses and {duration:.1f} s of audio from {len(recorders)} mic(s).")
    for recorder in recorders:
        if recorder.warnings:
            print(f"  {recorder.slug}: {len(recorder.warnings)} buffer warnings (e.g. {recorder.warnings[0]})")
    return session_directory
