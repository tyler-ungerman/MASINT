"""Command line: typing-by-ear capture | import-recording | segment | train | demo."""

import argparse
import sys
from pathlib import Path

DEFAULT_SESSIONS_DIRECTORY = Path("data/sessions")
DEFAULT_DATASET_PATH = Path("data/keystrokes.npz")


def print_majority_floor(dataset) -> None:
    from .dataset import majority_class_accuracy, split_indices

    train_indices, test_indices, _ = split_indices(dataset)
    print(f"Floor (always guess the most common key): top-1 {majority_class_accuracy(dataset, train_indices, test_indices):.1%}")


def print_training_result(name: str, result: dict) -> None:
    print(f"{name}: top-1 {result['top1']:.1%}, top-5 {result['top5']:.1%} "
          f"({result['train_count']} train / {result['test_count']} test, {result['split']})")
    for true_key, guessed_key, count in result.get("most_confused", []):
        print(f"  heard '{guessed_key}' for '{true_key}' x{count}")


def command_capture(arguments) -> None:
    from .capture import list_input_devices, run_capture

    if arguments.list_devices:
        for device in list_input_devices():
            print(f"{device['index']:>3}  {device['name']}")
        return
    run_capture(arguments.sessions_directory, arguments.name, arguments.prompts,
                arguments.sample_rate, arguments.device, arguments.seed, assume_yes=arguments.yes)


def command_import(arguments) -> None:
    from .import_recording import import_recording

    alignment = import_recording(arguments.session, arguments.recording,
                                 reference_microphone=arguments.reference, device_name=arguments.name)
    print(f"Imported as microphone '{alignment.microphone_slug}':")
    print(f"  start offset {alignment.start_offset_sec:+.3f} s, drift {alignment.drift_parts_per_million:+.0f} ppm")
    print(f"  alignment correlation {alignment.correlation_peak:.2f}, {alignment.chunk_count} chunks, "
          f"residual {alignment.residual_ms:.1f} ms")
    if alignment.correlation_peak < 0.15:
        print("  WARNING: weak alignment. Check the recording covers the whole session and is audible.")


def command_segment(arguments) -> None:
    from .segment import build_dataset
    from .session_io import list_microphones

    session_directories = sorted(path for path in Path(arguments.sessions_directory).iterdir()
                                 if (path / "session.json").exists())
    if not session_directories:
        sys.exit(f"No sessions found in {arguments.sessions_directory}. Run 'typing-by-ear capture' first.")

    microphones = arguments.microphones
    if not microphones:  # every mic present in any session
        microphones = sorted({mic for directory in session_directories for mic in list_microphones(directory)})
    output_path = Path(arguments.output)
    for microphone in microphones:
        destination = output_path if len(microphones) == 1 else output_path.with_name(f"{output_path.stem}-{microphone}.npz")
        try:
            reports = build_dataset(session_directories, destination, microphone=microphone,
                                   onset_threshold_db=arguments.onset_threshold_db)
        except ValueError as error:
            print(f"[{microphone}] skipped: {error}")
            continue
        print(f"[{microphone}]")
        for report in reports:
            print(f"  {report.session_name}: {report.matched_count}/{report.labelled_key_count} keys matched, "
                  f"click delay {report.delay_ms:+.1f} ms, {report.overlap_count} overlapping")
        print(f"  wrote {destination}")


def _train_one(dataset, test_dataset, model_choice, epochs):
    if model_choice in ("baseline", "both"):
        from .baseline import train_baseline
        print_training_result("MFCC + logistic regression", train_baseline(dataset, test_dataset=test_dataset))
    if model_choice in ("cnn", "both"):
        try:
            from .cnn import train_cnn
            result = train_cnn(dataset, epoch_count=epochs, test_dataset=test_dataset)
        except ImportError:
            sys.exit("The CNN needs PyTorch: pip install -e '.[cnn]'")
        print_training_result(f"CNN on log-mel ({result['device']})", result)


def command_train(arguments) -> None:
    from .dataset import load_dataset

    dataset = load_dataset(arguments.dataset)
    test_dataset = load_dataset(arguments.test_dataset) if arguments.test_dataset else None
    if test_dataset is None:
        print_majority_floor(dataset)
    else:
        print(f"Transfer: train on {arguments.dataset.name}, test on {arguments.test_dataset.name}")
    _train_one(dataset, test_dataset, arguments.model, arguments.epochs)


def command_demo(arguments) -> None:
    """Full pipeline on synthetic sessions: no microphone or permissions needed."""
    from .baseline import train_baseline
    from .dataset import load_dataset
    from .segment import build_dataset
    from .synthetic import write_synthetic_session

    demo_directory = Path(arguments.directory)
    sessions = [write_synthetic_session(demo_directory / f"synthetic-{index}", seed=index) for index in range(2)]
    build_dataset(sessions, demo_directory / "keystrokes.npz")
    print_training_result("Synthetic baseline", train_baseline(load_dataset(demo_directory / "keystrokes.npz")))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="typing-by-ear",
                                     description="Recover keystrokes from typing audio (your own keyboard only).")
    subcommands = parser.add_subparsers(dest="command", required=True)

    capture = subcommands.add_parser("capture", help="record a labelled session from one or more mics")
    capture.add_argument("--sessions-directory", type=Path, default=DEFAULT_SESSIONS_DIRECTORY)
    capture.add_argument("--name", help="session folder name (default: timestamp)")
    capture.add_argument("--prompts", type=int, default=20, help="sentences to type (20 is about 4 minutes)")
    capture.add_argument("--sample-rate", type=int, default=48_000)
    capture.add_argument("--device", action="append", default=None,
                         help="input device name or index; repeat for several mics (default: built-in mic)")
    capture.add_argument("--list-devices", action="store_true", help="show input devices and exit")
    capture.add_argument("--yes", action="store_true", help="skip the Bluetooth-mic confirmation prompt")
    capture.add_argument("--seed", type=int, default=0, help="prompt order")
    capture.set_defaults(handler=command_capture)

    importer = subcommands.add_parser("import-recording", help="align an external recording and add it as a mic")
    importer.add_argument("session", type=Path, help="session directory to add the recording to")
    importer.add_argument("recording", type=Path, help="audio file (e.g. an iPhone Voice Memo)")
    importer.add_argument("--reference", default=None, help="mic slug whose clock to align against (default: first)")
    importer.add_argument("--name", default=None, help="device name for the imported mic (default: file name)")
    importer.set_defaults(handler=command_import)

    segment = subcommands.add_parser("segment", help="cut sessions into labelled keystroke clips, per mic")
    segment.add_argument("--sessions-directory", type=Path, default=DEFAULT_SESSIONS_DIRECTORY)
    segment.add_argument("--output", type=Path, default=DEFAULT_DATASET_PATH)
    segment.add_argument("--microphones", nargs="*", default=None,
                         help="mic slugs to build (default: every mic found; writes <output>-<mic>.npz each)")
    segment.add_argument("--onset-threshold-db", type=float, default=10.0,
                         help="onset sensitivity; lower (e.g. 6) for quiet or distant mics")
    segment.set_defaults(handler=command_segment)

    train = subcommands.add_parser("train", help="train and evaluate classifiers")
    train.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    train.add_argument("--test-dataset", type=Path, default=None,
                       help="evaluate on this dataset instead of a held-out split (cross-mic transfer)")
    train.add_argument("--model", choices=("baseline", "cnn", "both"), default="both")
    train.add_argument("--epochs", type=int, default=60)
    train.set_defaults(handler=command_train)

    demo = subcommands.add_parser("demo", help="run the pipeline on synthetic audio")
    demo.add_argument("--directory", default="data/demo")
    demo.set_defaults(handler=command_demo)

    arguments = parser.parse_args(argv)
    arguments.handler(arguments)


if __name__ == "__main__":
    main()
