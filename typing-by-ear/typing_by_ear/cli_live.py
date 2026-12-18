"""The audio-only commands: fit, evaluate, listen, replay."""

import json
import sys
from pathlib import Path

from .cli_common import DEFAULT_SESSIONS_DIRECTORY, session_directories

DEFAULT_MODEL_PATH = Path("data/live-macbook.joblib")


def load_sessions(directory: Path, microphone: str):
    from .pipeline import load_labelled
    from .session_io import list_microphones

    loaded = [load_labelled(path, microphone) for path in session_directories(directory)
              if microphone in list_microphones(path)]
    if not loaded:
        sys.exit(f"No sessions with a '{microphone}' microphone in {directory}.")
    return loaded


def command_fit(arguments) -> None:
    from .pipeline import save_bundle, train_bundle

    sessions = [session for session in load_sessions(arguments.sessions_directory, arguments.microphone)
                if session.name not in arguments.exclude]
    bundle = train_bundle(sessions, arguments.microphone)
    save_bundle(bundle, arguments.output)
    print(f"Saved {arguments.output}: {bundle.metadata['keystrokes']} keystrokes from "
          f"{', '.join(bundle.metadata['sessions'])}")


def command_evaluate(arguments) -> None:
    from . import evaluate
    from .lm import english_model

    sessions = load_sessions(arguments.sessions_directory, arguments.microphone)
    names = [session.name for session in sessions]
    held_out_names = arguments.session or names
    unknown = set(held_out_names) - set(names)
    if unknown or len(names) < 2:
        sys.exit(f"Need two or more sessions, and --session from: {', '.join(names)}")
    language_model = english_model()
    results = {}
    for name in held_out_names:
        held_out = sessions[names.index(name)]
        training = [session for session in sessions if session.name != name]
        truth = evaluate.typed_words(held_out)
        keylog, keylog_top1 = evaluate.keylog_readout(training, held_out)
        audio, report, _ = evaluate.audio_readout(training, held_out, arguments.microphone, language_model)
        keylog.decode(language_model)
        result = {"trained_on": [session.name for session in training], "typed": truth, "detector": report,
                  "keylog": {"per_key_top1": keylog_top1, "words": keylog.words,
                             "errors": evaluate.error_rates(truth, keylog.words)},
                  "audio": {"words": audio.words, "errors": evaluate.error_rates(truth, audio.words)}}
        if arguments.rerank:
            result["keylog"]["rerank"] = evaluate.rerank_report(keylog, truth, language_model)
            result["audio"]["rerank"] = evaluate.rerank_report(audio, truth, language_model)
        results[name] = result
        print(f"\nHeld-out '{name}' (trained on {', '.join(result['trained_on'])})")
        print(f"  detector: precision {report['precision']:.1%}, recall {report['recall']:.1%} (+-15 ms); "
              f"{report['detected']} found vs {report['typed']} typed; "
              f"{report['releases_as_presses']} releases taken for presses")
        print(f"  per-key top-1: {keylog_top1:.1%} key-log timing, {report['per_key_top1']:.1%} detected presses")
        for label, key in (("key-log timing", "keylog"), ("audio only    ", "audio")):
            word, character = result[key]["errors"]
            print(f"  {label}: word error {word:.1%}, character error {character:.1%}")
            if arguments.rerank:
                for stage in ("before", "after"):
                    word, character = result[key]["rerank"][stage]
                    print(f"      sentence by sentence, {stage} GPT-2: word {word:.1%}, character {character:.1%}")
    if arguments.output:
        arguments.output.write_text(json.dumps(results, indent=1))


def command_diagnose(arguments) -> None:
    from .diagnose import diagnose
    from .lm import english_model
    from .pipeline import load_bundle, load_labelled

    bundle = load_bundle(arguments.model)
    if arguments.session in bundle.metadata["sessions"]:
        print("WARNING: the model was trained on this session, so these numbers flatter it.")
    directory = arguments.sessions_directory / arguments.session
    print(diagnose(bundle, load_labelled(directory, bundle.metadata["microphone"]), english_model()))


def command_listen(arguments) -> None:
    from .listen import run_listen

    run_listen(arguments)


def command_replay(arguments) -> None:
    from .replay import write_replay

    write_replay(arguments.session, arguments.output, arguments.sessions_directory, arguments.microphone,
                 arguments.audio_seconds)


def add_live_commands(subcommands) -> None:
    fit = subcommands.add_parser("fit", help="train and save the audio-only model that 'listen' loads")
    fit.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    fit.add_argument("--exclude", nargs="*", default=[], help="session names to leave out")
    fit.set_defaults(handler=command_fit)

    evaluation = subcommands.add_parser("evaluate", help="leave-one-session-out numbers, including audio only")
    evaluation.add_argument("--session", nargs="*", help="held-out session(s); default: each in turn")
    evaluation.add_argument("--rerank", action="store_true", help="also report GPT-2 re-ranking")
    evaluation.add_argument("--output", type=Path, help="write transcripts and numbers as JSON")
    evaluation.set_defaults(handler=command_evaluate)

    check = subcommands.add_parser("diagnose", help="where a recorded session goes wrong, by sentence position")
    check.add_argument("session", help="session name")
    check.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    check.add_argument("--sessions-directory", type=Path, default=DEFAULT_SESSIONS_DIRECTORY)
    check.set_defaults(handler=command_diagnose)

    listen = subcommands.add_parser("listen", help="print what the microphone hears you type (no key logger)")
    listen.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    listen.add_argument("--device", default=None, help="input device name or index (default: built-in mic)")
    listen.add_argument("--teacher", action="store_true",
                        help="ALSO log keys system-wide, show live accuracy and save a training session")
    listen.add_argument("--transcript", type=Path, help="write what was heard to this file on exit")
    listen.add_argument("--sessions-directory", type=Path, default=DEFAULT_SESSIONS_DIRECTORY)
    listen.set_defaults(handler=command_listen)

    replay = subcommands.add_parser("replay", help="write a shareable HTML replay of a held-out session")
    replay.add_argument("session", help="session name; the model is trained on all the others")
    replay.add_argument("--output", type=Path, default=Path("data/replay.html"))
    replay.add_argument("--audio-seconds", type=float, default=30.0, help="length of embedded audio (0: none)")
    replay.add_argument("--sessions-directory", type=Path, default=DEFAULT_SESSIONS_DIRECTORY)
    replay.set_defaults(handler=command_replay)

    for parser in (fit, evaluation, replay):
        parser.add_argument("--microphone", default="macbook")
    for parser in (fit, evaluation):
        parser.add_argument("--sessions-directory", type=Path, default=DEFAULT_SESSIONS_DIRECTORY)
