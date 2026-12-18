"""Prompt sentences for capture sessions.

You only ever type these, so the key log never holds passwords or private messages.
Together they cover every letter and digit several times.
"""

PROMPT_SENTENCES: tuple[str, ...] = (
    "the quick brown fox jumps over the lazy dog",
    "pack my box with five dozen liquor jugs",
    "sphinx of black quartz judge my vow",
    "how vexingly quick daft zebras jump",
    "the five boxing wizards jump quickly",
    "jackdaws love my big sphinx of quartz",
    "bright vixens jump dozy fowl quack",
    "waltz bad nymph for quick jigs vex",
    "glib jocks quiz nymph to vex dwarf",
    "quick zephyrs blow vexing daft jim",
    "1234567890 0987654321 1357924680",
    "call 555 0199 at 8 then 42 at 3",
    "room 101 opens at 7 and closes at 9",
    "the code 2468 unlocks gate 13579",
    "my zip is 90210 and his is 10001",
    "train 6 leaves platform 4 at 11 50",
    "a mix of 7 quiet zebras and 3 jumpy foxes",
    "vex 9 judges with 5 quirky waltz moves",
    "keep typing at your normal speed and rhythm",
    "every key sounds a little different from the rest",
)


def prompts_for_session(prompt_count: int, session_seed: int) -> list[str]:
    """A shuffled selection of prompts; different seeds give different orders."""
    import random

    shuffled = list(PROMPT_SENTENCES)
    random.Random(session_seed).shuffle(shuffled)
    repeats = -(-prompt_count // len(shuffled))  # ceiling division
    return (shuffled * repeats)[:prompt_count]
