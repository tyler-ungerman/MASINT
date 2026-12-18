"""Key naming and the label set the classifier learns."""

import string

SPACE_LABEL = "space"
BACKSPACE_LABEL = "backspace"
ENTER_LABEL = "enter"
# 26 letters, 10 digits and space (the published benchmark set plus word boundaries), then the two
# editing keys real typing needs: corrections and line ends. Appended, so older indices are unchanged.
LABEL_SET: tuple[str, ...] = (tuple(string.ascii_lowercase) + tuple(string.digits)
                              + (SPACE_LABEL, BACKSPACE_LABEL, ENTER_LABEL))
LABEL_TO_INDEX: dict[str, int] = {label: index for index, label in enumerate(LABEL_SET)}


def normalize_key_name(key: object) -> str:
    """Turn a pynput key (or a plain string) into a stable lowercase name such as 'a', '7' or 'space'."""
    character = getattr(key, "char", None)
    if isinstance(character, str) and character:
        return character.lower()
    if isinstance(key, str):
        return SPACE_LABEL if key == " " else key.lower()
    name = getattr(key, "name", None)
    if isinstance(name, str) and name:
        return name.lower()
    return str(key).removeprefix("Key.").lower()


def text_to_labels(text: str) -> list[str]:
    """Labels a person produces when typing `text` (characters outside LABEL_SET are skipped)."""
    labels = []
    for character in text.lower():
        label = SPACE_LABEL if character == " " else character
        if label in LABEL_TO_INDEX:
            labels.append(label)
    return labels
