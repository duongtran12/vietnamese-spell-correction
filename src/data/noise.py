"""Reproducible synthetic spelling-noise generation at token level."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Sequence

from src.correction.typing_patterns import diacritic_skeleton, telex_keys


VIETNAMESE_LETTERS = "aăâbcdđeêghiklmnoôơpqrstuưvxy"
DIACRITIC_GROUPS = (
    "aàáảãạ",
    "ăằắẳẵặ",
    "âầấẩẫậ",
    "eèéẻẽẹ",
    "êềếểễệ",
    "iìíỉĩị",
    "oòóỏõọ",
    "ôồốổỗộ",
    "ơờớởỡợ",
    "uùúủũụ",
    "ưừứửữự",
    "yỳýỷỹỵ",
)


def _build_diacritic_choices() -> dict[str, str]:
    choices: dict[str, str] = {}
    for group in DIACRITIC_GROUPS:
        for character in group:
            choices[character] = group.replace(character, "")
            choices[character.upper()] = group.upper().replace(character.upper(), "")
    return choices


DIACRITIC_CHOICES = _build_diacritic_choices()
SUPPORTED_OPERATIONS = {
    "delete", "insert", "substitute", "transpose", "diacritic",
    "repeat", "telex", "late_w", "plain_repeat", "plain", "keyboard",
}

KEYBOARD_NEIGHBORS = {
    key: row[max(0, index - 1):index] + row[index + 1:index + 2]
    for row in ("qwertyuiop", "asdfghjkl", "zxcvbnm")
    for index, key in enumerate(row)
}


@dataclass(frozen=True)
class NoiseEvent:
    """Metadata describing one token corruption."""

    token_index: int
    clean_token: str
    noisy_token: str
    operation: str


@dataclass(frozen=True)
class NoisyTokens:
    """A corrupted token sequence and its traceable noise events."""

    tokens: list[str]
    events: list[NoiseEvent]


def _different_letter(current: str, rng: random.Random) -> str:
    alphabet = VIETNAMESE_LETTERS.upper() if current.isupper() else VIETNAMESE_LETTERS
    choices = alphabet.replace(current, "")
    return rng.choice(choices)


def _late_w_key(token: str) -> str | None:
    for key in sorted(telex_keys(token)):
        tone = key[-1] if key and key[-1] in "sfrxj" else ""
        stem = key[:-1] if tone else key
        if "w" in stem and key.isascii():
            return stem.replace("w", "", 1) + "ww" + tone
    return None


def _plain_with_case(token: str) -> str:
    plain = diacritic_skeleton(token)
    if token.isupper():
        return plain.upper()
    if token.istitle():
        return plain.capitalize()
    return plain


def _typing_case(token: str, key: str) -> str:
    if token.isupper():
        return key.upper()
    if token.istitle():
        return key.capitalize()
    return key


def corrupt_token(token: str, operation: str, rng: random.Random) -> str | None:
    """Apply one general typo rule; return None when the rule does not fit."""
    if operation not in SUPPORTED_OPERATIONS:
        raise ValueError(f"unsupported noise operation: {operation}")
    if len(token) < 2 or not token.isalpha():
        return None
    if operation == "repeat":
        index = rng.randrange(len(token))
        return token[: index + 1] + token[index] * rng.randint(2, 5) + token[index + 1 :]
    if operation == "telex":
        keys = sorted(key for key in telex_keys(token) if key.isascii() and key != token.casefold())
        return _typing_case(token, rng.choice(keys)) if keys else None
    if operation == "late_w":
        key = _late_w_key(token)
        return _typing_case(token, key) if key else None
    if operation == "plain_repeat":
        plain = _plain_with_case(token)
        if plain == token or not plain.isascii():
            return None
        return plain + plain[-1] * rng.randint(2, 5)
    if operation == "plain":
        plain = _plain_with_case(token)
        return plain if plain != token else None
    if operation == "keyboard":
        positions = [
            index for index, char in enumerate(token)
            if char.casefold() in KEYBOARD_NEIGHBORS
        ]
        if not positions:
            return None
        index = rng.choice(positions)
        replacement = rng.choice(KEYBOARD_NEIGHBORS[token[index].casefold()])
        if token[index].isupper():
            replacement = replacement.upper()
        return token[:index] + replacement + token[index + 1:]
    if operation == "transpose" and not any(
        token[index] != token[index + 1] for index in range(len(token) - 1)
    ):
        return None
    if operation == "diacritic" and not any(
        character in DIACRITIC_CHOICES for character in token
    ):
        return None
    return _apply_operation(token, operation, rng)


def _apply_operation(token: str, operation: str, rng: random.Random) -> str:
    if operation == "delete":
        index = rng.randrange(len(token))
        return token[:index] + token[index + 1 :]

    if operation == "insert":
        index = rng.randrange(len(token) + 1)
        character = rng.choice(VIETNAMESE_LETTERS)
        return token[:index] + character + token[index:]

    if operation == "substitute":
        index = rng.randrange(len(token))
        character = _different_letter(token[index], rng)
        return token[:index] + character + token[index + 1 :]

    if operation == "transpose":
        candidates = [
            index for index in range(len(token) - 1) if token[index] != token[index + 1]
        ]
        if not candidates:
            raise ValueError("transpose requires two different adjacent characters")
        index = rng.choice(candidates)
        return (
            token[:index]
            + token[index + 1]
            + token[index]
            + token[index + 2 :]
        )

    if operation == "diacritic":
        candidates = [
            index for index, character in enumerate(token) if character in DIACRITIC_CHOICES
        ]
        if not candidates:
            raise ValueError("diacritic noise requires a Vietnamese vowel")
        index = rng.choice(candidates)
        replacement = rng.choice(DIACRITIC_CHOICES[token[index]])
        return token[:index] + replacement + token[index + 1 :]

    raise ValueError(f"unsupported noise operation: {operation}")


def _compatible_operations(token: str, operations: Sequence[str]) -> list[str]:
    compatible = list(operations)
    if not any(
        token[index] != token[index + 1] for index in range(len(token) - 1)
    ):
        compatible = [operation for operation in compatible if operation != "transpose"]
    if not any(character in DIACRITIC_CHOICES for character in token):
        compatible = [operation for operation in compatible if operation != "diacritic"]
    if "telex" in compatible and not any(
        key.isascii() and key != token.casefold() for key in telex_keys(token)
    ):
        compatible = [operation for operation in compatible if operation != "telex"]
    if "late_w" in compatible and _late_w_key(token) is None:
        compatible = [operation for operation in compatible if operation != "late_w"]
    if "plain_repeat" in compatible and diacritic_skeleton(token) == token.casefold():
        compatible = [operation for operation in compatible if operation != "plain_repeat"]
    if "plain" in compatible and diacritic_skeleton(token) == token.casefold():
        compatible = [operation for operation in compatible if operation != "plain"]
    if "keyboard" in compatible and not any(
        char.casefold() in KEYBOARD_NEIGHBORS for char in token
    ):
        compatible = [operation for operation in compatible if operation != "keyboard"]
    return compatible


def generate_noisy_tokens(
    tokens: Sequence[str],
    *,
    seed: int,
    sentence_error_probability: float = 0.6,
    max_errors: int = 1,
    operations: Sequence[str] = (
        "delete",
        "insert",
        "substitute",
        "transpose",
        "diacritic",
    ),
) -> NoisyTokens:
    """Corrupt eligible word tokens and retain full error metadata."""

    if not 0.0 <= sentence_error_probability <= 1.0:
        raise ValueError("sentence_error_probability must be between 0 and 1")
    if max_errors < 0:
        raise ValueError("max_errors must be non-negative")
    if not operations:
        raise ValueError("at least one noise operation is required")
    unsupported = set(operations) - SUPPORTED_OPERATIONS
    if unsupported:
        raise ValueError(f"unsupported noise operations: {sorted(unsupported)}")

    noisy_tokens = list(tokens)
    rng = random.Random(seed)
    operations_by_index = {
        index: _compatible_operations(token, operations)
        for index, token in enumerate(tokens)
        if len(token) >= 2 and all(character.isalpha() for character in token)
    }
    eligible = [index for index, choices in operations_by_index.items() if choices]
    if not eligible or max_errors == 0 or rng.random() >= sentence_error_probability:
        return NoisyTokens(noisy_tokens, [])

    error_count = min(max_errors, len(eligible))
    if error_count > 1:
        error_count = rng.randint(1, error_count)
    selected_indices = sorted(rng.sample(eligible, error_count))
    events: list[NoiseEvent] = []
    for token_index in selected_indices:
        clean_token = tokens[token_index]
        operation = rng.choice(operations_by_index[token_index])
        noisy_token = corrupt_token(clean_token, operation, rng)
        if noisy_token is None:
            continue
        noisy_tokens[token_index] = noisy_token
        events.append(
            NoiseEvent(token_index, clean_token, noisy_token, operation)
        )

    return NoisyTokens(noisy_tokens, events)

