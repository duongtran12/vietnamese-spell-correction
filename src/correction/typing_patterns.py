"""Train-dictionary lookup for repeated keys and unconverted Telex input."""

from __future__ import annotations

from collections import defaultdict
import unicodedata
from typing import Mapping


_SHAPES = {
    "\u0302": {"a": "aa", "e": "ee", "o": "oo"},
    "\u0306": {"a": "aw"},
    "\u031b": {"o": "ow", "u": "uw"},
}
_TONES = {"\u0301": "s", "\u0300": "f", "\u0309": "r", "\u0303": "x", "\u0323": "j"}


def telex_keys(word: str) -> set[str]:
    """Encode a Vietnamese word, allowing the w key after a vowel group."""
    parts: list[str] = []
    tone = ""
    for char in word.casefold():
        if char == "đ":
            parts.append("dd")
            continue
        decomposed = unicodedata.normalize("NFD", char)
        base, marks = decomposed[0], decomposed[1:]
        encoded = base
        for mark in marks:
            if mark in _SHAPES:
                encoded = _SHAPES[mark].get(base, encoded)
            elif mark in _TONES:
                tone = _TONES[mark]
        parts.append(encoded)
    primary = "".join(parts) + tone
    keys = {primary}
    # Telex users can place w after a vowel pair: trời -> trowif/troiwf.
    for index, part in enumerate(parts[:-1]):
        if part.endswith("w") and parts[index + 1] in {
            "a", "e", "i", "o", "u", "y"
        }:
            alternate = parts.copy()
            alternate[index] = part[:-1]
            alternate[index + 1] += "w"
            keys.add("".join(alternate) + tone)
    return keys


def collapse_runs(token: str, *, max_variants: int = 32) -> set[str]:
    """Shorten repeated keystrokes without assuming a target word."""
    runs: list[tuple[str, int]] = []
    for char in token:
        if runs and runs[-1][0] == char:
            runs[-1] = (char, runs[-1][1] + 1)
        else:
            runs.append((char, 1))
    variants = {""}
    for char, count in runs:
        lengths = {count} if count == 1 else {1, 2, count}
        variants = {
            prefix + char * length for prefix in variants for length in lengths
        }
        if len(variants) > max_variants:
            return {token}
    variants.discard(token)
    return variants


class TypingPatternIndex:
    """Index only words observed in training; no hand-written corrections."""

    def __init__(self, frequencies: Mapping[str, int]) -> None:
        self.frequencies = frequencies
        by_key: dict[str, set[str]] = defaultdict(set)
        for word in frequencies:
            if word.isalpha() and not word.isascii():
                for key in telex_keys(word):
                    if key.isascii():
                        by_key[key].add(word)
        self.by_key = by_key

    def lookup(self, token: str, *, top_k: int = 20) -> list[str]:
        folded = token.casefold()
        variants = collapse_runs(folded)
        found = {variant for variant in variants if variant in self.frequencies}
        if folded.isascii() and folded.isalpha():
            for key in {folded, *variants}:
                found.update(self.by_key.get(key, ()))
        found.discard(folded)
        return sorted(found, key=lambda word: (-self.frequencies[word], word))[:top_k]
