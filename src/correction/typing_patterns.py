"""Train-dictionary lookup for repeated keys and unconverted Telex input."""

from __future__ import annotations

from collections import defaultdict
import unicodedata
from typing import Mapping

from src.correction.edit_distance import damerau_levenshtein_distance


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


def diacritic_skeleton(token: str) -> str:
    decomposed = unicodedata.normalize("NFD", token.casefold())
    return "".join(
        char for char in decomposed if not unicodedata.combining(char)
    ).replace("đ", "d")


def has_long_repeat(token: str) -> bool:
    return any(
        token[index] == token[index + 1] == token[index + 2]
        for index in range(len(token) - 2)
    )


def is_adjacent_transposition(source: str, target: str) -> bool:
    """Whether two keystrokes were exchanged, without a substitution."""
    return len(source) == len(target) and any(
        source[:index] + source[index + 1] + source[index]
        + source[index + 2 :] == target
        for index in range(len(source) - 1)
        if source[index] != source[index + 1]
    )


def compatible_telex_prefix(raw: str, word: str) -> bool:
    """A leading dd is a strong signal for the Vietnamese letter đ."""
    return not raw.casefold().startswith("dd") or word.casefold().startswith("đ")


def relocate_trailing_w(key: str) -> set[str]:
    """Accept w typed after a syllable rather than immediately after its vowel."""
    tone = key[-1] if key and key[-1] in _TONES.values() else ""
    stem = key[:-1] if tone else key
    if not stem.endswith("w"):
        return set()
    stem = stem[:-1]
    return {
        stem[: index + 1] + "w" + stem[index + 1 :] + tone
        for index, char in enumerate(stem)
        if char in "aou"
    }


def noisy_telex_variants(token: str) -> set[str]:
    """Collapse repeated keys, discard duplicate tone keys, and move a late w."""
    variants = {token, *collapse_runs(token)}
    for variant in tuple(variants):
        first_vowel = next((i for i, char in enumerate(variant) if char in "aeiouy"), len(variant))
        tones = [(i, char) for i, char in enumerate(variant) if i > first_vowel and char in "sfrxj"]
        if len(tones) > 1:
            stem = "".join(char for i, char in enumerate(variant) if i not in {pos for pos, _ in tones})
            for tone in {char for _, char in tones}:
                simplified = stem + tone
                variants.update({simplified, *collapse_runs(simplified)})
    for variant in tuple(variants):
        for index, char in enumerate(variant):
            if char == "w" and index > 1:
                swapped = variant[: index - 1] + "w" + variant[index - 1] + variant[index + 1 :]
                variants.add(swapped)
    return variants


class TypingPatternIndex:
    """Index only words observed in training; no hand-written corrections."""

    def __init__(self, frequencies: Mapping[str, int]) -> None:
        self.frequencies = frequencies
        by_key: dict[str, set[str]] = defaultdict(set)
        by_skeleton: dict[str, set[str]] = defaultdict(set)
        for word in frequencies:
            if word.isalpha() and not word.isascii():
                by_skeleton[diacritic_skeleton(word)].add(word)
                for key in telex_keys(word):
                    if key.isascii():
                        by_key[key].add(word)
        self.by_key = by_key
        self.by_skeleton = by_skeleton
        self.by_deleted_skeleton: dict[str, set[str]] = defaultdict(set)
        for skeleton, words in by_skeleton.items():
            for index in range(len(skeleton)):
                self.by_deleted_skeleton[
                    skeleton[:index] + skeleton[index + 1 :]
                ].update(words)
        self.keys_by_deletion: dict[str, set[str]] = defaultdict(set)
        for key in by_key:
            for index in range(len(key)):
                self.keys_by_deletion[key[:index] + key[index + 1 :]].add(key)
        self._fuzzy_cache: dict[tuple[str, int, int, bool], list[tuple[str, int]]] = {}

    def lookup_fuzzy(
        self, token: str, *, top_k: int = 20, min_frequency: int = 20,
        aggressive: bool = False,
    ) -> list[tuple[str, int]]:
        """Find train words within one keystroke of a collapsed Telex key."""
        cache_key = (token, top_k, min_frequency, aggressive)
        if cache_key in self._fuzzy_cache:
            return self._fuzzy_cache[cache_key]
        folded = token.casefold()
        variants = noisy_telex_variants(folded) if aggressive else {folded, *collapse_runs(folded)}
        query_keys = {key for variant in variants for key in telex_keys(variant)}
        distances: dict[str, int] = {}
        for query in query_keys:
            nearby = {query, *self.keys_by_deletion.get(query, ())}
            for index in range(len(query)):
                deleted = query[:index] + query[index + 1 :]
                nearby.add(deleted)
                nearby.update(self.keys_by_deletion.get(deleted, ()))
                if index + 1 < len(query):
                    nearby.add(
                        query[:index] + query[index + 1] + query[index]
                        + query[index + 2 :]
                    )
            for key in nearby & self.by_key.keys():
                distance = damerau_levenshtein_distance(query, key)
                if distance > 1:
                    continue
                for word in self.by_key[key]:
                    if self.frequencies[word] < min_frequency or word.casefold() == folded:
                        continue
                    distances[word] = min(distance, distances.get(word, 2))
        result = sorted(
            distances.items(), key=lambda item: (item[1], -self.frequencies[item[0]], item[0])
        )[:top_k]
        self._fuzzy_cache[cache_key] = result
        return result

    def lookup_missing_letter(
        self, token: str, *, top_k: int = 30, min_frequency: int = 20,
    ) -> list[str]:
        """Find accented train words one missing base letter from ASCII input."""
        folded = token.casefold()
        if not folded.isascii() or not folded.isalpha():
            return []
        words = (
            word for word in self.by_deleted_skeleton.get(folded, ())
            if self.frequencies[word] >= min_frequency
            and word.casefold() != folded
            and (token.istitle() or word == word.lower())
        )
        return sorted(words, key=lambda word: (-self.frequencies[word], word))[:top_k]

    def lookup(self, token: str, *, top_k: int = 20) -> list[tuple[str, str]]:
        folded = token.casefold()
        variants = collapse_runs(folded)
        found = {
            variant: "repeat" for variant in variants if variant in self.frequencies
        }
        if folded.isascii() and folded.isalpha():
            keys = {folded, *variants}
            keys.update(
                alternate for key in tuple(keys) for alternate in relocate_trailing_w(key)
            )
            for key in keys:
                for word in self.by_key.get(key, ()):
                    found[word] = "telex"
            if has_long_repeat(folded):
                for variant in variants:
                    for word in self.by_skeleton.get(variant, ()):
                        found.setdefault(word, "skeleton")
        found.pop(folded, None)
        # A directly collapsed word is stronger evidence than a high-frequency
        # word sharing only the accentless skeleton.
        priority = {"repeat": 0, "telex": 1, "skeleton": 2}
        words = sorted(found, key=lambda word: (priority[found[word]], -self.frequencies[word], word))[:top_k]
        return [(word, found[word]) for word in words]
