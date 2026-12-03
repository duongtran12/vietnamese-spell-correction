"""Offline end-to-end Vietnamese spelling correction pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
import unicodedata

import torch

from src.correction.candidates import Candidate, CandidateGenerator
from src.correction.ranker import CandidateRanker, RankedCandidate
from src.correction.typing_patterns import (
    compatible_telex_prefix,
    has_long_repeat,
    is_adjacent_transposition,
    telex_keys,
)
from src.data.normalize import TokenSpan, normalize_text, tokenize_with_spans
from src.models.bilstm_detector import BiLSTMDetector, BiLSTMDetectorConfig
from src.models.trigram_lm import TrigramLanguageModel


@dataclass(frozen=True)
class TokenDecision:
    token_index: int
    original_token: str
    detector_confidence: float
    suggestions: tuple[RankedCandidate, ...]
    applied_token: str
    rank_margin: float | None
    changed: bool

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["suggestions"] = [suggestion.to_dict() for suggestion in self.suggestions]
        return data


@dataclass(frozen=True)
class CorrectionResult:
    original_tokens: tuple[str, ...]
    corrected_tokens: tuple[str, ...]
    decisions: tuple[TokenDecision, ...]
    original_text: str | None = None
    corrected_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_text": self.original_text,
            "corrected_text": self.corrected_text,
            "original_tokens": list(self.original_tokens),
            "corrected_tokens": list(self.corrected_tokens),
            "decisions": [decision.to_dict() for decision in self.decisions],
        }


class SpellingCorrectionPipeline:
    """Run detector, candidate generation, and context ranking offline."""

    def __init__(
        self,
        detector: BiLSTMDetector,
        detector_vocabulary: Mapping[str, int],
        candidate_generator: CandidateGenerator,
        ranker: CandidateRanker,
        *,
        detector_threshold: float = 0.5,
        minimum_rank_margin: float = 0.0,
        diacritic_rank_margin: float = 0.5,
        title_case_diacritic_rank_margin: float = 0.5,
        keep_original_bonus: float = 0.75,
        rare_token_recheck_confidence: float | None = None,
        rare_token_max_frequency: int = 10,
        rare_token_rank_margin: float = 2.0,
        rare_candidate_min_frequency: int = 20,
        typing_recheck_rank_margin: float = 1.8,
        known_word_context_margin: float | None = None,
        fuzzy_typing_context_margin: float | None = None,
        enable_telex_shape_recheck: bool = False,
        candidate_pool_size: int = 5,
        top_k_suggestions: int = 3,
        device: torch.device | None = None,
    ) -> None:
        if not 0.0 <= detector_threshold <= 1.0:
            raise ValueError("detector_threshold must be between 0 and 1")
        if minimum_rank_margin < 0:
            raise ValueError("minimum_rank_margin must be non-negative")
        if diacritic_rank_margin < 0:
            raise ValueError("diacritic rank margin must be non-negative")
        if title_case_diacritic_rank_margin < 0:
            raise ValueError("title-case diacritic rank margin must be non-negative")
        if keep_original_bonus < 0:
            raise ValueError("keep_original_bonus must be non-negative")
        if rare_token_recheck_confidence is not None and not 0.0 <= rare_token_recheck_confidence <= 1.0:
            raise ValueError("rare token confidence must be between 0 and 1")
        if rare_token_max_frequency < 0 or rare_candidate_min_frequency < 1:
            raise ValueError("rare token frequency bounds must be valid")
        if rare_token_rank_margin < 0 or typing_recheck_rank_margin < 0:
            raise ValueError("rare token rank margin must be non-negative")
        if known_word_context_margin is not None and known_word_context_margin < 0:
            raise ValueError("known word context margin must be non-negative")
        if fuzzy_typing_context_margin is not None and fuzzy_typing_context_margin < 0:
            raise ValueError("fuzzy typing context margin must be non-negative")
        if candidate_pool_size < 1 or top_k_suggestions < 1:
            raise ValueError("candidate and suggestion sizes must be positive")
        if top_k_suggestions > candidate_pool_size:
            raise ValueError("top_k_suggestions cannot exceed candidate_pool_size")
        if "<UNK>" not in detector_vocabulary:
            raise ValueError("detector vocabulary must contain <UNK>")

        self.detector = detector
        self.detector_vocabulary = dict(detector_vocabulary)
        self.candidate_generator = candidate_generator
        self.ranker = ranker
        self.detector_threshold = detector_threshold
        self.minimum_rank_margin = minimum_rank_margin
        self.diacritic_rank_margin = diacritic_rank_margin
        self.title_case_diacritic_rank_margin = title_case_diacritic_rank_margin
        self.keep_original_bonus = keep_original_bonus
        self.rare_token_recheck_confidence = rare_token_recheck_confidence
        self.rare_token_max_frequency = rare_token_max_frequency
        self.rare_token_rank_margin = rare_token_rank_margin
        self.rare_candidate_min_frequency = rare_candidate_min_frequency
        self.typing_recheck_rank_margin = typing_recheck_rank_margin
        self.known_word_context_margin = known_word_context_margin
        self.fuzzy_typing_context_margin = fuzzy_typing_context_margin
        self.enable_telex_shape_recheck = enable_telex_shape_recheck
        self.diacritic_variants: dict[str, set[str]] = {}
        if known_word_context_margin is not None:
            for word, frequency in candidate_generator.frequencies.items():
                if frequency >= rare_candidate_min_frequency and len(word) >= 4:
                    self.diacritic_variants.setdefault(_diacritic_skeleton(word), set()).add(word)
        self.candidate_pool_size = candidate_pool_size
        self.top_k_suggestions = top_k_suggestions
        self.device = device or torch.device("cpu")
        self.detector.to(self.device)
        self.detector.eval()

    @torch.no_grad()
    def detector_probabilities(self, tokens: Sequence[str]) -> list[float]:
        if not tokens:
            return []
        unknown_id = self.detector_vocabulary["<UNK>"]
        token_ids = torch.tensor(
            [[self.detector_vocabulary.get(token, unknown_id) for token in tokens]],
            dtype=torch.long,
            device=self.device,
        )
        lengths = torch.tensor([len(tokens)], dtype=torch.long)
        logits = self.detector(token_ids, lengths)
        return torch.softmax(logits, dim=-1)[0, :, 1].cpu().tolist()

    def correct_tokens(self, tokens: Sequence[str]) -> CorrectionResult:
        original_tokens = tuple(tokens)
        corrected_tokens = list(tokens)
        probabilities = self.detector_probabilities(original_tokens)
        decisions: list[TokenDecision] = []

        for token_index, confidence in enumerate(probabilities):
            original_token = original_tokens[token_index]
            original_frequency = self.candidate_generator.frequencies.get(
                original_token,
                self.candidate_generator.frequencies.get(original_token.casefold(), 0),
            )
            rare_recheck = (
                self.rare_token_recheck_confidence is not None
                and confidence >= self.rare_token_recheck_confidence
                and confidence < self.detector_threshold
                and original_token.isalpha()
                and original_frequency <= self.rare_token_max_frequency
            )
            if confidence < self.detector_threshold and not rare_recheck:
                continue
            candidates = self._candidate_pool(original_token)
            typing_index = self.candidate_generator.typing_index
            if (
                typing_index is not None
                and confidence >= self.detector_threshold
                and 2 <= len(original_token) <= 6
            ):
                existing = {candidate.token for candidate in candidates}
                for word in typing_index.lookup_missing_letter(original_token):
                    if word in existing:
                        continue
                    frequency = self.candidate_generator.frequencies[word]
                    candidates.append(Candidate(
                        token=word, distance=1, frequency=frequency,
                        edit_score=-1 / max(len(original_token), len(word)),
                        frequency_score=math.log1p(frequency),
                        typing_bonus=0.75, typing_kind="missing_letter",
                    ))
            ranked_candidates = self.ranker.rank(
                corrected_tokens,
                token_index,
                candidates,
                top_k=len(candidates),
            )
            suggestions = self._display_suggestions(
                original_token,
                ranked_candidates,
            )

            rank_margin: float | None = None
            applied_token = original_token
            if suggestions:
                if len(suggestions) > 1:
                    rank_margin = suggestions[0].total_score - suggestions[1].total_score
                required_margin = self.minimum_rank_margin
                is_diacritic_only = (
                    suggestions[0].token != original_token
                    and _diacritic_skeleton(suggestions[0].token)
                    == _diacritic_skeleton(original_token)
                )
                original_is_known = (
                    original_token in self.candidate_generator.frequencies
                    or original_token.casefold()
                    in self.candidate_generator.frequencies
                )
                if is_diacritic_only and not original_is_known:
                    required_margin = min(
                        required_margin,
                        self.diacritic_rank_margin,
                    )
                if (
                    original_token.istitle()
                    and is_diacritic_only
                    and not original_is_known
                ):
                    required_margin = min(
                        required_margin,
                        self.title_case_diacritic_rank_margin,
                    )
                if rare_recheck:
                    required_margin = max(required_margin, self.rare_token_rank_margin)
                    if (
                        suggestions[0].typing_bonus > 0
                        and not original_is_known
                        and suggestions[0].frequency >= self.rare_candidate_min_frequency
                    ):
                        required_margin = min(required_margin, self.typing_recheck_rank_margin)
                if suggestions[0].typing_kind == "missing_letter":
                    required_margin = max(required_margin, 2.0)
                has_sufficient_margin = (
                    rank_margin is None or rank_margin >= required_margin
                )
                if rare_recheck:
                    has_sufficient_margin = (
                        rank_margin is not None and rank_margin >= required_margin
                    )
                    if (
                        suggestions[0].typing_kind == "telex"
                        and not original_is_known
                        and suggestions[0].frequency >= self.rare_candidate_min_frequency
                    ):
                        original_rank = next(
                            (item for item in ranked_candidates if item.token == original_token),
                            None,
                        )
                        has_sufficient_margin = (
                            original_rank is not None
                            and suggestions[0].total_score - original_rank.total_score
                            >= self.typing_recheck_rank_margin
                            and (rank_margin is None or rank_margin >= 0.3)
                        )
                candidate_is_common_enough = (
                    not rare_recheck
                    or suggestions[0].frequency >= self.rare_candidate_min_frequency
                )
                skeleton_is_decisive = (
                    suggestions[0].typing_kind == "skeleton"
                    and confidence >= self.detector_threshold
                    and rank_margin is not None
                    and rank_margin >= 3.3
                    and suggestions[0].frequency >= self.rare_candidate_min_frequency
                )
                if (
                    has_sufficient_margin
                    and candidate_is_common_enough
                    and (suggestions[0].typing_kind != "skeleton" or skeleton_is_decisive)
                ):
                    applied_token = suggestions[0].token
                    corrected_tokens[token_index] = applied_token

            if rare_recheck and applied_token == original_token:
                continue

            decisions.append(
                TokenDecision(
                    token_index=token_index,
                    original_token=original_token,
                    detector_confidence=float(confidence),
                    suggestions=tuple(suggestions),
                    applied_token=applied_token,
                    rank_margin=rank_margin,
                    changed=applied_token != original_token,
                )
            )

        # A missing tone after a long key repeat is ambiguous. Revisit it only
        # after a nearby word has been corrected, so the trigram sees that word.
        if self.candidate_generator.typing_index is not None:
            for token_index, confidence in enumerate(probabilities):
                original_token = original_tokens[token_index]
                if (
                    corrected_tokens[token_index] != original_token
                    or not has_long_repeat(original_token)
                    or not original_token.isalpha()
                    or original_token.casefold() in self.candidate_generator.frequencies
                    or confidence < (self.rare_token_recheck_confidence or self.detector_threshold)
                    or not any(
                        corrected_tokens[neighbor] != original_tokens[neighbor]
                        for neighbor in range(
                            max(0, token_index - 2),
                            min(len(original_tokens), token_index + 3),
                        )
                        if neighbor != token_index
                    )
                ):
                    continue
                candidates = self._candidate_pool(original_token)
                ranked = self.ranker.rank(
                    corrected_tokens, token_index, candidates, top_k=len(candidates)
                )
                suggestions = self._display_suggestions(original_token, ranked)
                if len(suggestions) < 2:
                    continue
                best = suggestions[0]
                margin = best.total_score - suggestions[1].total_score
                if (
                    best.typing_kind != "skeleton"
                    or best.frequency < self.rare_candidate_min_frequency
                    or margin < 0.3
                ):
                    continue
                corrected_tokens[token_index] = best.token
                revised = TokenDecision(
                    token_index=token_index,
                    original_token=original_token,
                    detector_confidence=float(confidence),
                    suggestions=tuple(suggestions),
                    applied_token=best.token,
                    rank_margin=margin,
                    changed=True,
                )
                decisions = [
                    decision for decision in decisions
                    if decision.token_index != token_index
                ]
                decisions.append(revised)
        # The detector often misses a valid word carrying the wrong tone.
        # Recheck only tone variants with strong sentence-level evidence.
        if self.known_word_context_margin is not None:
            for token_index, (original_token, confidence) in enumerate(zip(original_tokens, probabilities)):
                if (
                    corrected_tokens[token_index] != original_token
                    or confidence >= self.detector_threshold
                    or len(original_token) < 4
                    or not original_token.isalpha()
                    or original_token.istitle()
                    or self.candidate_generator.frequencies.get(original_token, 0) < self.rare_candidate_min_frequency
                    or len(self.diacritic_variants.get(_diacritic_skeleton(original_token), ())) < 2
                ):
                    continue
                # Construct only tone variants. The dictionary generator gives
                # a known original word edit_score=0, so preserve that scale.
                original_frequency = self.candidate_generator.frequencies[original_token]
                candidates = [Candidate(
                    token=original_token,
                    distance=0,
                    frequency=original_frequency,
                    edit_score=0.0,
                    frequency_score=math.log1p(original_frequency),
                )]
                for variant in self.diacritic_variants[_diacritic_skeleton(original_token)]:
                    if variant == original_token:
                        continue
                    distance = self.candidate_generator.distance_function(original_token, variant)
                    if distance > self.candidate_generator.max_distance_for(original_token):
                        continue
                    frequency = self.candidate_generator.frequencies[variant]
                    candidates.append(Candidate(
                        token=variant,
                        distance=distance,
                        frequency=frequency,
                        edit_score=-distance / max(len(original_token), len(variant)),
                        frequency_score=math.log1p(frequency),
                    ))
                ranked = self.ranker.rank(corrected_tokens, token_index, candidates, top_k=len(candidates))
                if not ranked or ranked[0].token == original_token:
                    continue
                best = ranked[0]
                original = next((candidate for candidate in ranked if candidate.token == original_token), None)
                if original is None or best.frequency < self.rare_candidate_min_frequency:
                    continue
                advantage = best.total_score - original.total_score
                if (
                    advantage < self.known_word_context_margin
                    or best.context_log_probability - original.context_log_probability
                    < self.known_word_context_margin
                ):
                    continue
                if token_index == 0:
                    continue
                previous = corrected_tokens[token_index - 1]
                bigrams = self.ranker.language_model.bigram_counts
                if (
                    bigrams[(previous, best.token)] < 2
                    or bigrams[(previous, original_token)] > 0
                ):
                    continue
                corrected_tokens[token_index] = best.token
                decisions = [decision for decision in decisions if decision.token_index != token_index]
                decisions.append(TokenDecision(
                    token_index=token_index,
                    original_token=original_token,
                    detector_confidence=float(confidence),
                    suggestions=tuple(self._display_suggestions(original_token, ranked)),
                    applied_token=best.token,
                    rank_margin=advantage,
                    changed=True,
                ))
        # Rescue rare/OOV words whose noisy Telex keystrokes are one edit from
        # a train word, including mixed Unicode input and a transposed key.
        typing_index = self.candidate_generator.typing_index
        if typing_index is not None:
            # A word can be spelled correctly as ASCII yet be missing its
            # Vietnamese accents. The detector often assigns those words a
            # low error probability, so use only decisive train n-gram evidence.
            bigrams = self.ranker.language_model.bigram_counts
            for token_index, (original_token, confidence) in enumerate(zip(original_tokens, probabilities)):
                if (
                    corrected_tokens[token_index] != original_token
                    or confidence >= self.detector_threshold
                    or not 3 <= len(original_token) <= 6
                    or not original_token.isascii()
                    or not original_token.isalpha()
                ):
                    continue
                variants = [
                    word for word in typing_index.by_skeleton.get(original_token.casefold(), ())
                    if self.candidate_generator.frequencies[word] >= self.rare_candidate_min_frequency
                    and word.casefold() != original_token.casefold()
                    and ((original_token.istitle() and word.istitle())
                         or (not original_token.istitle() and word == word.lower()))
                ]
                if not variants:
                    continue
                before = corrected_tokens[token_index - 1] if token_index else "<s>"
                after = corrected_tokens[token_index + 1] if token_index + 1 < len(tokens) else "</s>"
                if bigrams[(before, original_token)] or bigrams[(original_token, after)]:
                    continue
                original_frequency = self.candidate_generator.frequencies.get(
                    original_token, self.candidate_generator.frequencies.get(original_token.casefold(), 0)
                )
                candidates = [Candidate(
                    token=original_token, distance=0, frequency=original_frequency,
                    edit_score=self.keep_original_bonus,
                    frequency_score=math.log1p(original_frequency),
                )]
                for word in variants:
                    frequency = self.candidate_generator.frequencies[word]
                    distance = self.candidate_generator.distance_function(original_token, word)
                    candidates.append(Candidate(
                        token=word, distance=distance, frequency=frequency,
                        edit_score=-distance / max(len(original_token), len(word)),
                        frequency_score=math.log1p(frequency),
                        typing_kind="plain_context",
                    ))
                ranked = self.ranker.rank(corrected_tokens, token_index, candidates, top_k=len(candidates))
                if len(ranked) < 2 or ranked[0].token == original_token:
                    continue
                best = ranked[0]
                original_rank = next(item for item in ranked if item.token == original_token)
                gain = best.total_score - original_rank.total_score
                context_gain = best.context_log_probability - original_rank.context_log_probability
                if (
                    gain < 2.5
                    or context_gain < 2.5
                    or best.total_score - ranked[1].total_score < 0.75
                    or max(bigrams[(before, best.token)], bigrams[(best.token, after)]) < 2
                ):
                    continue
                applied = _restore_case_pattern(original_token, best.token)
                corrected_tokens[token_index] = applied
                decisions = [decision for decision in decisions if decision.token_index != token_index]
                decisions.append(TokenDecision(
                    token_index=token_index,
                    original_token=original_token,
                    detector_confidence=float(confidence),
                    suggestions=tuple(self._display_suggestions(original_token, ranked)),
                    applied_token=applied,
                    rank_margin=gain,
                    changed=True,
                ))
        if typing_index is not None and self.fuzzy_typing_context_margin is not None:
            for token_index, (original_token, confidence) in enumerate(zip(original_tokens, probabilities)):
                original_frequency = self.candidate_generator.frequencies.get(
                    original_token, self.candidate_generator.frequencies.get(original_token.casefold(), 0)
                )
                if (
                    corrected_tokens[token_index] != original_token
                    or not original_token.isalpha()
                    or original_frequency > self.rare_token_max_frequency
                    or (
                        confidence < 0.1
                        and not any(
                            corrected_tokens[neighbor] != original_tokens[neighbor]
                            for neighbor in range(max(0, token_index - 2), min(len(tokens), token_index + 3))
                            if neighbor != token_index
                        )
                    )
                ):
                    continue
                fuzzy = typing_index.lookup_fuzzy(
                    original_token,
                    top_k=self.candidate_pool_size,
                    min_frequency=self.rare_candidate_min_frequency,
                )
                aggressive = (
                    not fuzzy
                    and original_frequency == 0
                    and confidence >= 0.6
                    and len(original_token) >= 7
                )
                if aggressive:
                    fuzzy = typing_index.lookup_fuzzy(
                        original_token,
                        top_k=self.candidate_pool_size,
                        min_frequency=10,
                        aggressive=True,
                    )
                if not fuzzy and original_frequency == 0 and confidence >= 0.25:
                    fuzzy = typing_index.lookup_fuzzy(
                        original_token,
                        top_k=self.candidate_pool_size,
                        min_frequency=10,
                    )
                if not fuzzy:
                    continue
                candidates = [Candidate(original_token, 0, original_frequency, 0.0, math.log1p(original_frequency))]
                for word, key_distance in fuzzy:
                    if (
                        (not original_token.istitle() and word != word.lower())
                        or not compatible_telex_prefix(original_token, word)
                    ):
                        continue
                    frequency = self.candidate_generator.frequencies[word]
                    transposed_key = key_distance == 1 and any(
                        is_adjacent_transposition(original_token.casefold(), key)
                        for key in telex_keys(word)
                    )
                    candidates.append(Candidate(
                        token=word,
                        distance=key_distance,
                        frequency=frequency,
                        edit_score=-key_distance / max(len(original_token), len(word)),
                        frequency_score=math.log1p(frequency),
                        typing_bonus=(
                            (4.0 if aggressive or not original_token.isascii() else 1.0)
                            if key_distance == 0 else 0.4 + (2.0 if transposed_key else 0.0)
                        ),
                        typing_kind="fuzzy_telex",
                    ))
                ranked = self.ranker.rank(corrected_tokens, token_index, candidates, top_k=len(candidates))
                if len(ranked) < 2 or ranked[0].token == original_token:
                    continue
                best = ranked[0]
                original = next(item for item in ranked if item.token == original_token)
                context_gain = best.context_log_probability - original.context_log_probability
                score_gain = best.total_score - original.total_score
                margin = best.total_score - ranked[1].total_score
                before = corrected_tokens[token_index - 1] if token_index else "<s>"
                after = corrected_tokens[token_index + 1] if token_index + 1 < len(tokens) else "</s>"
                bigrams = self.ranker.language_model.bigram_counts
                original_has_context = (
                    bigrams[(before, original_token)] > 0
                    or bigrams[(original_token, after)] > 0
                )
                supported_context = (
                    context_gain >= self.fuzzy_typing_context_margin
                    and score_gain >= self.fuzzy_typing_context_margin
                    and max(bigrams[(before, best.token)], bigrams[(best.token, after)]) >= 2
                )
                exact_noisy_key = (
                    (aggressive or (not original_token.isascii() and confidence >= 0.8))
                    and best.distance == 0
                    and best.frequency >= 10
                    and context_gain >= 0
                    and min(
                        self.candidate_generator.distance_function(source_key, target_key)
                        for source_key in telex_keys(original_token)
                        for target_key in telex_keys(best.token)
                    ) <= 2
                )
                if original_has_context or margin < 0.2 or not (supported_context or exact_noisy_key):
                    continue
                corrected_tokens[token_index] = _restore_case_pattern(original_token, best.token)
                decisions = [decision for decision in decisions if decision.token_index != token_index]
                decisions.append(TokenDecision(
                    token_index=token_index,
                    original_token=original_token,
                    detector_confidence=float(confidence),
                    suggestions=tuple(self._display_suggestions(original_token, ranked)),
                    applied_token=corrected_tokens[token_index],
                    rank_margin=best.total_score - ranked[1].total_score,
                    changed=True,
                ))
        # Revisit a noisy adjacent pair together after other words have been
        # repaired. A frequent train bigram can disambiguate both positions.
        if typing_index is not None:
            language_model = self.ranker.language_model
            for token_index in range(len(original_tokens) - 1):
                left_original = original_tokens[token_index]
                right_original = original_tokens[token_index + 1]
                if (
                    corrected_tokens[token_index] != left_original
                    or corrected_tokens[token_index + 1] == right_original
                    or probabilities[token_index] < self.detector_threshold
                    or probabilities[token_index + 1] < 0.5
                    or not left_original.isalpha()
                    or not right_original.isalpha()
                    or self.candidate_generator.frequencies.get(left_original.casefold(), 0) > 0
                ):
                    continue
                left_options = typing_index.lookup_fuzzy(
                    left_original, top_k=8, min_frequency=self.rare_candidate_min_frequency
                )
                right_options = [
                    candidate.token for candidate in self._candidate_pool(right_original)
                    if candidate.typing_kind in {"telex", "repeat", "skeleton"}
                ]
                if not left_options or not right_options:
                    continue
                baseline = language_model.sentence_log_probability(corrected_tokens)
                pair_scores: list[tuple[float, str, str]] = []
                for left_word, _ in left_options:
                    if left_word != left_word.lower() and not left_original.istitle():
                        continue
                    for right_word in right_options:
                        left = _restore_case_pattern(left_original, left_word)
                        right = _restore_case_pattern(right_original, right_word)
                        if language_model.bigram_counts[(left, right)] < 2:
                            continue
                        trial = corrected_tokens.copy()
                        trial[token_index : token_index + 2] = [left, right]
                        pair_scores.append((language_model.sentence_log_probability(trial) - baseline, left, right))
                if not pair_scores:
                    continue
                pair_scores.sort(reverse=True)
                gain, left, right = pair_scores[0]
                if gain < 2.0 or (len(pair_scores) > 1 and gain - pair_scores[1][0] < 0.5):
                    continue
                corrected_tokens[token_index : token_index + 2] = [left, right]
                for position, applied in ((token_index, left), (token_index + 1, right)):
                    original = original_tokens[position]
                    pool = self._candidate_pool(original)
                    if applied not in {candidate.token for candidate in pool}:
                        frequency = self.candidate_generator.frequencies.get(applied, 0)
                        pool.append(Candidate(
                            token=applied,
                            distance=1,
                            frequency=frequency,
                            edit_score=-1 / max(len(original), len(applied)),
                            frequency_score=math.log1p(frequency),
                            typing_bonus=1.0,
                            typing_kind="fuzzy_telex",
                        ))
                    ranked = self.ranker.rank(
                        corrected_tokens, position, pool, top_k=len(pool)
                    )
                    decisions = [decision for decision in decisions if decision.token_index != position]
                    decisions.append(TokenDecision(
                        token_index=position,
                        original_token=original,
                        detector_confidence=float(probabilities[position]),
                        suggestions=tuple(self._display_suggestions(original, ranked)),
                        applied_token=applied,
                        rank_margin=gain,
                        changed=applied != original,
                    ))
        # Preserve doubled Telex vowels (aa/ee/oo) when a long key run was
        # collapsed. Otherwise both the shaped and plain vowel can look exact.
        if typing_index is not None and self.enable_telex_shape_recheck:
            for token_index, original_token in enumerate(original_tokens):
                current = corrected_tokens[token_index]
                shapes = {shape for shape in ("aa", "ee", "oo") if shape in original_token.casefold()}
                if (
                    current == original_token
                    or probabilities[token_index] < 0.5
                    or not shapes
                    or self.candidate_generator.frequencies.get(original_token.casefold(), 0) > 0
                    or any(all(shape in key for shape in shapes) for key in telex_keys(current))
                ):
                    continue
                distance = self.candidate_generator.distance_function
                current_distance = min(distance(original_token.casefold(), key) for key in telex_keys(current))
                options: list[tuple[int, str]] = []
                for candidate in self._candidate_pool(original_token):
                    if (
                        candidate.typing_kind != "telex"
                        or candidate.frequency < self.rare_candidate_min_frequency
                        or (not original_token.istitle() and candidate.token != candidate.token.lower())
                    ):
                        continue
                    matching_keys = [
                        key for key in telex_keys(candidate.token)
                        if all(shape in key for shape in shapes)
                    ]
                    if matching_keys:
                        options.append((min(distance(original_token.casefold(), key) for key in matching_keys), candidate.token))
                if not options:
                    continue
                options.sort()
                best_distance, best_word = options[0]
                if (
                    best_distance + 1 > current_distance
                    or (len(options) > 1 and options[1][0] == best_distance)
                    or self.ranker.language_model.replacement_log_probability(corrected_tokens, token_index, best_word)
                    - self.ranker.language_model.replacement_log_probability(corrected_tokens, token_index, current) < -3.0
                ):
                    continue
                applied = _restore_case_pattern(original_token, best_word)
                corrected_tokens[token_index] = applied
                ranked = self.ranker.rank(
                    corrected_tokens, token_index, self._candidate_pool(original_token), top_k=self.candidate_pool_size
                )
                decisions = [decision for decision in decisions if decision.token_index != token_index]
                decisions.append(TokenDecision(
                    token_index=token_index,
                    original_token=original_token,
                    detector_confidence=float(probabilities[token_index]),
                    suggestions=tuple(self._display_suggestions(original_token, ranked)),
                    applied_token=applied,
                    rank_margin=float(current_distance - best_distance),
                    changed=True,
                ))
        # After the first pass, nearby errors may have been repaired. Revisit
        # remaining noisy Telex words with that improved context. An exact
        # collapsed key is preferred; one-key alternatives need a clear margin.
        if typing_index is not None and self.enable_telex_shape_recheck:
            for _ in range(2):
                changed_in_pass = False
                for token_index, original_token in enumerate(original_tokens):
                    folded = original_token.casefold()
                    looks_like_noisy_keys = (
                        original_token.isascii()
                        and (
                            has_long_repeat(folded)
                            or "w" in folded
                            or "dd" in folded
                            or any(shape in folded for shape in ("aa", "ee", "oo"))
                            or (folded and folded[-1] in "sfrxj")
                            or any(
                                folded[i : i + 2] == folded[i + 2 : i + 4]
                                for i in range(len(folded) - 3)
                            )
                        )
                    )
                    if (
                        corrected_tokens[token_index] != original_token
                        or probabilities[token_index] < 0.5
                        or not original_token.isalpha()
                        or not looks_like_noisy_keys
                        or self.candidate_generator.frequencies.get(original_token.casefold(), 0) > 0
                    ):
                        continue
                    exact = typing_index.lookup(original_token, top_k=self.candidate_pool_size)
                    fuzzy = typing_index.lookup_fuzzy(
                        original_token, top_k=self.candidate_pool_size,
                        min_frequency=10, aggressive=True,
                    )
                    if not exact and not fuzzy:
                        continue
                    candidates = self._candidate_pool(original_token)
                    seen = {candidate.token for candidate in candidates}
                    for word, key_distance in fuzzy:
                        if (
                            word in seen
                            or (not original_token.istitle() and word != word.lower())
                            or not compatible_telex_prefix(original_token, word)
                        ):
                            continue
                        frequency = self.candidate_generator.frequencies[word]
                        transposed_key = key_distance == 1 and any(
                            is_adjacent_transposition(original_token.casefold(), key)
                            for key in telex_keys(word)
                        )
                        candidates.append(Candidate(
                            token=word, distance=key_distance, frequency=frequency,
                            edit_score=-key_distance / max(len(word), len(original_token)),
                            frequency_score=math.log1p(frequency),
                            typing_bonus=(2.0 if key_distance == 0 else 0.4) + (
                                2.0 if transposed_key else 0.0
                            ) + (
                                2.0 if "w" in original_token.casefold()
                                and any("w" in key for key in telex_keys(word)) else 0.0
                            ),
                            typing_kind="fuzzy_telex",
                        ))
                    ranked = self.ranker.rank(corrected_tokens, token_index, candidates, top_k=len(candidates))
                    if len(ranked) < 2 or ranked[0].token == original_token:
                        continue
                    best = ranked[0]
                    original_rank = next((item for item in ranked if item.token == original_token), None)
                    if original_rank is None:
                        continue
                    margin = best.total_score - ranked[1].total_score
                    raw_has_w = "w" in original_token.casefold()
                    shape_match = (
                        raw_has_w
                        and any("w" in key for key in telex_keys(best.token))
                        and not any("w" in key for key in telex_keys(ranked[1].token))
                        and best.total_score - original_rank.total_score >= 0.5
                    )
                    before = corrected_tokens[token_index - 1] if token_index else "<s>"
                    after = corrected_tokens[token_index + 1] if token_index + 1 < len(tokens) else "</s>"
                    bigrams = self.ranker.language_model.bigram_counts
                    context_pair = max(
                        bigrams[(before, best.token)], bigrams[(best.token, after)]
                    ) >= 2
                    rare_runner = (
                        ranked[1].token != original_token
                        and ranked[1].frequency < 10
                        and best.frequency >= self.rare_candidate_min_frequency
                        and margin >= 0.4
                    )
                    if (
                        best.typing_kind not in {"repeat", "telex", "fuzzy_telex"}
                        or best.frequency < 10
                        or (best.total_score - original_rank.total_score < 1.0 and not shape_match)
                        or (margin < 0.5 and not context_pair and not shape_match and not rare_runner)
                        or (best.typing_kind == "fuzzy_telex" and best.distance > 0 and margin < 1.0 and not context_pair and not shape_match and not rare_runner)
                    ):
                        continue
                    applied = _restore_case_pattern(original_token, best.token)
                    corrected_tokens[token_index] = applied
                    decisions = [decision for decision in decisions if decision.token_index != token_index]
                    decisions.append(TokenDecision(
                        token_index=token_index, original_token=original_token,
                        detector_confidence=float(probabilities[token_index]),
                        suggestions=tuple(self._display_suggestions(original_token, ranked)),
                        applied_token=applied, rank_margin=margin, changed=True,
                    ))
                    changed_in_pass = True
                if not changed_in_pass:
                    break
            # If the first pass chose a merely similar word, prefer a word
            # obtained by only collapsing repeated keys when it remains
            # plausible in the repaired sentence.
            for token_index, original_token in enumerate(original_tokens):
                current = corrected_tokens[token_index]
                if (
                    self.candidate_generator.frequencies.get(original_token.casefold(), 0) > 0
                    or not any(a == b for a, b in zip(original_token, original_token[1:]))
                    or not original_token.isascii()
                ):
                    continue
                direct = typing_index.lookup(original_token, top_k=50)
                if any(word == current.casefold() and kind in {"repeat", "telex"} for word, kind in direct):
                    continue
                repeats = [
                    word for word, kind in direct
                    if kind == "repeat" and self.candidate_generator.frequencies[word] >= 20
                    and (original_token.istitle() or word == word.lower())
                ]
                if len(repeats) != 1:
                    continue
                word = repeats[0]
                if _diacritic_skeleton(current) == _diacritic_skeleton(word):
                    continue
                language_model = self.ranker.language_model
                if (
                    language_model.replacement_log_probability(corrected_tokens, token_index, word)
                    - language_model.replacement_log_probability(corrected_tokens, token_index, current) < -7.0
                ):
                    continue
                applied = _restore_case_pattern(original_token, word)
                corrected_tokens[token_index] = applied
                frequency = self.candidate_generator.frequencies[word]
                pool = self._candidate_pool(original_token)
                if word not in {candidate.token for candidate in pool}:
                    pool.append(Candidate(
                        token=word, distance=1, frequency=frequency,
                        edit_score=-1 / len(original_token),
                        frequency_score=math.log1p(frequency),
                        typing_bonus=3.0, typing_kind="repeat",
                    ))
                ranked = self.ranker.rank(corrected_tokens, token_index, pool, top_k=len(pool))
                decisions = [decision for decision in decisions if decision.token_index != token_index]
                decisions.append(TokenDecision(
                    token_index=token_index, original_token=original_token,
                    detector_confidence=float(probabilities[token_index]),
                    suggestions=tuple(self._display_suggestions(original_token, ranked)),
                    applied_token=applied, rank_margin=None, changed=True,
                ))
        decisions.sort(key=lambda decision: decision.token_index)

        return CorrectionResult(
            original_tokens=original_tokens,
            corrected_tokens=tuple(corrected_tokens),
            decisions=tuple(decisions),
        )

    def _candidate_pool(self, original_token: str) -> list[Candidate]:
        """Include keep-original and case-normalized correction options."""

        generated = self.candidate_generator.generate(
            original_token,
            top_k=self.candidate_pool_size,
        )
        casefolded = original_token.casefold()
        if casefolded != original_token:
            generated.extend(
                self.candidate_generator.generate(
                    casefolded,
                    top_k=self.candidate_pool_size,
                )
            )

        original_frequency = self.candidate_generator.frequencies.get(
            original_token,
            0,
        )
        # A title-cased token is usually sentence-initial while the training
        # dictionary is lowercase. Do not let the OOV keep prior overpower a
        # well-supported lowercase correction such as ``Hộm`` -> ``Hôm``.
        original_keep_bonus = (
            0.0 if original_token.istitle() else self.keep_original_bonus
        )
        generated.append(
            Candidate(
                token=original_token,
                distance=0,
                frequency=original_frequency,
                edit_score=original_keep_bonus,
                frequency_score=math.log1p(original_frequency),
            )
        )

        by_token: dict[str, Candidate] = {}
        for candidate in generated:
            existing = by_token.get(candidate.token)
            if existing is None or candidate.typing_bonus > existing.typing_bonus or (
                candidate.distance,
                -candidate.frequency,
            ) < (
                existing.distance,
                -existing.frequency,
            ):
                by_token[candidate.token] = candidate
        return list(by_token.values())

    def _display_suggestions(
        self,
        original_token: str,
        ranked_candidates: Sequence[RankedCandidate],
    ) -> list[RankedCandidate]:
        """Restore the input case pattern and remove duplicate display options."""

        suggestions: list[RankedCandidate] = []
        seen: set[str] = set()
        for candidate in ranked_candidates:
            display_token = _restore_case_pattern(original_token, candidate.token)
            if display_token in seen:
                continue
            seen.add(display_token)
            suggestions.append(replace(candidate, token=display_token))
            if len(suggestions) >= self.top_k_suggestions:
                break
        return suggestions

    def correct_text(self, text: str) -> CorrectionResult:
        normalized = normalize_text(text)
        spans = tokenize_with_spans(normalized)
        result = self.correct_tokens([span.text for span in spans])
        corrected_text = _replace_token_spans(
            normalized,
            spans,
            result.corrected_tokens,
        )
        return replace(
            result,
            original_text=normalized,
            corrected_text=corrected_text,
        )

    @classmethod
    def from_artifacts(
        cls,
        *,
        detector_checkpoint: str | Path,
        vocabulary_artifact: str | Path,
        trigram_artifact: str | Path,
        detector_threshold: float = 0.5,
        minimum_rank_margin: float = 0.0,
        diacritic_rank_margin: float = 0.5,
        title_case_diacritic_rank_margin: float = 0.5,
        keep_original_bonus: float = 0.75,
        rare_token_recheck_confidence: float | None = None,
        rare_token_max_frequency: int = 10,
        rare_token_rank_margin: float = 2.0,
        rare_candidate_min_frequency: int = 20,
        typing_recheck_rank_margin: float = 1.8,
        known_word_context_margin: float | None = None,
        fuzzy_typing_context_margin: float | None = None,
        enable_telex_shape_recheck: bool = False,
        candidate_pool_size: int = 5,
        top_k_suggestions: int = 3,
        context_weight: float = 1.0,
        edit_weight: float = 1.0,
        frequency_weight: float = 0.1,
        learned_ranker_weights: Mapping[str, float] | None = None,
        candidate_distance: str = "damerau_levenshtein",
        short_token_max_length: int = 4,
        short_token_max_distance: int = 1,
        long_token_max_distance: int = 2,
        enable_typing_patterns: bool = False,
        device: torch.device | None = None,
    ) -> "SpellingCorrectionPipeline":
        checkpoint = torch.load(
            detector_checkpoint,
            map_location="cpu",
            weights_only=False,
        )
        if not checkpoint.get("trained_from_scratch"):
            raise ValueError("detector checkpoint lacks train-from-scratch provenance")
        detector = BiLSTMDetector(
            BiLSTMDetectorConfig(**checkpoint["model_config"])
        )
        detector.load_state_dict(checkpoint["model_state_dict"])

        with Path(vocabulary_artifact).open("r", encoding="utf-8") as handle:
            vocabulary_data = json.load(handle)
        if checkpoint["vocabulary"] != vocabulary_data["token_to_id"]:
            raise ValueError(
                "detector checkpoint and vocabulary artifact do not match"
            )
        frequencies = {
            token: int(frequency)
            for token, frequency in vocabulary_data["frequencies"].items()
            if token.isalpha()
        }
        candidate_generator = CandidateGenerator(
            frequencies,
            distance=candidate_distance,
            short_token_max_length=short_token_max_length,
            short_token_max_distance=short_token_max_distance,
            long_token_max_distance=long_token_max_distance,
            enable_typing_patterns=enable_typing_patterns,
        )

        with Path(trigram_artifact).open("r", encoding="utf-8") as handle:
            trigram_data = json.load(handle)
        language_model = TrigramLanguageModel.from_dict(trigram_data)
        ranker = CandidateRanker(
            language_model,
            context_weight=context_weight,
            edit_weight=edit_weight,
            frequency_weight=frequency_weight,
            learned_weights=learned_ranker_weights,
        )
        return cls(
            detector,
            checkpoint["vocabulary"],
            candidate_generator,
            ranker,
            detector_threshold=detector_threshold,
            minimum_rank_margin=minimum_rank_margin,
            diacritic_rank_margin=diacritic_rank_margin,
            title_case_diacritic_rank_margin=title_case_diacritic_rank_margin,
            keep_original_bonus=keep_original_bonus,
            rare_token_recheck_confidence=rare_token_recheck_confidence,
            rare_token_max_frequency=rare_token_max_frequency,
            rare_token_rank_margin=rare_token_rank_margin,
            rare_candidate_min_frequency=rare_candidate_min_frequency,
            typing_recheck_rank_margin=typing_recheck_rank_margin,
            known_word_context_margin=known_word_context_margin,
            fuzzy_typing_context_margin=fuzzy_typing_context_margin,
            enable_telex_shape_recheck=enable_telex_shape_recheck,
            candidate_pool_size=candidate_pool_size,
            top_k_suggestions=top_k_suggestions,
            device=device,
        )


def _replace_token_spans(
    text: str,
    spans: Sequence[TokenSpan],
    replacements: Sequence[str],
) -> str:
    if len(spans) != len(replacements):
        raise ValueError("token spans and replacements must be aligned")
    pieces: list[str] = []
    cursor = 0
    for span, replacement in zip(spans, replacements, strict=True):
        pieces.append(text[cursor : span.start])
        pieces.append(replacement)
        cursor = span.end
    pieces.append(text[cursor:])
    return "".join(pieces)


def _restore_case_pattern(original: str, candidate: str) -> str:
    if original.isupper():
        return candidate.upper()
    if original.istitle():
        return candidate[:1].upper() + candidate[1:].lower()
    if original[:1].isupper() and original[-1:].islower() and has_long_repeat(original):
        return candidate[:1].upper() + candidate[1:]
    if original.islower():
        return candidate.lower()
    return candidate


def _diacritic_skeleton(token: str) -> str:
    normalized = unicodedata.normalize("NFD", token.casefold())
    without_marks = "".join(
        character for character in normalized if not unicodedata.combining(character)
    )
    return without_marks.replace("đ", "d")

