"""Context-aware ranking of edit-distance candidates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence
import unicodedata

from src.correction.candidates import Candidate
from src.models.trigram_lm import TrigramLanguageModel


@dataclass(frozen=True)
class RankedCandidate:
    token: str
    distance: int
    frequency: int
    edit_score: float
    frequency_score: float
    context_log_probability: float
    total_score: float
    typing_bonus: float = 0.0
    typing_kind: str = ""

    def to_dict(self) -> dict[str, str | int | float]:
        return asdict(self)


class CandidateRanker:
    """Combine context, edit, and train-frequency scores."""

    def __init__(
        self,
        language_model: TrigramLanguageModel,
        *,
        context_weight: float = 1.0,
        edit_weight: float = 1.0,
        frequency_weight: float = 0.1,
        learned_weights: Mapping[str, float] | None = None,
    ) -> None:
        self.language_model = language_model
        self.context_weight = context_weight
        self.edit_weight = edit_weight
        self.frequency_weight = frequency_weight
        self.learned_weights = dict(learned_weights) if learned_weights else None

    @staticmethod
    def features(original: str, candidate: Candidate, context_score: float) -> dict[str, float]:
        def skeleton(token: str) -> str:
            decomposed = unicodedata.normalize("NFD", token.casefold())
            return "".join(character for character in decomposed if not unicodedata.combining(character)).replace("đ", "d")

        return {
            "context": context_score,
            "edit": candidate.edit_score,
            "frequency": candidate.frequency_score,
            "keep": float(candidate.token == original),
            "same_skeleton": float(skeleton(candidate.token) == skeleton(original)),
            "typing_bonus": candidate.typing_bonus,
        }

    def rank(
        self,
        tokens: Sequence[str],
        token_index: int,
        candidates: Sequence[Candidate],
        *,
        top_k: int = 3,
    ) -> list[RankedCandidate]:
        if top_k < 1:
            raise ValueError("top_k must be positive")

        ranked: list[RankedCandidate] = []
        for candidate in candidates:
            context_score = self.language_model.replacement_log_probability(
                tokens, token_index, candidate.token
            )
            if self.learned_weights is None:
                total_score = (
                    self.context_weight * context_score
                    + self.edit_weight * candidate.edit_score
                    + self.frequency_weight * candidate.frequency_score
                    + candidate.typing_bonus
                )
            else:
                features = self.features(tokens[token_index], candidate, context_score)
                total_score = sum(
                    weight * features[name]
                    for name, weight in self.learned_weights.items()
                )
            ranked.append(
                RankedCandidate(
                    token=candidate.token,
                    distance=candidate.distance,
                    frequency=candidate.frequency,
                    edit_score=candidate.edit_score,
                    frequency_score=candidate.frequency_score,
                    context_log_probability=context_score,
                    total_score=total_score,
                    typing_bonus=candidate.typing_bonus,
                    typing_kind=candidate.typing_kind,
                )
            )

        ranked.sort(
            key=lambda candidate: (
                -candidate.total_score,
                candidate.distance,
                -candidate.frequency,
                candidate.token,
            )
        )
        return ranked[:top_k]

