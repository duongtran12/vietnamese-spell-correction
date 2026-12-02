import torch
from torch import nn

from src.correction.candidates import CandidateGenerator
from src.correction.ranker import CandidateRanker
from src.inference import SpellingCorrectionPipeline
from src.models.trigram_lm import TrigramLanguageModel


class TokenIdDetector(nn.Module):
    def __init__(self, error_token_id: int) -> None:
        super().__init__()
        self.error_token_id = error_token_id

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        del lengths
        is_error = token_ids == self.error_token_id
        logits = torch.zeros((*token_ids.shape, 2), device=token_ids.device)
        logits[..., 0] = torch.where(is_error, -5.0, 5.0)
        logits[..., 1] = torch.where(is_error, 5.0, -5.0)
        return logits


class LowConfidenceDetector(nn.Module):
    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        del lengths
        logits = torch.zeros((*token_ids.shape, 2), device=token_ids.device)
        logits[..., 1] = -1.4
        return logits


def _pipeline(minimum_rank_margin: float = 0.0) -> SpellingCorrectionPipeline:
    vocabulary = {
        "<PAD>": 0,
        "<UNK>": 1,
        "tôi": 2,
        "đi": 3,
        "họ": 4,
        "học": 5,
        ".": 6,
    }
    language_model = TrigramLanguageModel().fit(
        [["tôi", "đi", "học", "."], ["tôi", "đi", "học", "."], ["cuộc", "họp", "."]]
    )
    return SpellingCorrectionPipeline(
        TokenIdDetector(error_token_id=4),  # type: ignore[arg-type]
        vocabulary,
        CandidateGenerator({"học": 10, "họp": 1}),
        CandidateRanker(language_model),
        detector_threshold=0.5,
        minimum_rank_margin=minimum_rank_margin,
        keep_original_bonus=0.0,
    )


def test_pipeline_corrects_text_and_preserves_original_spacing() -> None:
    result = _pipeline().correct_text("tôi  đi họ.")

    assert result.corrected_text == "tôi  đi học."
    assert result.corrected_tokens == ("tôi", "đi", "học", ".")
    assert len(result.decisions) == 1
    assert result.decisions[0].original_token == "họ"
    assert result.decisions[0].suggestions[0].token == "học"
    assert result.decisions[0].changed is True


def test_pipeline_keeps_token_when_rank_margin_is_too_small() -> None:
    result = _pipeline(minimum_rank_margin=1_000.0).correct_text("tôi đi họ.")

    assert result.corrected_text == "tôi đi họ."
    assert result.decisions[0].changed is False
    assert result.decisions[0].suggestions


def test_pipeline_recovers_missing_letter_with_context() -> None:
    vocabulary = {"<PAD>": 0, "<UNK>": 1, "Hoàng": 2, "thi": 3, "tử": 4}
    language_model = TrigramLanguageModel().fit(
        [["Hoàng", "thái", "tử"]] * 8 + [["thi", "cử"]]
    )
    pipeline = SpellingCorrectionPipeline(
        TokenIdDetector(error_token_id=3),  # type: ignore[arg-type]
        vocabulary,
        CandidateGenerator(
            {"thi": 50, "thái": 40, "thời": 60, "tử": 50},
            enable_typing_patterns=True,
        ),
        CandidateRanker(language_model),
        detector_threshold=0.5,
        minimum_rank_margin=0.0,
        keep_original_bonus=0.0,
    )

    result = pipeline.correct_tokens(["Hoàng", "thi", "tử"])

    assert result.corrected_tokens == ("Hoàng", "thái", "tử")


def test_repeat_recheck_preserves_contextual_accent_choice() -> None:
    vocabulary = {"<PAD>": 0, "<UNK>": 1, "tác": 2}
    language_model = TrigramLanguageModel().fit(
        [["Sáng", "tác"]] * 20 + [["Sang", "một"]]
    )
    pipeline = SpellingCorrectionPipeline(
        TokenIdDetector(error_token_id=1),  # type: ignore[arg-type]
        vocabulary,
        CandidateGenerator(
            {"Sáng": 30, "Sang": 100, "tác": 20}, enable_typing_patterns=True,
        ),
        CandidateRanker(language_model),
        detector_threshold=0.5,
        keep_original_bonus=0.0,
        enable_telex_shape_recheck=True,
    )

    assert pipeline.correct_tokens(["Sanggggg", "tác"]).corrected_tokens == ("Sáng", "tác")


def test_plain_context_rescue_uses_train_evidence_and_preserves_valid_ascii_word() -> None:
    vocabulary = {"<PAD>": 0, "<UNK>": 1, "cua": 2, "của": 3}
    language_model = TrigramLanguageModel().fit(
        [["tiềm", "năng", "của", "Sandow"]] * 10
        + [["con", "cua"]] * 10
    )
    pipeline = SpellingCorrectionPipeline(
        LowConfidenceDetector(),  # type: ignore[arg-type]
        vocabulary,
        CandidateGenerator(
            {"cua": 100, "của": 100, "tiềm": 20, "năng": 20, "Sandow": 20, "con": 20},
            enable_typing_patterns=True,
        ),
        CandidateRanker(language_model),
        detector_threshold=0.8,
    )

    assert pipeline.correct_tokens(["tiềm", "năng", "cua", "Sandow"]).corrected_tokens[2] == "của"
    assert pipeline.correct_tokens(["con", "cua"]).corrected_tokens[1] == "cua"


def test_candidate_pool_keeps_letter_edits_when_tone_edits_exist() -> None:
    pipeline = _pipeline()
    pipeline.candidate_generator = CandidateGenerator({"ác": 10, "sắc": 5})

    tokens = {candidate.token for candidate in pipeline._candidate_pool("ắc")}

    assert {"ác", "sắc", "ắc"} <= tokens


def test_rare_token_recheck_requires_strong_candidate_evidence() -> None:
    pipeline = _pipeline()
    pipeline.detector_threshold = 0.99999
    assert pipeline.correct_text("tôi đi họ.").corrected_text == "tôi đi họ."

    pipeline.rare_token_recheck_confidence = 0.5
    pipeline.rare_token_max_frequency = 10
    pipeline.rare_candidate_min_frequency = 1
    pipeline.rare_token_rank_margin = 0.0
    assert pipeline.correct_text("tôi đi họ.").corrected_text == "tôi đi học."

    pipeline.rare_token_rank_margin = 100.0
    assert pipeline.correct_text("tôi đi họ.").corrected_text == "tôi đi họ."


def test_pipeline_can_keep_a_correct_oov_token() -> None:
    vocabulary = {"<PAD>": 0, "<UNK>": 1, "tôi": 2, "đi": 3}
    language_model = TrigramLanguageModel().fit([["ta", "đi"], ["tại", "đây"]])
    pipeline = SpellingCorrectionPipeline(
        TokenIdDetector(error_token_id=2),  # type: ignore[arg-type]
        vocabulary,
        CandidateGenerator({"ta": 10, "tại": 8}),
        CandidateRanker(language_model),
        detector_threshold=0.5,
        minimum_rank_margin=0.5,
        keep_original_bonus=2.0,
    )

    result = pipeline.correct_text("tôi đi")

    assert result.corrected_text == "tôi đi"
    assert result.decisions[0].suggestions[0].token == "tôi"
    assert result.decisions[0].changed is False


def test_pipeline_restores_title_case_after_ranking_lowercase_candidate() -> None:
    vocabulary = {"<PAD>": 0, "<UNK>": 1, "Hộm": 2, "nay": 3}
    language_model = TrigramLanguageModel().fit(
        [["hôm", "nay"], ["hôm", "nay"], ["hôm", "qua"]]
    )
    pipeline = SpellingCorrectionPipeline(
        TokenIdDetector(error_token_id=2),  # type: ignore[arg-type]
        vocabulary,
        CandidateGenerator({"hôm": 10, "họp": 1}),
        CandidateRanker(language_model),
        detector_threshold=0.5,
        minimum_rank_margin=0.75,
        diacritic_rank_margin=0.5,
        title_case_diacritic_rank_margin=0.3,
        keep_original_bonus=0.75,
    )

    result = pipeline.correct_text("Hộm nay")

    assert result.corrected_text == "Hôm nay"
    assert result.decisions[0].suggestions[0].token == "Hôm"


def test_pipeline_uses_lower_margin_for_diacritic_only_candidate() -> None:
    vocabulary = {"<PAD>": 0, "<UNK>": 1, "hộc": 2, "nay": 3}
    language_model = TrigramLanguageModel().fit(
        [["học", "nay"], ["học", "nay"], ["học", "tốt"]]
    )
    pipeline = SpellingCorrectionPipeline(
        TokenIdDetector(error_token_id=2),  # type: ignore[arg-type]
        vocabulary,
        CandidateGenerator({"học": 10}),
        CandidateRanker(language_model),
        detector_threshold=0.5,
        minimum_rank_margin=100.0,
        diacritic_rank_margin=0.0,
        keep_original_bonus=0.0,
    )

    result = pipeline.correct_text("hộc nay")

    assert result.corrected_text == "học nay"


def test_pipeline_keeps_known_word_under_global_margin() -> None:
    vocabulary = {"<PAD>": 0, "<UNK>": 1, "sợi": 2, "dây": 3}
    language_model = TrigramLanguageModel().fit(
        [["sôi", "dây"], ["sôi", "dây"], ["sợi", "khác"]]
    )
    pipeline = SpellingCorrectionPipeline(
        TokenIdDetector(error_token_id=2),  # type: ignore[arg-type]
        vocabulary,
        CandidateGenerator({"sợi": 2, "sôi": 10}),
        CandidateRanker(language_model),
        detector_threshold=0.5,
        minimum_rank_margin=100.0,
        diacritic_rank_margin=0.0,
        keep_original_bonus=0.0,
    )

    result = pipeline.correct_text("sợi dây")

    assert result.corrected_text == "sợi dây"


def test_context_recheck_corrects_a_real_word_tone_error() -> None:
    vocabulary = {"<PAD>": 0, "<UNK>": 1, "quả": 2, "ngon": 3, "ngón": 4}
    language_model = TrigramLanguageModel().fit(
        [["quả", "ngon"]] * 20 + [["ngón", "tay"]] * 20
    )
    pipeline = SpellingCorrectionPipeline(
        TokenIdDetector(error_token_id=1),  # type: ignore[arg-type]
        vocabulary,
        CandidateGenerator({"quả": 50, "ngon": 50, "ngón": 50}),
        CandidateRanker(language_model),
        detector_threshold=0.8,
        known_word_context_margin=1.0,
        rare_candidate_min_frequency=20,
    )

    assert pipeline.correct_text("quả ngón").corrected_text == "quả ngon"
    assert pipeline.correct_text("quả ngon").corrected_text == "quả ngon"


def test_fuzzy_telex_rescues_rare_known_word_only_with_context() -> None:
    vocabulary = {"<PAD>": 0, "<UNK>": 1, "tôi": 2, "sex": 3, "không": 4}
    language_model = TrigramLanguageModel().fit(
        [["tôi", "sẽ", "không"]] * 20 + [["sex", "education"]] * 5
    )
    pipeline = SpellingCorrectionPipeline(
        LowConfidenceDetector(),  # type: ignore[arg-type]
        vocabulary,
        CandidateGenerator(
            {"tôi": 100, "sẽ": 50, "sex": 2, "không": 100, "education": 5},
            enable_typing_patterns=True,
        ),
        CandidateRanker(language_model),
        detector_threshold=0.8,
        fuzzy_typing_context_margin=1.5,
        rare_token_max_frequency=10,
        rare_candidate_min_frequency=20,
    )

    assert pipeline.correct_text("tôi sex không").corrected_text == "tôi sẽ không"
    assert pipeline.correct_text("sex education").corrected_text == "sex education"

