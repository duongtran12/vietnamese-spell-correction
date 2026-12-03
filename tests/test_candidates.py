import pytest

from src.correction.candidates import CandidateGenerator, build_training_dictionary
from src.correction.typing_patterns import (
    collapse_runs, compatible_telex_prefix, is_adjacent_transposition,
    noisy_telex_variants, telex_keys,
)
from src.correction.edit_distance import damerau_levenshtein_distance


def test_training_dictionary_counts_only_alphabetic_tokens() -> None:
    frequencies = build_training_dictionary(
        [["Tôi", "học", "."], ["học", "NLP", "2026"]]
    )

    assert frequencies == {"NLP": 1, "Tôi": 1, "học": 2}


def test_candidate_generator_handles_transposition_and_frequency_ties() -> None:
    generator = CandidateGenerator({"hoc": 5, "học": 10, "họp": 20})

    transposed = generator.generate("hco", top_k=3)
    tied = generator.generate("họ", top_k=3)

    assert transposed[0].token == "hoc"
    assert transposed[0].distance == 1
    assert [candidate.token for candidate in tied[:2]] == ["họp", "học"]


def test_candidate_generator_uses_length_based_distance_limit() -> None:
    generator = CandidateGenerator({"nghiên": 2, "nghiêng": 4})

    assert generator.max_distance_for("học") == 1
    assert generator.max_distance_for("nghiên") == 2
    assert generator.generate("nghiê", top_k=5)[0].token == "nghiên"


def test_candidate_generator_validates_top_k() -> None:
    generator = CandidateGenerator({"học": 1})

    with pytest.raises(ValueError, match="positive"):
        generator.generate("họ", top_k=0)


def test_candidate_generator_cache_returns_an_independent_list() -> None:
    generator = CandidateGenerator({"học": 10, "họp": 5})

    first = generator.generate("họ", top_k=2)
    first.clear()
    second = generator.generate("họ", top_k=2)

    assert [candidate.token for candidate in second] == ["học", "họp"]


def test_typing_patterns_cover_repeated_keys_and_unconverted_telex() -> None:
    generator = CandidateGenerator(
        {"hôm": 50, "trời": 40, "lắm": 30, "điện": 20, "đẹp": 10,
         "Hưng": 25, "giỏi": 22, "giới": 100},
        enable_typing_patterns=True,
    )

    for typo, expected in (
        ("hoommmmm", "hôm"),
        ("troiwff", "trời"),
        ("lắmm", "lắm"),
        ("ddieenj", "điện"),
        ("đẹpppp", "đẹp"),
        ("Hungww", "Hưng"),
        ("gioiiiii", "giỏi"),
    ):
        assert expected in [candidate.token for candidate in generator.generate(typo)]
    assert next(
        candidate.typing_kind for candidate in generator.generate("gioiiiii")
        if candidate.token == "giỏi"
    ) == "skeleton"
    assert next(
        candidate.typing_kind for candidate in generator.generate("Hungww")
        if candidate.token == "Hưng"
    ) == "telex"


def test_typing_patterns_leave_known_words_alone() -> None:
    generator = CandidateGenerator(
        {"trời": 40, "trong": 20, "trongg": 1},
        enable_typing_patterns=True,
    )
    assert all(candidate.typing_bonus == 0 for candidate in generator.generate("trongg"))


def test_fuzzy_typing_lookup_handles_mixed_unicode_and_key_edits() -> None:
    generator = CandidateGenerator(
        {"đi": 40, "học": 50, "đẹp": 30, "rẽ": 25, "hiếm": 2},
        enable_typing_patterns=True,
    )
    index = generator.typing_index
    assert index is not None

    assert ("đi", 1) in index.lookup_fuzzy("did")
    assert ("học", 1) in index.lookup_fuzzy("hocjcc")
    assert ("đẹp", 0) in index.lookup_fuzzy("đeppj")
    assert all(word != "hiếm" for word, _ in index.lookup_fuzzy("hieems"))


def test_noisy_telex_variants_keep_a_single_tone_and_move_late_w() -> None:
    assert "tuwngf" in noisy_telex_variants("tunwgfjfgg")
    assert "ngawms" in noisy_telex_variants("ngamwss")


def test_direct_repeat_is_kept_ahead_of_more_frequent_skeleton_words() -> None:
    generator = CandidateGenerator(
        {"nha": 24, "nhà": 2000, "nhã": 50}, enable_typing_patterns=True,
    )
    index = generator.typing_index
    assert index is not None
    assert index.lookup("nhaaa", top_k=1) == [("nha", "repeat")]


def test_fuzzy_index_finds_all_one_key_edits() -> None:
    frequencies = {"đẹp": 30, "đi": 40, "học": 25, "trời": 50, "mưa": 20}
    index = CandidateGenerator(frequencies, enable_typing_patterns=True).typing_index
    assert index is not None
    for typo in ("ddeppj", "did", "hocjcc", "troiwff", "muawa"):
        queries = {
            key for variant in {typo, *collapse_runs(typo)}
            for key in telex_keys(variant)
        }
        expected = []
        for word in frequencies:
            distances = [
                damerau_levenshtein_distance(query, key)
                for query in queries for key in telex_keys(word)
            ]
            best = min(distances)
            if best <= 1:
                expected.append((word, best))
        expected.sort(key=lambda item: (item[1], -frequencies[item[0]], item[0]))
        assert index.lookup_fuzzy(typo, min_frequency=1) == expected


def test_telex_key_shape_distinguishes_transposition_and_leading_dd() -> None:
    assert is_adjacent_transposition("cana", "caan")
    assert not is_adjacent_transposition("cana", "cans")
    assert compatible_telex_prefix("ddoass", "đó")
    assert not compatible_telex_prefix("ddoass", "hóa")
    assert compatible_telex_prefix("hoas", "hóa")


def test_missing_letter_lookup_recovers_tone_and_letter_together() -> None:
    index = CandidateGenerator(
        {"thái": 40, "thời": 50, "tổn": 30, "thi": 200},
        enable_typing_patterns=True,
    ).typing_index
    assert index is not None
    assert "thái" in index.lookup_missing_letter("thi")
    assert "tổn" in index.lookup_missing_letter("tn")
    assert index.lookup_missing_letter("hạn") == []

