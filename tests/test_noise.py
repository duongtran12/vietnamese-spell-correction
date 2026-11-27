import pytest

from src.data.noise import generate_noisy_tokens


def test_noise_is_reproducible_and_records_metadata() -> None:
    tokens = ["Tôi", "đang", "học", "tiếng", "Việt", "."]

    first = generate_noisy_tokens(tokens, seed=7, sentence_error_probability=1.0)
    second = generate_noisy_tokens(tokens, seed=7, sentence_error_probability=1.0)

    assert first == second
    assert len(first.events) == 1
    event = first.events[0]
    assert first.tokens[event.token_index] == event.noisy_token
    assert tokens[event.token_index] == event.clean_token
    assert event.clean_token != event.noisy_token
    assert tokens == ["Tôi", "đang", "học", "tiếng", "Việt", "."]


def test_noise_can_leave_a_clean_sentence_unchanged() -> None:
    tokens = ["Câu", "đúng", "."]

    result = generate_noisy_tokens(tokens, seed=1, sentence_error_probability=0.0)

    assert result.tokens == tokens
    assert result.events == []


def test_noise_rejects_invalid_probability() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        generate_noisy_tokens(["xin", "chào"], seed=1, sentence_error_probability=1.1)


def test_noise_skips_tokens_incompatible_with_requested_operation() -> None:
    result = generate_noisy_tokens(
        ["NLP"],
        seed=1,
        sentence_error_probability=1.0,
        operations=["diacritic"],
    )

    assert result.tokens == ["NLP"]
    assert result.events == []


def test_multi_error_noise_varies_count_and_remains_reproducible() -> None:
    tokens = ["hôm", "nay", "trời", "đẹp", "quá"]
    outputs = [
        generate_noisy_tokens(
            tokens, seed=seed, sentence_error_probability=1.0, max_errors=2
        )
        for seed in range(20)
    ]

    assert {len(output.events) for output in outputs} == {1, 2}
    assert outputs == [
        generate_noisy_tokens(
            tokens, seed=seed, sentence_error_probability=1.0, max_errors=2
        )
        for seed in range(20)
    ]
    assert all(len({event.token_index for event in output.events}) == len(output.events) for output in outputs)

