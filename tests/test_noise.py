import pytest
import random

from src.data.noise import corrupt_token, generate_noisy_tokens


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


def test_typing_noise_rules_generate_reproducible_nonempty_errors() -> None:
    examples = {
        "repeat": "giỏi",
        "telex": "tiếng",
        "late_w": "hưng",
        "plain_repeat": "đẹp",
        "plain": "Đẹp",
        "keyboard": "mình",
    }
    for operation, clean in examples.items():
        first = corrupt_token(clean, operation, random.Random(17))
        second = corrupt_token(clean, operation, random.Random(17))
        assert first == second
        assert first is not None and first != clean


def test_plain_noise_preserves_case_and_keyboard_noise_uses_neighbor() -> None:
    assert corrupt_token("Đẹp", "plain", random.Random(1)) == "Dep"
    assert corrupt_token("MƯA", "plain", random.Random(1)) == "MUA"
    assert corrupt_token("Tại", "telex", random.Random(1))[0].isupper()
    assert corrupt_token("Nhằm", "late_w", random.Random(1))[0].isupper()
    noisy = corrupt_token("mình", "keyboard", random.Random(1))
    assert noisy is not None
    differences = [(before, after) for before, after in zip("mình", noisy) if before != after]
    assert len(differences) == 1
    assert differences[0][0].isascii()


def test_typing_noise_flows_into_aligned_training_record() -> None:
    result = generate_noisy_tokens(
        ["Tôi", "học", "tiếng", "Việt"],
        seed=19,
        sentence_error_probability=1.0,
        operations=["telex"],
    )

    assert len(result.events) == 1
    assert result.events[0].operation == "telex"
    assert result.tokens[result.events[0].token_index] != result.events[0].clean_token

