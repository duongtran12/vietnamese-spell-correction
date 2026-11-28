from src.data.vsec import convert_vsec_record, vsec_split


def test_vsec_conversion_preserves_punctuation_and_error_position() -> None:
    row = {
        "text": "Trời đép quá!",
        "annotations": [
            {"current_syllable": "Trời", "is_correct": True},
            {"current_syllable": "đép", "is_correct": False, "alternative_syllables": ["đẹp"]},
            {"current_syllable": "quá!", "is_correct": True},
        ],
    }
    converted = convert_vsec_record(row)
    assert converted is not None
    assert converted["noisy_tokens"] == ["Trời", "đép", "quá", "!"]
    assert converted["clean_tokens"] == ["Trời", "đẹp", "quá", "!"]
    assert converted["labels"] == [0, 1, 0, 0]
    assert vsec_split(row["text"]) == vsec_split("trời đép quá! ")


def test_vsec_conversion_rejects_misaligned_annotation() -> None:
    row = {
        "text": "trời đẹp",
        "annotations": [
            {"current_syllable": "trời", "is_correct": True},
            {"current_syllable": "xấu", "is_correct": False, "alternative_syllables": ["đẹp"]},
        ],
    }
    assert convert_vsec_record(row) is None
