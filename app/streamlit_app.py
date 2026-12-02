"""Offline Streamlit demo for Vietnamese spelling correction."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import streamlit as st
import torch
import yaml

from src.demo import (
    apply_token_choices,
    decision_rows,
    render_highlighted_text,
    render_html_table,
    suggestion_rows,
)
from src.inference import SpellingCorrectionPipeline


ROOT = Path(__file__).resolve().parents[1]
BASE_DETECTOR = ROOT / "artifacts/viwiki-20261101-expanded-2000-detector.pt"
ADAPTED_DETECTOR = ROOT / "artifacts/viwiki-vsec-adapted-detector.pt"
TYPING_DETECTOR = ROOT / "artifacts/viwiki-vsec-typing-augmented-detector.pt"
DEFAULT_DETECTOR = next(
    (path for path in (TYPING_DETECTOR, ADAPTED_DETECTOR, BASE_DETECTOR) if path.is_file()),
    BASE_DETECTOR,
)
DEFAULT_VOCABULARY = (
    ROOT / "data/processed/viwiki-20261101-expanded-2000/vocabulary.json"
)
BASE_TRIGRAM = ROOT / "artifacts/viwiki-20261101-expanded-2000-trigram.json"
MIXED_TRIGRAM = ROOT / "artifacts/viwiki-vsec-mixed-trigram.json"
DEFAULT_TRIGRAM = MIXED_TRIGRAM if MIXED_TRIGRAM.is_file() else BASE_TRIGRAM
BASE_REPORT = ROOT / "reports/viwiki-20261101-expanded-2000-end-to-end-validation.json"
ADAPTED_REPORT = ROOT / "reports/rare-token-rescue-validation-sample.json"
MIXED_VSEC_REPORT = ROOT / "reports/typing-patterns-vsec-validation.json"
MIXED_WIKI_REPORT = ROOT / "reports/typing-patterns-wiki-validation-sample.json"
TYPING_VSEC_REPORT = ROOT / "reports/noisy-telex-vsec-full-validation.json"
TYPING_WIKI_REPORT = ROOT / "reports/noisy-telex-wiki-validation-sample.json"
DEFAULT_EXAMPLE = "Hộm nay tôi đi hộc xử lý ngôn ngử tự nhiên."


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config phải chứa YAML object: {path}")
    return config


@st.cache_resource(show_spinner="Đang nạp mô hình cục bộ...")
def load_pipeline(
    detector_path: str,
    vocabulary_path: str,
    trigram_path: str,
) -> SpellingCorrectionPipeline:
    """Load local artifacts once for the current Streamlit process."""

    inference_file = (
        "configs/inference_vsec_adapted.yaml"
        if Path(detector_path).resolve() in {
            ADAPTED_DETECTOR.resolve(), TYPING_DETECTOR.resolve()
        }
        else "configs/inference.yaml"
    )
    inference_config = _load_yaml(ROOT / inference_file)
    ranking_root = _load_yaml(ROOT / "configs/ranking.yaml")
    ranking_config = ranking_root.get("ranker", {})
    candidate_config = ranking_root.get("candidates", {})
    return SpellingCorrectionPipeline.from_artifacts(
        detector_checkpoint=detector_path,
        vocabulary_artifact=vocabulary_path,
        trigram_artifact=trigram_path,
        detector_threshold=float(inference_config.get("detector_threshold", 0.5)),
        minimum_rank_margin=float(inference_config.get("minimum_rank_margin", 0.0)),
        diacritic_rank_margin=float(
            inference_config.get("diacritic_rank_margin", 0.5)
        ),
        title_case_diacritic_rank_margin=float(
            inference_config.get("title_case_diacritic_rank_margin", 0.5)
        ),
        keep_original_bonus=float(inference_config.get("keep_original_bonus", 0.75)),
        rare_token_recheck_confidence=inference_config.get("rare_token_recheck_confidence"),
        rare_token_max_frequency=int(inference_config.get("rare_token_max_frequency", 10)),
        rare_token_rank_margin=float(inference_config.get("rare_token_rank_margin", 2.0)),
        rare_candidate_min_frequency=int(inference_config.get("rare_candidate_min_frequency", 20)),
        typing_recheck_rank_margin=float(inference_config.get("typing_recheck_rank_margin", 1.8)),
        known_word_context_margin=inference_config.get("known_word_context_margin"),
        fuzzy_typing_context_margin=inference_config.get("fuzzy_typing_context_margin"),
        enable_telex_shape_recheck=bool(inference_config.get("enable_telex_shape_recheck", False)),
        candidate_pool_size=int(inference_config.get("candidate_pool_size", 5)),
        top_k_suggestions=int(inference_config.get("top_k_suggestions", 3)),
        context_weight=float(ranking_config.get("context_weight", 1.0)),
        edit_weight=float(ranking_config.get("edit_weight", 1.0)),
        frequency_weight=float(ranking_config.get("frequency_weight", 0.1)),
        candidate_distance=str(
            candidate_config.get("distance", "damerau_levenshtein")
        ),
        short_token_max_length=int(candidate_config.get("short_token_max_length", 4)),
        short_token_max_distance=int(
            candidate_config.get("short_token_max_distance", 1)
        ),
        long_token_max_distance=int(candidate_config.get("long_token_max_distance", 2)),
        enable_typing_patterns=bool(inference_config.get("enable_typing_patterns", False)),
        device=torch.device("cpu"),
    )


def _unique_options(original: str, suggestions: list[str]) -> list[str]:
    options: list[str] = []
    for token in [original, *suggestions]:
        if token not in options:
            options.append(token)
    return options


def _choose_example() -> None:
    st.session_state["input_text"] = st.session_state["example_choice"]


def _result_card(label: str, content: str, *, corrected: bool = False) -> str:
    tone = " is-corrected" if corrected else ""
    return (
        f'<div class="vc-result-card{tone}">'
        f'<div class="vc-mini-label">{html.escape(label)}</div>'
        f'<div class="vc-result-text">{content}</div></div>'
    )


def _model_info() -> None:
    with st.expander("Về mô hình và độ chính xác"):
        if (
            DEFAULT_DETECTOR == TYPING_DETECTOR
            and DEFAULT_TRIGRAM == MIXED_TRIGRAM
            and TYPING_VSEC_REPORT.is_file()
            and TYPING_WIKI_REPORT.is_file()
        ):
            with TYPING_VSEC_REPORT.open("r", encoding="utf-8") as handle:
                vsec = json.load(handle)
            with TYPING_WIKI_REPORT.open("r", encoding="utf-8") as handle:
                wiki = json.load(handle)
            first, second = st.columns(2)
            first.metric("F1 lỗi gõ thật", f"{vsec['correction']['f1']:.2%}")
            second.metric("F1 Wikipedia", f"{wiki['correction']['f1']:.2%}")
            st.caption(
                "VSEC: 810 câu validation. Wikipedia: mẫu 200 câu validation "
                "(seed 73). Chưa dùng tập test cuối."
            )
        elif (
            DEFAULT_DETECTOR == ADAPTED_DETECTOR
            and DEFAULT_TRIGRAM == MIXED_TRIGRAM
            and MIXED_VSEC_REPORT.is_file()
            and MIXED_WIKI_REPORT.is_file()
        ):
            with MIXED_VSEC_REPORT.open("r", encoding="utf-8") as handle:
                vsec = json.load(handle)
            with MIXED_WIKI_REPORT.open("r", encoding="utf-8") as handle:
                wiki = json.load(handle)
            first, second = st.columns(2)
            first.metric("F1 lỗi gõ thật", f"{vsec['correction']['f1']:.2%}")
            second.metric("F1 Wikipedia", f"{wiki['correction']['f1']:.2%}")
            st.caption(
                "VSEC: toàn bộ 810 câu validation. Wikipedia: mẫu 200 câu "
                "validation (seed 73). Chưa dùng tập test cuối."
            )
        elif DEFAULT_DETECTOR == ADAPTED_DETECTOR and ADAPTED_REPORT.is_file():
            with ADAPTED_REPORT.open("r", encoding="utf-8") as handle:
                validation = json.load(handle)
            by_corpus = {
                row["corpus"]: row["metrics"]
                for row in validation["comparisons"]
                if row["model"] == "adapted_rescue_3.3"
            }
            first, second = st.columns(2)
            first.metric("F1 lỗi gõ thật", f"{by_corpus['vsec']['correction']['f1']:.2%}")
            second.metric("F1 Wikipedia", f"{by_corpus['wiki']['correction']['f1']:.2%}")
            st.caption(
                "Đo trên 200 câu validation mỗi nguồn, chưa phải test cuối. "
                "Lượt kiểm tra từ hiếm giúp sửa thêm lỗi thật nhưng có thể tăng sửa nhầm."
            )
        elif BASE_REPORT.is_file():
            with BASE_REPORT.open("r", encoding="utf-8") as handle:
                validation = json.load(handle)
            st.metric("F1 sửa lỗi Wikipedia", f"{validation['correction']['f1']:.2%}")
            st.caption("Kết quả validation của mô hình gốc; chưa phải test cuối.")
        st.markdown(
            "BiLSTM tìm vị trí có thể sai, Damerau–Levenshtein tạo gợi ý "
            "và trigram xét ngữ cảnh. Mô hình chạy cục bộ; câu ngoài dữ liệu "
            "huấn luyện vẫn có thể bị bỏ sót hoặc sửa nhầm."
        )


def main() -> None:
    st.set_page_config(
        page_title="Sửa chính tả tiếng Việt",
        page_icon="✦",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        "<style>" + (ROOT / "app/style.css").read_text(encoding="utf-8") + "</style>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="vc-hero"><div class="vc-eyebrow">✦ Trợ lý tiếng Việt</div>'
        '<h1>Viết đúng, rõ ý hơn.</h1>'
        '<p>Nhập một câu tiếng Việt để xem gợi ý chính tả. '
        'Bạn luôn có thể xem lại và chọn cách sửa phù hợp.</p>'
        '<div class="vc-hero-tags"><span>✦ Phát hiện lỗi</span>'
        '<span>↗ Gợi ý theo ngữ cảnh</span><span>✓ Bạn quyết định</span></div></div>',
        unsafe_allow_html=True,
    )

    if "input_text" not in st.session_state:
        st.session_state["input_text"] = DEFAULT_EXAMPLE
    with st.container(border=True):
        st.markdown('<div class="vc-mini-label">Câu cần kiểm tra</div>', unsafe_allow_html=True)
        st.selectbox(
            "Thử nhanh một câu mẫu",
            [
                DEFAULT_EXAMPLE,
                "Hôm qua chúng tôi đả hoàn thành bài tập.",
                "Hôm nay tôi đi học xử lý ngôn ngữ tự nhiên.",
            ],
            key="example_choice",
            on_change=_choose_example,
        )
        text = st.text_area(
            "Văn bản tiếng Việt",
            key="input_text",
            height=130,
            label_visibility="collapsed",
            placeholder="Nhập hoặc dán câu tiếng Việt của bạn vào đây...",
        )
        left, right = st.columns([1, 2])
        with left:
            submitted = st.button("✦  Kiểm tra chính tả", type="primary", width="stretch")
        with right:
            st.markdown(
                '<p class="vc-local-note">🔒 Câu của bạn được xử lý ngay trên máy này.</p>',
                unsafe_allow_html=True,
            )

    if submitted:
        if not text.strip():
            st.warning("Hãy nhập ít nhất một từ tiếng Việt.")
            st.stop()
        if not all(path.is_file() for path in (
            DEFAULT_DETECTOR, DEFAULT_VOCABULARY, DEFAULT_TRIGRAM
        )):
            st.error("Chưa tìm thấy mô hình cục bộ. Hãy xem phần hướng dẫn chạy dự án trong README.")
            st.stop()
        try:
            with st.spinner("Đang kiểm tra câu của bạn..."):
                pipeline = load_pipeline(
                    str(DEFAULT_DETECTOR), str(DEFAULT_VOCABULARY), str(DEFAULT_TRIGRAM)
                )
                st.session_state["correction_result"] = pipeline.correct_text(text)
                st.session_state["last_submitted_text"] = text
        except Exception as error:
            st.error("Chưa thể kiểm tra câu này. Hãy thử lại hoặc xem chi tiết lỗi bên dưới.")
            with st.expander("Chi tiết lỗi dành cho nhóm phát triển"):
                st.exception(error)
            st.stop()

    result = st.session_state.get("correction_result")
    if result is None or st.session_state.get("last_submitted_text") != text:
        st.markdown(
            '<p class="vc-footnote">Chọn câu mẫu hoặc nhập câu của bạn, '
            'sau đó nhấn <b>Kiểm tra chính tả</b> để xem kết quả.</p>',
            unsafe_allow_html=True,
        )
        _model_info()
        return

    st.markdown(
        '<div class="vc-section-title"><span>✓</span> Kết quả kiểm tra</div>',
        unsafe_allow_html=True,
    )
    changed = sum(decision.changed for decision in result.decisions)
    kept = len(result.decisions) - changed
    st.markdown(
        '<div class="vc-summary">'
        f'<div class="vc-pill good">✓ {changed} từ đã sửa</div>'
        f'<div class="vc-pill warn">◌ {kept} từ cần xem lại</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    left, right = st.columns(2)
    with left:
        st.markdown(
            _result_card(
                "Câu ban đầu",
                render_highlighted_text(result.original_text or "", result.decisions),
            ),
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            _result_card(
                "Gợi ý sau khi sửa",
                html.escape(result.corrected_text or ""),
                corrected=True,
            ),
            unsafe_allow_html=True,
        )
    st.markdown(
        '<p class="vc-footnote">Đỏ: đã thay từ · Vàng: nghi sai nhưng giữ nguyên. '
        'Gợi ý tự động có thể chưa đúng trong mọi ngữ cảnh.</p>',
        unsafe_allow_html=True,
    )

    if result.decisions:
        with st.expander(f"Xem {len(result.decisions)} từ được kiểm tra"):
            st.markdown(render_html_table(decision_rows(result.decisions)), unsafe_allow_html=True)
        with st.expander("Tùy chỉnh từng gợi ý"):
            choices: dict[int, str] = {}
            for decision in result.decisions:
                suggestion_tokens = [item.token for item in decision.suggestions]
                options = _unique_options(decision.original_token, suggestion_tokens)
                default_index = (
                    options.index(decision.applied_token)
                    if decision.applied_token in options else 0
                )
                choices[decision.token_index] = st.selectbox(
                    f"{decision.original_token} → chọn từ phù hợp",
                    options,
                    index=default_index,
                    key=f"choice-{decision.token_index}-{decision.original_token}",
                )
                with st.expander(f"Điểm gợi ý cho “{decision.original_token}”"):
                    st.markdown(
                        render_html_table(suggestion_rows(decision)),
                        unsafe_allow_html=True,
                    )
            custom_text = apply_token_choices(result.original_text or "", choices)
            st.markdown("**Câu sau khi chọn thủ công**")
            st.markdown(
                _result_card("Bản bạn chọn", html.escape(custom_text), corrected=True),
                unsafe_allow_html=True,
            )
    _model_info()


if __name__ == "__main__":
    main()
