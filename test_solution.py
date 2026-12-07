"""Tests for solution.py. Run with: pytest -v

Expected interface in solution.py:
    count_tokens(text: str, encoding_name: str = "o200k_base") -> int
    count_tokens_hf(text: str, model_name: str = "bert-base-uncased",
                    add_special_tokens: bool = False) -> int   # optional

Expected values for tiktoken were checked against tiktoken itself.
"""
import pytest

import solution

EN = "Machine learning models need a lot of data to generalize well."
ES = "Los modelos de aprendizaje automático necesitan muchos datos para generalizar bien."


# --- tiktoken ---------------------------------------------------------------

def test_returns_int():
    assert isinstance(solution.count_tokens("hello"), int)


def test_empty_text_has_zero_tokens():
    assert solution.count_tokens("") == 0


@pytest.mark.parametrize("encoding_name", ["o200k_base", "cl100k_base"])
def test_common_english_word_is_one_token(encoding_name):
    assert solution.count_tokens("hello", encoding_name) == 1


@pytest.mark.parametrize("encoding_name", ["o200k_base", "cl100k_base"])
def test_known_sentence(encoding_name):
    assert solution.count_tokens("The weather is nice today", encoding_name) == 5


def test_default_encoding_is_o200k():
    assert solution.count_tokens(ES) == solution.count_tokens(ES, "o200k_base")


def test_spanish_costs_more_than_english_in_cl100k():
    assert solution.count_tokens(ES, "cl100k_base") > solution.count_tokens(EN, "cl100k_base")


def test_o200k_is_more_efficient_for_spanish_than_cl100k():
    assert solution.count_tokens(ES, "o200k_base") < solution.count_tokens(ES, "cl100k_base")


def test_tokens_are_not_words():
    # A rare word is split into several tokens.
    assert solution.count_tokens("desoxirribonucleico") > 1


def test_handles_emojis_accents_and_newlines():
    assert solution.count_tokens("¡Hola! 👋 ¿Cómo estás?\nBien.") == 11


# --- Hugging Face (optional) ------------------------------------------------

hf = pytest.mark.skipif(
    not hasattr(solution, "count_tokens_hf"),
    reason="count_tokens_hf not implemented (optional)",
)


@hf
def test_hf_without_special_tokens():
    assert solution.count_tokens_hf("hello world") == 2


@hf
def test_hf_special_tokens_add_cls_and_sep():
    without = solution.count_tokens_hf("hello world", add_special_tokens=False)
    with_special = solution.count_tokens_hf("hello world", add_special_tokens=True)
    assert with_special - without == 2
