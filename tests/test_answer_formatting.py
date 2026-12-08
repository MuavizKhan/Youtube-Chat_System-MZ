import pytest

from Backend.rag_system.answer_formatting import sanitize_answer_formatting


@pytest.mark.unit
@pytest.mark.parametrize(
    "answer",
    [
        "The answer contains ** ** an empty bold placeholder.",
        "The answer contains __ __ an empty bold placeholder.",
        "The answer contains * * an empty italic placeholder.",
        "The answer contains _ _ an empty italic placeholder.",
    ],
)
def test_sanitizer_removes_empty_markdown_emphasis_without_rewriting_text(answer):
    assert "The answer contains" in sanitize_answer_formatting(answer)
    assert "placeholder." in sanitize_answer_formatting(answer)
    assert "**" not in sanitize_answer_formatting(answer)
    assert "__" not in sanitize_answer_formatting(answer)
    assert "* *" not in sanitize_answer_formatting(answer)
    assert "_ _" not in sanitize_answer_formatting(answer)
    assert sanitize_answer_formatting(answer) == (
        "The answer contains an empty bold placeholder."
    )


def test_sanitizer_removes_empty_timestamp_placeholder_and_dangling_introductory_words():
    answer = (
        "The transcript only partially supports this detail: the discussion "
        "continues from about ** **.\n"
        "A second supported detail."
    )

    assert sanitize_answer_formatting(answer) == (
        "The transcript only partially supports this detail: the discussion "
        "continues.\nA second supported detail."
    )


def test_sanitizer_lifts_dangling_numbered_list_leadin_and_renumbers_items():
    answer = (
        "1. The speaker promises a short, simple email structure that includes\n"
        "2. A brief opening that references a recent call.\n"
        "3. A concise call-to-action with an approval link.\n"
        "4. A polite deadline and a sign-off."
    )

    assert sanitize_answer_formatting(answer) == (
        "The speaker promises a short, simple email structure that includes:\n"
        "1. A brief opening that references a recent call.\n"
        "2. A concise call-to-action with an approval link.\n"
        "3. A polite deadline and a sign-off."
    )


def test_sanitizer_does_not_restructure_a_complete_numbered_list():
    answer = (
        "1. The speaker proposes a short email.\n"
        "2. The email has an opening and a call to action."
    )

    assert sanitize_answer_formatting(answer) == answer


def test_sanitizer_preserves_bullets_timestamps_and_nonempty_markdown():
    answer = (
        "**Relevant point:** the speaker explains the issue.\n"
        "- First supporting point.\n"
        "Relevant timestamps: 00:10–00:30"
    )

    assert sanitize_answer_formatting(answer) == answer


def test_sanitizer_is_safe_for_empty_and_non_string_values():
    assert sanitize_answer_formatting("") == ""
    assert sanitize_answer_formatting(None) is None
