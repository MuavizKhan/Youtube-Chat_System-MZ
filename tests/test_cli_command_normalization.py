from types import SimpleNamespace

from Backend.rag_system.cli_command_normalization import (
    OLLAMA_CLI_REFERENCE,
    normalize_verified_cli_command_answer,
)


def _metadata():
    return {
        "title": "Ollama Masterclass: Run Local Models",
        "chapters": [
            {"title": "Basic CLI Commands and Model Interaction", "start_seconds": 100.0}
        ],
    }


def _document(text):
    return (SimpleNamespace(page_content=text), 0.25)


def test_normalizes_spoken_r_to_documented_rm_only_with_remove_context():
    transcript = (
        "मुझे अगर इसी मॉडल को रिमूव करना है तो मेरे पे एक कमांड है ओ लामा आर।"
    )
    answer = "1. The CLI command ओ लामा आर is used to remove a model."

    normalized, changes = normalize_verified_cli_command_answer(
        answer,
        _metadata(),
        [_document(transcript)],
    )

    assert "**`ollama rm`**" in normalized
    assert "speaker says “R”" in normalized
    assert "not a verbatim transcript" in normalized
    assert OLLAMA_CLI_REFERENCE in normalized
    assert len(changes) == 1
    assert changes[0]["canonical_command"] == "ollama rm"
    assert changes[0]["transcript_rewritten"] == "false"
    assert changes[0]["verbatim_quote"] == "false"


def test_normalizes_spoken_pull_to_documented_pull_with_download_context():
    transcript = (
        "मॉडल्स को अपने लोकल सिस्टम में लाना है। "
        "तो मैं एक कमांड लिखूंगा ओ लामा पुल।"
    )
    answer = "1. The CLI command ओ लामा पुल is used to download a model."

    normalized, changes = normalize_verified_cli_command_answer(
        answer,
        _metadata(),
        [_document(transcript)],
    )

    assert "**`ollama pull`**" in normalized
    assert len(changes) == 1
    assert changes[0]["canonical_command"] == "ollama pull"


def test_normalizes_even_when_generated_tool_name_is_garbled():
    transcript = (
        "मुझे अगर इसी मॉडल को रिमूव करना है तो मेरे पे एक कमांड है ओ लामा आर।"
    )
    answer = (
        "1. The video mentions two CLI commands.\n"
        "2. [garbled cross-script tool name] — used to remove a model."
    )

    normalized, changes = normalize_verified_cli_command_answer(
        answer,
        _metadata(),
        [_document(transcript)],
    )

    assert "**`ollama rm`**" in normalized
    assert "speaker says “R”" in normalized
    assert len(changes) == 1


def test_does_not_normalize_a_non_cli_removal_statement():
    transcript = (
        "मुझे अगर इसी मॉडल को रिमूव करना है तो मेरे पे एक कमांड है ओ लामा आर।"
    )
    answer = "Ollama users can remove a model."

    normalized, changes = normalize_verified_cli_command_answer(
        answer,
        _metadata(),
        [_document(transcript)],
    )

    assert normalized == answer
    assert changes == []


def test_does_not_normalize_unlisted_prose_after_a_command_list_intro():
    transcript = (
        "मुझे अगर इसी मॉडल को रिमूव करना है तो मेरे पे एक कमांड है ओ लामा आर।"
    )
    answer = "The video mentions two CLI commands." + chr(10) + "Ollama lets users remove a model."

    normalized, changes = normalize_verified_cli_command_answer(
        answer,
        _metadata(),
        [_document(transcript)],
    )

    assert normalized == answer
    assert changes == []


def test_does_not_normalize_when_multiple_list_items_match_same_operation():
    transcript = (
        "मुझे अगर इसी मॉडल को रिमूव करना है तो मेरे पे एक कमांड है ओ लामा आर।"
    )
    answer = (
        "The video mentions CLI commands."
        + chr(10)
        + "1. First command can remove a model."
        + chr(10)
        + "2. Another command can remove a model."
    )

    normalized, changes = normalize_verified_cli_command_answer(
        answer,
        _metadata(),
        [_document(transcript)],
    )

    assert normalized == answer
    assert changes == []


def test_does_not_infer_rm_when_source_lacks_remove_semantics_even_if_answer_mentions_it():
    transcript = "ओ लामा आर कमांड के बारे में चर्चा होती है।"
    answer = "1. The CLI command is used to remove a model."

    normalized, changes = normalize_verified_cli_command_answer(
        answer,
        _metadata(),
        [_document(transcript)],
    )

    assert normalized == answer
    assert changes == []


def test_does_not_infer_rm_from_an_isolated_r_without_remove_intent():
    transcript = "ओ लामा आर कमांड के बारे में चर्चा होती है।"
    answer = "1. ओ लामा आर is mentioned."

    normalized, changes = normalize_verified_cli_command_answer(
        answer,
        _metadata(),
        [_document(transcript)],
    )

    assert normalized == answer
    assert changes == []


def test_does_not_normalize_without_canonical_tool_metadata():
    transcript = (
        "मॉडल को रिमूव करना है तो कमांड है ओ लामा आर।"
    )
    answer = "1. ओ लामा आर — used to remove a model."
    metadata = {"title": "A Hindi language lesson"}

    normalized, changes = normalize_verified_cli_command_answer(
        answer,
        metadata,
        [_document(transcript)],
    )

    assert normalized == answer
    assert changes == []


def test_does_not_normalize_without_matching_retrieved_transcript_evidence():
    answer = "1. ओ लामा आर — used to remove a model."

    normalized, changes = normalize_verified_cli_command_answer(
        answer,
        _metadata(),
        [],
    )

    assert normalized == answer
    assert changes == []


def test_preserves_unrelated_plural_word_actors():
    transcript = (
        "मुझे अगर इसी मॉडल को रिमूव करना है तो मेरे पे एक कमांड है ओ लामा आर।"
    )
    answer = "The AI actors are realistic." + chr(10) + "1. The CLI command is ओ लामा आर, used to remove a model."

    normalized, changes = normalize_verified_cli_command_answer(
        answer,
        _metadata(),
        [_document(transcript)],
    )

    assert "AI actors" in normalized
    assert "**`ollama rm`**" in normalized
    assert len(changes) == 1
