"""Conservative normalization of verified spoken CLI commands.

This module does not rewrite transcript text or treat video metadata as evidence.
It only normalizes an answer when:
- canonical tool identity is present in video metadata;
- a retrieved, verified transcript passage contains the spoken tool/subcommand form;
- the same passage makes the operation explicit; and
- the answer independently describes that operation.

The output labels the canonical command as a normalization, not a verbatim quote.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from .video_metadata import canonical_video_identifiers


OLLAMA_CLI_REFERENCE = "https://github.com/ollama/ollama/blob/main/docs/cli.mdx"

# This is a source-verified CLI command catalogue, not a generic fuzzy
# replacement dictionary. Each entry binds a spoken form to an operation and
# a documented canonical command. Extend only with an authoritative vendor
# reference and transcript/action gates equivalent to the ones below.
_OLLAMA_RULE = {
    "metadata_identifier": "Ollama",
    "spoken_tool_pattern": re.compile(r"ओ\s*लामा", re.IGNORECASE),
    "commands": (
        {
            "operation": "remove_model",
            "spoken_command_pattern": re.compile(r"ओ\s*लामा\s*आर", re.IGNORECASE),
            "source_action_pattern": re.compile(
                r"(?:मॉडल.{0,80}रिमूव|रिमूव.{0,80}मॉडल)",
                re.IGNORECASE | re.DOTALL,
            ),
            "answer_action_pattern": re.compile(
                r"\b(?:remove|removing|delete|deleting)\b|"
                r"रिमूव|डिलीट|हटाने|हटाना",
                re.IGNORECASE,
            ),
            "answer_command_pattern": re.compile(
                r"ओ\s*लामा|ओलामा|ollama",
                re.IGNORECASE,
            ),
            "canonical_command": "ollama rm",
            "replacement": (
                "**`ollama rm`** — the documented command for removing a model. "
                "The speaker says “R”; this is a normalization to the canonical "
                "CLI syntax, not a verbatim transcript. "
                f"[Ollama CLI reference]({OLLAMA_CLI_REFERENCE})."
            ),
        },
        {
            "operation": "download_model",
            "spoken_command_pattern": re.compile(r"ओ\s*लामा\s*पुल", re.IGNORECASE),
            "source_action_pattern": re.compile(
                r"(?:मॉडल.{0,120}(?:लोकल\s*सिस्टम.{0,40}लाना|लाना)|"
                r"डाउनलोड)",
                re.IGNORECASE | re.DOTALL,
            ),
            "answer_action_pattern": re.compile(
                r"\b(?:download|downloading|pull)\b|डाउनलोड|पुल",
                re.IGNORECASE,
            ),
            "answer_command_pattern": re.compile(
                r"ओ\s*लामा|ओलामा|ollama",
                re.IGNORECASE,
            ),
            "canonical_command": "ollama pull",
            "replacement": (
                "**`ollama pull`** — the documented command for downloading a model. "
                f"[Ollama CLI reference]({OLLAMA_CLI_REFERENCE})."
            ),
        },
    ),
}


def _document_texts(retrieved_results: Sequence[Any] | None) -> list[str]:
    """Extract text only from the verified/retrieved document objects."""
    texts: list[str] = []
    for item in retrieved_results or ():
        document = item[0] if isinstance(item, (tuple, list)) and item else item
        text = getattr(document, "page_content", None)
        if isinstance(text, str) and text.strip():
            normalized = unicodedata.normalize("NFKC", text)
            if normalized not in texts:
                texts.append(normalized)
    return texts


def normalize_verified_cli_command_answer(
    answer: str,
    video_metadata: Mapping[str, Any] | None,
    retrieved_results: Sequence[Any] | None,
) -> tuple[str, list[dict[str, str]]]:
    """Normalize supported spoken CLI forms without misquoting the speaker.

    The transcript remains unchanged. A command is normalized only when its
    spoken form and operation occur in the same retrieved passage, the tool
    name is corroborated by canonical video metadata, and the answer describes
    the same operation. The rendered answer explicitly distinguishes the
    canonical command from the speaker's verbatim wording.
    """
    if not isinstance(answer, str) or not answer.strip():
        return answer, []
    if not isinstance(video_metadata, Mapping):
        return answer, []

    canonical_identifiers = {
        item.casefold()
        for item in canonical_video_identifiers(video_metadata)
    }
    if _OLLAMA_RULE["metadata_identifier"].casefold() not in canonical_identifiers:
        return answer, []

    source_texts = _document_texts(retrieved_results)
    if not source_texts:
        return answer, []

    # Some providers or terminal encodings may render a cross-script tool
    # name incorrectly. The answer must still frame the matching line as a
    # CLI/command statement; the tool identity itself is established by the
    # metadata plus the verifier-supported transcript passage.
    if not re.search(r"\\b(?:cli|command|commands)\\b", answer, re.IGNORECASE):
        return answer, []

    lines = answer.splitlines()
    normalizations: list[dict[str, str]] = []

    for command in _OLLAMA_RULE["commands"]:
        # Require the tool and subcommand form plus the operation's meaning in
        # one retrieved passage. Do not infer "rm" from an isolated spoken "R".
        source_supported = any(
            _OLLAMA_RULE["spoken_tool_pattern"].search(source_text)
            and command["spoken_command_pattern"].search(source_text)
            and command["source_action_pattern"].search(source_text)
            for source_text in source_texts
        )
        if not source_supported:
            continue

        for index, line in enumerate(lines):
            if command["answer_action_pattern"].search(line):
                prefix_match = re.match(r"^(\s*(?:\d+[.)]\s*|[-*]\s*)?)", line)
                prefix = prefix_match.group(1) if prefix_match else ""
                lines[index] = prefix + command["replacement"]
                normalizations.append({
                    "operation": command["operation"],
                    "spoken_form": (
                        "ओ लामा आर"
                        if command["operation"] == "remove_model"
                        else "ओ लामा पुल"
                    ),
                    "canonical_command": command["canonical_command"],
                    "reference_url": OLLAMA_CLI_REFERENCE,
                    "transcript_rewritten": "false",
                    "verbatim_quote": "false",
                })
                break

    if not normalizations:
        return answer, []

    return "\n".join(lines), normalizations
