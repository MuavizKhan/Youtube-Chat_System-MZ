"""Deterministic cleanup for incomplete answer presentation artifacts.

This module changes only presentation syntax. It does not rewrite factual claims,
select evidence, validate citations, or generate timestamps.
"""

from __future__ import annotations

import re


_EMPTY_BOLD = re.compile(r"(?<!\*)\*\*[ \t\u00a0]*\*\*(?!\*)")
_EMPTY_UNDERSCORE_BOLD = re.compile(r"(?<!_)__(?:[ \t\u00a0])*__(?!_)")
_EMPTY_ITALIC = re.compile(r"(?<!\*)\*[ \t\u00a0]+\*(?!\*)")
_EMPTY_UNDERSCORE_ITALIC = re.compile(r"(?<!_)_(?:[ \t\u00a0])+_(?!_)")
_EMPTY_TIME_INTRODUCER = re.compile(
    r"\b(?:from\s+about|about|around|approximately|roughly)\s*(?=[,.;:!?])",
    re.IGNORECASE,
)
_SPACE_BEFORE_PUNCTUATION = re.compile(r"[ \t]+([,.;:!?])")
_REPEATED_INLINE_WHITESPACE = re.compile(r"(?<=\S)[ \t]{2,}(?=\S)")
_NUMBERED_ITEM = re.compile(
    r"^(?P<indent>[ \t]*)(?P<number>\d+)(?P<marker>[.)])[ \t]+(?P<body>.*)$"
)
_LIST_LEAD_IN = re.compile(
    r"\b(?:includes?|including|such as|are as follows)\s*:?[ \t]*$",
    re.IGNORECASE,
)


def _lift_numbered_list_leadin(lines: list[str]) -> list[str]:
    """Turn a numbered list's dangling introductory item into a lead-in heading."""
    index = 0
    while index + 1 < len(lines):
        first = _NUMBERED_ITEM.match(lines[index])
        second = _NUMBERED_ITEM.match(lines[index + 1])
        if (
            first is None
            or second is None
            or first.group("number") != "1"
            or second.group("number") != "2"
            or first.group("indent") != second.group("indent")
            or first.group("marker") != second.group("marker")
            or not _LIST_LEAD_IN.search(first.group("body").rstrip())
        ):
            index += 1
            continue

        intro = first.group("body").rstrip().rstrip(":;, ")
        replacement = [f"{first.group('indent')}{intro}:"]
        expected_number = 2
        cursor = index + 1
        while cursor < len(lines):
            item = _NUMBERED_ITEM.match(lines[cursor])
            if (
                item is None
                or item.group("indent") != first.group("indent")
                or item.group("marker") != first.group("marker")
                or item.group("number") != str(expected_number)
            ):
                break
            replacement.append(
                f"{item.group('indent')}{expected_number - 1}"
                f"{item.group('marker')} {item.group('body')}"
            )
            expected_number += 1
            cursor += 1

        if len(replacement) > 1:
            lines = lines[:index] + replacement + lines[cursor:]
            index += len(replacement)
        else:
            index += 1

    return lines


def sanitize_answer_formatting(answer: str | None) -> str | None:
    """Remove empty emphasis placeholders and repair a dangling numbered-list lead-in.

    Factual wording is retained. The only structural transformation lifts a
    first numbered item ending in a clear list introducer (for example,
    "includes") into a colon-terminated lead-in and renumbers its child items.
    """
    if not isinstance(answer, str) or not answer:
        return answer

    cleaned = _EMPTY_BOLD.sub("", answer)
    cleaned = _EMPTY_UNDERSCORE_BOLD.sub("", cleaned)
    cleaned = _EMPTY_ITALIC.sub("", cleaned)
    cleaned = _EMPTY_UNDERSCORE_ITALIC.sub("", cleaned)
    cleaned = _EMPTY_TIME_INTRODUCER.sub("", cleaned)
    cleaned = _REPEATED_INLINE_WHITESPACE.sub(" ", cleaned)
    cleaned = _SPACE_BEFORE_PUNCTUATION.sub(r"\1", cleaned)
    lines = _lift_numbered_list_leadin(cleaned.splitlines())
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()
