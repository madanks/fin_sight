"""Check the [n] citations in a model answer against the passages it was shown."""

from __future__ import annotations

import re

# Matches [1], [2][3] (as separate matches) and [1, 2] / [1,2].
_CITATION_RE = re.compile(r"[ \t]*\[(\d+(?:\s*,\s*\d+)*)\]")


def check_citations(answer: str, passage_count: int) -> tuple[str, list[int]]:
    """Return (cleaned answer, cited passage numbers in order of first use).

    A number is valid only if it points at one of the ``passage_count``
    passages the model was given. Invalid numbers are removed from the text,
    and a marker left with no valid number disappears entirely, so the reader
    never sees a citation for something the model did not see.
    """
    cited: list[int] = []

    def fix(match: re.Match[str]) -> str:
        numbers = [int(n) for n in re.split(r"\s*,\s*", match.group(1))]
        valid = [n for n in numbers if 1 <= n <= passage_count]
        for n in valid:
            if n not in cited:
                cited.append(n)
        if not valid:
            return ""
        lead = match.group(0)[: match.group(0).index("[")]  # keep original spacing
        return f"{lead}[{', '.join(map(str, valid))}]"

    return _CITATION_RE.sub(fix, answer), cited
