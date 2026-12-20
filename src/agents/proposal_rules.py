"""Answer checks shared by the specialists that can *propose* changes (Portfolio, Goals)."""

from __future__ import annotations

import re

WAITING_NOTE = (
    "**Nothing has been saved yet.** Review the change below and choose Approve or Reject."
)

PRICE_CLAIM = re.compile(r"\$\s?\d")

# "I've added", "I have saved", "has been removed", "is now saved" ...: the agent can only
# propose, so any of these is untrue and the text is replaced.
CLAIMS_SAVED = re.compile(
    r"\b(i('ve| have)?|we('ve| have)?)\s+(just\s+)?(added|saved|updated|removed|changed|deleted)\b"
    r"|\b(has|have) been (added|saved|updated|removed|changed|deleted)\b"
    r"|\b(is|are) now (in|saved|added|removed)\b",
    re.I,
)
