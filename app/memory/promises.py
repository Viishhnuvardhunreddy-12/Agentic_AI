"""The chat model must not promise to remember something that nobody saved.

Seen on the laptop (29 Dec 2026): "please keep my name as viishhnu ..." wasn't recognised as a
memory request, and the chat model answered "I'll keep your name in any future communications".
Nothing was saved, and the next chat didn't know the name. The prompt already forbade such
promises; a 4B model makes them anyway. So code takes the promise out of the reply before it is
shown or spoken, and says what is true.
"""

from __future__ import annotations

import re

NOT_SAVED_NOTE = "I haven't saved this for new chats. To keep it, say: remember that."

_LATER = (r"(?:from\s+now\s+on|going\s+forward|next\s+time|"
          r"(?:in|for)\s+(?:(?:any|all|the|your|our|every)\s+)*(?:future|upcoming|later|new|next)\b)")
_WILL = r"\bI(?:\s+will|\s+shall|['’]ll|\s+have|['’]ve)\s+(?:(?:now|always|also|be\s+sure\s+to|make\s+sure\s+(?:to|I))\s+)*"
_PROMISES = [re.compile(p, re.I) for p in (
    # "I'll remember that", "I've saved your name", "I have noted that down"
    _WILL + r"(?:remember(?:ed)?|saved?|stored?|memori[sz]ed?|noted?|recorded?)\s+(?:down\s+)?(?:that|this|it|you|your|these|both)\b",
    # "I'll keep your name as X", "I'll use this in future emails"
    _WILL + r"(?:keep|use|address|call)\b.*\b" + _LATER,
    _WILL + r"(?:keep|kept)\s+your\s+.*\bas\b",
    r"\byour\s+.*\b(?:has|have|is|are)\s+(?:been\s+|now\s+)*(?:saved|stored|remembered|noted)\b",
    r"याद\s+रख(?:ूँगा|ूंगा|ूँगी|ूंगी|ेंगे|\s+लिया)|\byaad\s+rakh(?:unga|ungi|enge|\s+liya)\b",
)]


def promises_to_remember(sentence: str) -> bool:
    """True for a sentence that says something was saved, or will be known later."""
    return any(p.search(sentence) for p in _PROMISES)
