import re
from typing import List


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    return re.sub(r"\s+", " ", text)


def tokenize(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    return re.findall(r"\w+(?:'\w+)?|[.,!?;]", text)


def detokenize(tokens: List[str]) -> str:
    return " ".join(tokens) if tokens else ""
