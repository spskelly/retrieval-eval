"""the single llm boundary. everything llm-shaped goes through a
complete(prompt) -> text function so tests can inject fakes and the score
pipeline never imports anthropic."""
from __future__ import annotations

from typing import Callable


def extract_json(text: str) -> str:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"no json object found in reply: {text[:120]!r}")
    return text[start:end + 1]


def anthropic_complete(model: str) -> Callable[[str], str]:
    try:
        import anthropic
    except ImportError as exc:
        raise RuntimeError(
            "llm features need the optional extra: pip install retrieval-eval[llm]"
        ) from exc
    client = anthropic.Anthropic()

    def complete(prompt: str) -> str:
        resp = client.messages.create(
            model=model, max_tokens=1024,
            messages=[{"role": "user", "content": prompt}])
        return resp.content[0].text

    return complete
