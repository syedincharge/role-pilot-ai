"""LLM judge: is this chunk REAL evidence for the question?"""

import json
from dataclasses import dataclass

import httpx

from app.config import get_settings


class JudgeError(Exception):
    """The judge call failed (HTTP error or bad JSON)."""


@dataclass(frozen=True)
class Verdict:
    relevant: bool
    evidence: str
    reason: str


SYSTEM = (
    "You check resume evidence for a recruiter. Reply ONLY with JSON: "
    '{"relevant": bool, "evidence": str, "reason": str}. '
    "relevant=true only if the text shows the person DID the thing, "
    "not just listed it, studied it, or wrote about it. "
    "The quote must name the specific technology or skill asked about. "  # NEW
    "Related or adjacent skills do not count (e.g. 'cloud' is not 'AWS', "  # NEW
    "'Kubernetes' is not 'AWS', 'Terraform' is not 'deployment'). If unsure, relevant=false. "  # NEW
    'evidence must be an exact quote copied from the text, or "" if not relevant.'
    "Using a system that someone else built or operated is not the same as running it. "
)


QUOTE_NOT_FOUND = "quote not found in chunk"

# Quote marks and ellipses a model likes to wrap or trim a quote with. Stripped
# before matching: they are the model's punctuation, not the resume's text.
_QUOTE_EDGES = "\"'\u2018\u2019\u201c\u201d\u00ab\u00bb .\u2026"


def _normalized(text: str) -> str:
    """Collapse every run of whitespace to one space and fold case.

    A PDF line break lands mid-sentence, so the model's quote is usually the
    same words with different spacing. Comparing raw strings would reject
    honest quotes; comparing words catches invented ones just as well.
    """
    return " ".join(text.split()).casefold()


def quote_is_grounded(chunk: str, evidence: str) -> bool:
    """True when `evidence` really is a quote from `chunk`.

    An empty quote is not grounded: "" is a substring of everything, so letting
    it through would make the guard a no-op for a model that claims relevance
    without citing anything.
    """
    quote = evidence.strip().strip(_QUOTE_EDGES)
    if not quote:
        return False
    return _normalized(quote) in _normalized(chunk)


async def judge(client: httpx.AsyncClient, question: str, chunk: str) -> Verdict:
    s = get_settings()
    resp = await client.post(
        f"{s.openrouter_base_url}/chat/completions",
        headers={"Authorization": f"Bearer {s.openrouter_api_key}"},
        json={
            "model": s.chat_model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Question: {question}\n\nText:\n{chunk}"},
            ],
        },
        timeout=s.chat_timeout_seconds,
    )
    if resp.status_code != 200:
        raise JudgeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    try:
        data = json.loads(resp.json()["choices"][0]["message"]["content"])
    except (KeyError, ValueError) as exc:
        raise JudgeError(f"Bad reply: {resp.text[:200]}") from exc

    verdict = Verdict(
        bool(data.get("relevant")),
        str(data.get("evidence", "")),
        str(data.get("reason", "")),
    )

    # The hallucination guard. The model is told to copy an exact quote; when
    # it paraphrases or invents one instead, the whole "evidence-cited" promise
    # breaks, so a verdict we cannot trace back to the text is demoted to
    # irrelevant rather than shown to the recruiter.
    if verdict.relevant and not quote_is_grounded(chunk, verdict.evidence):
        return Verdict(False, "", QUOTE_NOT_FOUND)
    return verdict
