# src/harmonizer/validation/post_llm.py
from __future__ import annotations

from typing import List, Tuple
import re

Decision = str  # "ACCEPT" | "FLAG" | "REJECT"


def post_llm_validate(packet: HarmonizePacket, raw_out: str) -> Tuple[Decision, str, List[str]]:
    """
    Post-LLM Validation Layer (deterministic).
    Returns: (decision, validated_output, reasons)
    """
    reasons: List[str] = []
    out = normalize_output(raw_out)

    # 0) Missing resolved content (guardrail)
    if not (packet.original_content or "").strip():
        return "REJECT", "", ["missing resolved content"]

    # 1) Empty output
    if not out.strip():
        return "REJECT", out, ["empty output"]

    # 2) Output-only policy (reject only if meta text was introduced)
    lowered_out = out.lower()
    lowered_orig = (packet.original_content or "").lower()
    banned = ["as an ai", "explanation", "i rewrote", "here is", "rewritten content"]
    introduced = [b for b in banned if (b in lowered_out and b not in lowered_orig)]
    if introduced:
        return "REJECT", out, ["output-only policy violated"]

    # 3) Length bounds (hard)
    if not LengthWithinBounds(packet, out):
        return "REJECT", out, ["length out of bounds"]

    # 4) Fenced code blocks preservation (hard, recommended for markdown tech docs)
    if not FencedCodeBlocksPreserved(packet.original_content, out):
        return "REJECT", out, ["fenced code blocks changed/removed"]

    # 5) Code entity preservation (hard, only if provided)
    entities = (packet.aligned_context.get("code_entities") or [])
    if isinstance(entities, list) and entities:
        for e in entities:
            if isinstance(e, str) and e.strip() and e not in out:
                return "REJECT", out, ["code entity preservation violation"]

    # 6) Risk heuristics -> FLAG (soft)
    risk = False

    # 6.1 Numeric change risk
    orig_nums = sorted(re.findall(r"\b\d+(?:\.\d+)?\b", packet.original_content))
    out_nums = sorted(re.findall(r"\b\d+(?:\.\d+)?\b", out))
    if orig_nums != out_nums:
        risk = True
        reasons.append("unexpected numeric change risk")

    # 6.2 Negation flip risk (very lightweight heuristic)
    neg_markers = [" not ", "n't ", " no ", " never "]
    o = " " + packet.original_content.lower() + " "
    n = " " + out.lower() + " "
    if sum(o.count(m) for m in neg_markers) != sum(n.count(m) for m in neg_markers):
        risk = True
        reasons.append("negation flip risk")

    return ("FLAG" if risk else "ACCEPT"), out, reasons


def LengthWithinBounds(packet: HarmonizePacket, out: str) -> bool:
    """
    Returns True iff output length is within ratio bounds of original content.
    """
    lo = float(packet.constraints.get("min_length_ratio", 0.3))
    hi = float(packet.constraints.get("max_length_ratio", 3.0))

    orig = (packet.original_content or "").strip()
    out_s = (out or "").strip()

    if not orig or not out_s:
        return False

    ratio = len(out_s) / max(1, len(orig))
    return lo <= ratio <= hi


def FencedCodeBlocksPreserved(original: str, out: str) -> bool:
    """
    Ensures markdown fenced code blocks count is preserved.
    This is a strict safeguard against dropping large code regions.
    """
    orig_fences = len(re.findall(r"^```", original or "", flags=re.MULTILINE))
    out_fences = len(re.findall(r"^```", out or "", flags=re.MULTILINE))
    return orig_fences == out_fences


def normalize_output(raw_out: str) -> str:
    """
    Normalizes output deterministically: strips leading/trailing whitespace.
    You can add any other deterministic normalization rules here.
    """
    if raw_out is None:
        return ""
    return raw_out.strip() + "\n"
