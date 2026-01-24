from __future__ import annotations

import os
import json
import time
import uuid
import hashlib
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, Iterator, List, Optional, Tuple, Literal
import re
import requests
import random
from typing import Dict, Tuple, Any, Optional
import time
import random
import requests


print("[LLMAdapter.call] entered")


Decision = Literal["ACCEPT", "FLAG", "REJECT"]


# -----------------------------
# Data structures
# -----------------------------
@dataclass
class LedgerEntry:
    artifact_id: str
    artifact_type: str
    source_language: str
    target_language: str
    original_content: str
    aligned_context: Dict[str, Any] = field(default_factory=dict)
    terminology: Dict[str, str] = field(default_factory=dict)
    constraints: Dict[str, Any] = field(default_factory=dict)
    ledger_snapshot_id: str = "unknown"
    packet_version: str = "v1"
    prompt_template_id: str = "harmonize_template_v1"


@dataclass
class HarmonizePacket:
    artifact_id: str
    artifact_type: str
    source_language: str
    target_language: str
    original_content: str
    aligned_context: Dict[str, Any]
    terminology: Dict[str, str]
    constraints: Dict[str, Any]
    ledger_snapshot_id: str
    packet_version: str
    prompt_template_id: str




@dataclass
class TraceRecord:
    artifact_id: str
    request_id: str
    operation: str
    decision: Decision
    reasons: List[str]
    model_id: str
    timestamp: str
    latency_ms: int
    input_hash: str
    prompt_hash: str
    constraints_hash: str
    output_hash: str
    packet_version: str
    prompt_template_id: str
    ledger_snapshot_id: str
    finish_reason: str
    usage: Dict[str, Any]
    dry_run: bool



@dataclass
class HarmonizeResult:
    decision: Decision
    harmonized_content: str
    trace: TraceRecord


# -----------------------------
# Prompt template (STATIC)
# -----------------------------
HARMONIZE_PROMPT_TEMPLATE = """You are a controlled documentation harmonization system.

Rules:
- Do NOT add new information.
- Do NOT remove meaning.
- Do NOT infer missing details.
- Use ONLY the provided terminology mappings when relevant.
- Follow the given constraints strictly.
- Output ONLY the rewritten content (no explanations, no headings).

Aligned Context:
{aligned_context}

Terminology Mappings:
{terminology}

Constraints:
{constraints}

Original Content:
{original_content}

Rewritten Content:
"""


# -----------------------------
# Utilities
# -----------------------------
def _iso_utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return _sha256_str(payload)


def _new_request_id() -> str:
    return f"req_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"


def normalize_output(text: str) -> str:
    t = (text or "").strip().replace("\r\n", "\n").replace("\r", "\n")
    return t


# -----------------------------
# Packet + prompt
# -----------------------------
def build_packet(entry: LedgerEntry) -> HarmonizePacket:
    return HarmonizePacket(
        artifact_id=entry.artifact_id,
        artifact_type=entry.artifact_type,
        source_language=entry.source_language,
        target_language=entry.target_language,
        original_content=entry.original_content,
        aligned_context=entry.aligned_context or {},
        terminology=entry.terminology or {},
        constraints=entry.constraints or {},
        ledger_snapshot_id=entry.ledger_snapshot_id,
        packet_version=entry.packet_version,
        prompt_template_id=entry.prompt_template_id,
    )


def render_prompt(packet: HarmonizePacket) -> str:
    return HARMONIZE_PROMPT_TEMPLATE.format(
        aligned_context=json.dumps(packet.aligned_context, ensure_ascii=False, indent=2),
        terminology=json.dumps(packet.terminology, ensure_ascii=False, indent=2),
        constraints=json.dumps(packet.constraints, ensure_ascii=False, indent=2),
        original_content=packet.original_content,
    )


# -----------------------------
# LLM Adapter (OpenAI-compatible HTTP)
# -----------------------------
class LLMAdapter:
    def __init__(self, allow_missing_env: bool = False):
        self.base = os.environ.get("LLM_API_BASE", "").strip()
        self.key = os.environ.get("LLM_API_KEY", "").strip()
        self.model = os.environ.get("LLM_MODEL", "").strip()

        if not allow_missing_env and (not self.base or not self.key or not self.model):
            raise RuntimeError("Missing LLM config. Set LLM_API_BASE, LLM_API_KEY, LLM_MODEL.")

        # defaults (optional)
        self.temperature = float(os.environ.get("LLM_TEMPERATURE", "0.0"))
        self.max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "2500"))


    @property
    def identifier(self) -> str:
        return self.model

    def call(self, prompt: str) -> Tuple[str, str, Dict[str, Any]]:
        url = f"{self.base}/chat/completions"
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}

        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": "You follow instructions exactly."},
                {"role": "user", "content": prompt},
            ],
        }

        last_status: Optional[int] = None
        last_body: str = ""
        last_err: Optional[Exception] = None

        for attempt in range(1, 5):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=120)
                last_status = resp.status_code
                last_body = resp.text[:2000]

                # retryable statuses
                if last_status in (429, 500, 502, 503, 504):
                    sleep_s = (2 ** attempt) + random.random()
                    time.sleep(sleep_s)
                    continue

                resp.raise_for_status()
                data = resp.json()

                choice = data["choices"][0]
                text = choice["message"]["content"]
                finish_reason = choice.get("finish_reason", "")
                usage = data.get("usage", {})

                return text, finish_reason, usage

            except Exception as e:
                last_err = e
                sleep_s = (2 ** attempt) + random.random()
                time.sleep(sleep_s)

        raise RuntimeError(
            f"LLM call failed after retries. last_status={last_status} last_body={last_body!r} last_err={last_err}"
        )







# -----------------------------
# Post-LLM Validation (deterministic)
# -----------------------------
def post_llm_validate(packet: HarmonizePacket, raw_out: str) -> Tuple[Decision, str, List[str]]:
    reasons: List[str] = []
    out = normalize_output(raw_out)

    if not out:
        return "REJECT", out, ["empty output"]

    lowered_out = out.lower()
    lowered_orig = (packet.original_content or "").lower()

    banned = ["as an ai", "explanation", "i rewrote", "here is", "rewritten content"]

    introduced = [b for b in banned if (b in lowered_out and b not in lowered_orig)]
    if introduced:
        return "REJECT", out, ["output-only policy violated"]
    else:    
        return "ACCEPT", out, []


# -----------------------------
# Persistence / audit
# -----------------------------
def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def persist_harmonized_artifact(out_dir: str, artifact_id: str, content: str) -> str:
    _ensure_dir(out_dir)
    path = os.path.join(out_dir, f"{artifact_id}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


def log_audit(audit_path: str, trace: TraceRecord) -> None:
    _ensure_dir(os.path.dirname(audit_path))
    with open(audit_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(trace), ensure_ascii=False) + "\n")


# -----------------------------
# Ledger reader (.jsonl)
# -----------------------------
def iter_ledger_jsonl(path: str) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise RuntimeError(f"Invalid JSON on line {line_no} of {path}") from e


def map_ledger_row_to_entry(row: Dict[str, Any]) -> LedgerEntry:
    src = row.get("source") or {}
    final = row.get("final") or {}
    chosen = (final.get("chosen_target") or {})

    repo = src.get("repo", "unknown")
    src_lang = src.get("language", "unknown")
    tgt_lang = row.get("target_lang") or chosen.get("language") or "unknown"

    # Build stable artifact_id
    path = chosen.get("path") or src.get("path") or "unknown_path"
    seg = chosen.get("segment_id", src.get("segment_id", "na"))
    artifact_id = f"{repo}__{path}__seg{seg}__{src_lang}_to_{tgt_lang}"
    artifact_id = artifact_id.replace("\\", "_").replace("/", "_").replace(" ", "_")

    # Resolve target content (this is what we harmonize)
    repo_root = os.environ.get("FASTAPI_REPO_PATH", "")
    tgt_title = chosen.get("title")
    tgt_level = chosen.get("level")
    tgt_ct = chosen.get("content_type") or src.get("content_type") or "segment"

    original_content = ""
    if repo_root:
        original_content = resolve_content_from_repo(
            repo_root=repo_root,
            rel_path=path,
            content_type=tgt_ct,
            title=tgt_title,
            level=tgt_level,
        )

    aligned_context = {
        "source_ref": src,
        "chosen_target_ref": chosen,
        # Useful context: source English section (optional)
        "source_text_available": False,
    }

    # Optionally also resolve source content for context (not harmonized)
    if repo_root and src.get("path"):
        source_text = resolve_content_from_repo(
            repo_root=repo_root,
            rel_path=src.get("path"),
            content_type=src.get("content_type"),
            title=src.get("title"),
            level=src.get("level"),
        )
        if source_text:
            aligned_context["source_text_available"] = True
            aligned_context["source_text"] = source_text

    return LedgerEntry(
        artifact_id=artifact_id,
        artifact_type=str(src.get("content_type") or "segment"),
        source_language=str(src_lang),
        target_language=str(tgt_lang),
        original_content=str(original_content),  # <-- now non-empty if file exists
        aligned_context=aligned_context,
        terminology=row.get("terminology") or {},
        constraints=row.get("constraints") or {"min_length_ratio": 0.3, "max_length_ratio": 3.0},
        ledger_snapshot_id=str(row.get("ledger_snapshot_id") or "unknown"),
    )




# -----------------------------
# Harmonize single entry
# -----------------------------
def harmonize_one(entry: LedgerEntry, adapter: Optional[LLMAdapter], dry_run: bool) -> HarmonizeResult:
    packet = build_packet(entry)
    prompt = render_prompt(packet)

    request_id = _new_request_id()
    t0 = time.time()

    finish_reason = ""
    usage = {}

    if dry_run:
        # Dry-run strategy: keep semantics stable by using original content as "output"
        raw = packet.original_content
        model_id = "dry_run"
    else:
        assert adapter is not None
        res = adapter.call(prompt)
        if res is None:
            raise RuntimeError("adapter.call(prompt) returned None (check return paths)")
        raw, finish_reason, usage = res
        model_id = adapter.identifier

    t1 = time.time()

    # Hard reject if model output was truncated by token limit
    if (not dry_run) and (finish_reason == "length"):
        decision = "REJECT"
        validated = normalize_output(raw)  # keep what we got for inspection
        reasons = ["truncated_output (finish_reason=length)"]
    else:
        decision, validated, reasons = post_llm_validate(packet, raw)


    trace = TraceRecord(
        artifact_id=packet.artifact_id,
        request_id=request_id,
        operation="harmonize",
        decision=decision,
        reasons=reasons,
        model_id=model_id,
        timestamp=_iso_utc_now(),
        latency_ms=int((t1 - t0) * 1000),
        input_hash=_sha256_json(asdict(packet)),
        prompt_hash=_sha256_str(prompt),
        constraints_hash=_sha256_json(packet.constraints),
        output_hash=_sha256_str(validated),
        packet_version=packet.packet_version,
        prompt_template_id=packet.prompt_template_id,
        ledger_snapshot_id=packet.ledger_snapshot_id,
        finish_reason=finish_reason,
        usage=usage,
        dry_run=dry_run,
        
    )

    return HarmonizeResult(decision=decision, harmonized_content=validated, trace=trace)


def load_segments_index(segments_jsonl_path: str) -> Dict[tuple, Dict[str, Any]]:
    """
    Builds an in-memory index for fast lookups.
    Key: (repo, path, language, segment_id)
    Value: full segment row (must include 'content' or equivalent)
    """
    idx: Dict[tuple, Dict[str, Any]] = {}
    for row in iter_ledger_jsonl(segments_jsonl_path):
        repo = row.get("repo")
        path = row.get("path")
        lang = row.get("language")
        seg = row.get("segment_id")
        if repo is None or path is None or lang is None or seg is None:
            continue
        idx[(repo, path, lang, int(seg))] = row
    return idx


def get_segment_content(
    idx: Dict[tuple, Dict[str, Any]],
    repo: str,
    path: str,
    lang: str,
    seg_id: int,
) -> str:
    row = idx.get((repo, path, lang, int(seg_id)))
    if not row:
        return ""
    return row.get("content") or row.get("text") or row.get("body") or ""


# -----------------------------
# Batch runner
# -----------------------------
   

def run_harmonizer_batch(
    ledger_jsonl_path: str,
    out_dir: str,
    dry_run: bool = True,
    limit: Optional[int] = None,
    segments_jsonl_path: Optional[str] = None,
) -> Dict[str, int]:

    _ensure_dir(out_dir)
    harmonized_dir = os.path.join(out_dir, "harmonized")
    rejected_dir = os.path.join(out_dir, "rejected")   # NEW
    audit_path = os.path.join(out_dir, "audit_log.jsonl")

    adapter = None if dry_run else LLMAdapter()

    counts = {"ACCEPT": 0, "FLAG": 0, "REJECT": 0, "TOTAL": 0}

    for i, row in enumerate(iter_ledger_jsonl(ledger_jsonl_path), start=1):
        if limit is not None and i > limit:
            break

        entry = map_ledger_row_to_entry(row)
        res = harmonize_one(entry, adapter=adapter, dry_run=dry_run)

        counts["TOTAL"] += 1
        counts[res.decision] += 1

        log_audit(audit_path, res.trace)

        if res.decision != "REJECT":
            persist_harmonized_artifact(harmonized_dir, entry.artifact_id, res.harmonized_content)
        else:
            # NEW: keep rejected outputs for debugging
            persist_harmonized_artifact(rejected_dir, entry.artifact_id, res.harmonized_content)

    return counts


import re
from pathlib import Path

def _read_text_file(repo_root: str, rel_path: str) -> str:
    p = Path(repo_root) / rel_path
    if not p.exists():
        return ""
    try:
        return p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # fallback common in some repos
        return p.read_text(encoding="utf-8", errors="ignore")


def _normalize_title_for_match(title: str) -> str:
    """
    FastAPI docs titles may include anchors like: 'Static Files { #static-files }'
    We try to match both the visible title and the anchor.
    """
    t = (title or "").strip()
    # Extract anchor if present: { #static-files }
    m = re.search(r"\{\s*#([A-Za-z0-9\-_]+)\s*\}", t)
    anchor = m.group(1) if m else ""
    # Remove {...} from title for plain heading match
    plain = re.sub(r"\{[^}]*\}", "", t).strip()
    return plain, anchor


def _extract_markdown_section(md: str, title: str, level: int) -> str:
    """
    Extract a markdown section by heading title and level.
    If not found, return full doc as fallback.
    """
    if not md:
        return ""

    plain_title, anchor = _normalize_title_for_match(title)

    lines = md.splitlines()
    start = None

    # Determine heading marker for the level (#, ##, ###)
    if level is None:
        level = 1
    level = int(level)
    heading_prefix = "#" * max(1, min(level, 6))

    # Find start line:
    for i, line in enumerate(lines):
        # match heading with same level
        if line.startswith(heading_prefix + " "):
            # Accept if title matches (plain) OR anchor appears in line
            if plain_title and plain_title.lower() in line.lower():
                start = i
                break
            if anchor and anchor.lower() in line.lower():
                start = i
                break

    if start is None:
        # Fallback: if cannot locate section, return whole file
        return md.strip()

    # Find end line: next heading of same or higher level
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j].startswith("#"):
            hashes = len(lines[j]) - len(lines[j].lstrip("#"))
            if hashes <= level:
                end = j
                break

    return "\n".join(lines[start:end]).strip()


def resolve_content_from_repo(repo_root: str, rel_path: str, content_type: str, title: str, level: int) -> str:
    """
    Resolve text for an artifact referenced by (path, title, level).
    - If full_doc -> return full file
    - If section -> extract section from markdown by heading
    """
    raw = _read_text_file(repo_root, rel_path)
    if not raw:
        return ""

    ct = (content_type or "").lower()
    if ct == "full_doc" or level is None or title is None:
        return raw.strip()

    # For markdown sections, extract
    if rel_path.lower().endswith((".md", ".markdown", ".mdx")):
        return _extract_markdown_section(raw, title=title or "", level=level)

    # Fallback for non-markdown
    return raw.strip()

