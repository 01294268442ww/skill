"""脱敏与动作规范化工具 (Stage 1 v3)。

所有入盘审计记录、跨进程动作事实及重试反馈均须先脱敏再截断, 避免凭据/PII 落盘。
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

MAX_PARAM_DEPTH = 2
MAX_PARAM_ITEMS = 16
MAX_PARAM_STR_LEN = 64
MAX_LIST_ITEMS = 8
MAX_TARGET_LEN = 128

_SENSITIVE_SUBSTRINGS = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "credential",
    "email",
    "phone",
    "address",
    "ssn",
    "cvv",
    "cookie",
    "session",
    "bearer",
    "username",
    "user_name",
    "first_name",
    "last_name",
    "full_name",
    "person",
    "authorization",
    "oauth",
    "description",
)

_SENSITIVE_TOKENS = frozenset({
    "auth",
    "mail",
    "card",
    "body",
    "message",
    "messages",
    "content",
    "note",
    "notes",
    "text",
    "answer",
    "query",
    "bio",
    "sender",
    "recipient",
    "recipients",
    "password",
    "passwd",
    "secret",
    "token",
    "credential",
    "credentials",
    "email",
    "emails",
    "phone",
    "address",
    "ssn",
    "cvv",
    "cookie",
    "cookies",
    "session",
    "bearer",
    "username",
    "person",
    "description",
    "to",
    "cc",
    "bcc",
})

_KEY_SPLIT_RE = re.compile(r"[^a-z0-9]+")

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b")
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().\-]{7,}\d)(?!\w)")
_KV_SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|secret|api_key|apikey|access_token|token|authorization|cookie)\b(\s*[:=]\s*)(['\"]?)([^'\"\s,;}{]+)\3"
)

_SENSITIVE_PATTERNS = (_EMAIL_RE, _SK_KEY_RE, _BEARER_RE, _JWT_RE, _PHONE_RE)

# 纯数字/时间戳/ID 类短字符串不应误触发电话脱敏 (如 "2023-05-18 12:00:00")
_ISO_DATE_SPAN_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?\b")


def _phone_matches_real(text: str) -> list[tuple[int, int]]:
    iso_spans = [m.span() for m in _ISO_DATE_SPAN_RE.finditer(text)]
    hits: list[tuple[int, int]] = []
    for m in _PHONE_RE.finditer(text):
        s, e = m.span()
        if any(s < ie and e > is_ for is_, ie in iso_spans):
            continue
        if sum(ch.isdigit() for ch in m.group(0)) >= 10:
            hits.append((s, e))
    return hits


def is_sensitive_key(key: str) -> bool:
    k = str(key).lower().strip()
    if not k:
        return False
    if any(sub in k for sub in _SENSITIVE_SUBSTRINGS):
        return True
    parts = {p for p in _KEY_SPLIT_RE.split(k) if p}
    return bool(parts & _SENSITIVE_TOKENS)


def _scrub_phones(text: str) -> str:
    hits = _phone_matches_real(text)
    if not hits:
        return text
    out: list[str] = []
    pos = 0
    for s, e in hits:
        out.append(text[pos:s])
        out.append("<PHONE_REDACTED>")
        pos = e
    out.append(text[pos:])
    return "".join(out)


def scrub_string(val: str) -> str:
    """对文本执行正则脱敏 (不截断)。"""
    s = str(val)
    s = _BEARER_RE.sub("Bearer <REDACTED>", s)
    s = _JWT_RE.sub("<JWT_REDACTED>", s)
    s = _SK_KEY_RE.sub("<KEY_REDACTED>", s)
    s = _EMAIL_RE.sub("<EMAIL_REDACTED>", s)
    s = _KV_SECRET_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}<REDACTED>{m.group(3)}", s)
    s = _scrub_phones(s)
    return s


def contains_sensitive_info(text: str) -> bool:
    """检查文本是否包含邮箱、密钥、Bearer、JWT 或电话号码等敏感字面量。"""
    s = str(text or "")
    if _EMAIL_RE.search(s) or _SK_KEY_RE.search(s) or _BEARER_RE.search(s) or _JWT_RE.search(s):
        return True
    return bool(_phone_matches_real(s))


def _sanitize_scalar_or_nested(val: Any, *, depth: int) -> Any:
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else "<NONFINITE>"
    if isinstance(val, str):
        if len(val) > MAX_PARAM_STR_LEN:
            return "<TEXT_REDACTED>"
        scrubbed = scrub_string(val)
        if len(scrubbed) > MAX_PARAM_STR_LEN:
            return "<TEXT_REDACTED>"
        return scrubbed
    if isinstance(val, dict):
        if depth >= MAX_PARAM_DEPTH:
            return "<NESTED_REDACTED>"
        return _sanitize_dict(val, depth=depth + 1)
    if isinstance(val, (list, tuple)):
        if depth >= MAX_PARAM_DEPTH:
            return "<LIST_REDACTED>"
        return [_sanitize_scalar_or_nested(item, depth=depth + 1) for item in list(val)[:MAX_LIST_ITEMS]]
    return _sanitize_scalar_or_nested(str(val), depth=depth)


def _sanitize_dict(raw: dict[Any, Any], *, depth: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    items = sorted(((str(k), v) for k, v in raw.items()), key=lambda kv: kv[0])
    for key, val in items[:MAX_PARAM_ITEMS]:
        if is_sensitive_key(key):
            out[key] = "<REDACTED>"
        else:
            out[key] = _sanitize_scalar_or_nested(val, depth=depth)
    if len(items) > MAX_PARAM_ITEMS:
        out["__truncated__"] = len(items) - MAX_PARAM_ITEMS
    return out


def sanitize_params(raw: Any) -> dict[str, Any]:
    """将任意动作参数字典脱敏为可 JSON 序列化的受限白名单字典。"""
    if not isinstance(raw, dict):
        return {}
    return _sanitize_dict(raw, depth=1)


def sanitize_target(val: Any) -> str:
    """脱敏动作目标标识 (如资源路径或对象类型/槽位)。"""
    if val is None:
        return ""
    scrubbed = scrub_string(str(val).strip())
    if len(scrubbed) > MAX_TARGET_LEN:
        return scrubbed[:MAX_TARGET_LEN]
    return scrubbed


def sanitize_text(val: Any, max_len: int = 300) -> str:
    """先脱敏再截断文本, 禁止以截断替代脱敏。"""
    scrubbed = scrub_string(str(val or ""))
    if max_len <= 0:
        return ""
    return scrubbed[:max_len]


def canonical_action_key(attempt: Any) -> tuple[str, str, str]:
    """规范化动作键: (op, target, sorted JSON params)。"""
    op = str(getattr(attempt, "op", "")).strip()
    target = sanitize_target(getattr(attempt, "target", ""))
    params = sanitize_params(getattr(attempt, "params", {}))
    params_json = json.dumps(params, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return (op, target, params_json)
