"""AppWorld 子进程 Worker (由 /root/ww/envs/appworld_env/bin/python 运行)。

与主 uv 环境隔离依赖及 freezegun; 协议 JSON 独占原始 stdout, AppWorld 输出全部重定向至 stderr。
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tokenize
from typing import Any
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import uuid4

_PROTO_OUT = sys.stdout
sys.stdout = sys.stderr

WORLD_SEED = 100
_WRITE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
_AUTH_APIS = {
    "login", "logout", "refresh_token", "show_account_passwords", "show_account_access_tokens",
    "send_verification_code",
}

# 与 cegis_skill/sanitize.py 对齐的内联脱敏规则 (worker 独立运行在 appworld_env, 不依赖主包 import)
_SENSITIVE_SUBSTRINGS = (
    "password", "passwd", "secret", "token", "api_key", "apikey", "credential",
    "email", "phone", "address", "ssn", "cvv", "cookie", "session", "bearer",
    "username", "user_name", "first_name", "last_name", "full_name", "person",
    "authorization", "oauth", "description",
)
_SENSITIVE_TOKENS = frozenset({
    "auth", "mail", "card", "body", "message", "messages", "content", "note", "notes",
    "text", "answer", "query", "bio", "sender", "recipient", "recipients", "password",
    "passwd", "secret", "token", "credential", "credentials", "email", "emails", "phone",
    "address", "ssn", "cvv", "cookie", "cookies", "session", "bearer", "username",
    "person", "description", "to", "cc", "bcc",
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
_ISO_DATE_SPAN_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?\b")


def _is_sensitive_key(key: str) -> bool:
    k = str(key).lower().strip()
    if not k:
        return False
    if any(sub in k for sub in _SENSITIVE_SUBSTRINGS):
        return True
    return bool({p for p in _KEY_SPLIT_RE.split(k) if p} & _SENSITIVE_TOKENS)


def _scrub_string(val: str) -> str:
    s = str(val)
    s = _BEARER_RE.sub("Bearer <REDACTED>", s)
    s = _JWT_RE.sub("<JWT_REDACTED>", s)
    s = _SK_KEY_RE.sub("<KEY_REDACTED>", s)
    s = _EMAIL_RE.sub("<EMAIL_REDACTED>", s)
    s = _KV_SECRET_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}<REDACTED>{m.group(3)}", s)
    iso_spans = [m.span() for m in _ISO_DATE_SPAN_RE.finditer(s)]
    hits = [
        m.span() for m in _PHONE_RE.finditer(s)
        if not any(m.start() < ie and m.end() > is_ for is_, ie in iso_spans)
        and sum(ch.isdigit() for ch in m.group(0)) >= 10
    ]
    if not hits:
        return s
    parts: list[str] = []
    pos = 0
    for st, en in hits:
        parts.append(s[pos:st])
        parts.append("<PHONE_REDACTED>")
        pos = en
    parts.append(s[pos:])
    return "".join(parts)


def _sanitize_val(val: Any, depth: int = 1) -> Any:
    if val is None or isinstance(val, (bool, int)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else "<NONFINITE>"
    if isinstance(val, str):
        if len(val) > 64:
            return "<TEXT_REDACTED>"
        sc = _scrub_string(val)
        return "<TEXT_REDACTED>" if len(sc) > 64 else sc
    if isinstance(val, dict):
        if depth >= 2:
            return "<NESTED_REDACTED>"
        return _sanitize_params(val, depth=depth + 1)
    if isinstance(val, (list, tuple)):
        if depth >= 2:
            return "<LIST_REDACTED>"
        return [_sanitize_val(x, depth=depth + 1) for x in list(val)[:8]]
    return _sanitize_val(str(val), depth=depth)


def _sanitize_params(raw: Any, depth: int = 1) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    items = sorted(((str(k), v) for k, v in raw.items()), key=lambda kv: kv[0])
    out: dict[str, Any] = {}
    for k, v in items[:16]:
        out[k] = "<REDACTED>" if _is_sensitive_key(k) else _sanitize_val(v, depth=depth)
    if len(items) > 16:
        out["__truncated__"] = len(items) - 16
    return out


def _sanitize_target(local_path: str, path_params: dict[str, Any]) -> str:
    target = str(local_path or "")
    for k, v in path_params.items():
        if _is_sensitive_key(k) and v not in (None, ""):
            target = target.replace(str(v), "<REDACTED>")
    return _scrub_string(target.strip())[:128]


def _canonical_raw(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else f"<NONFINITE:{val}>"
    if isinstance(val, dict):
        return {
            str(k): _canonical_raw(v)
            for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(val, (list, tuple)):
        return [_canonical_raw(x) for x in val]
    if isinstance(val, (set, frozenset)):
        items = [_canonical_raw(x) for x in val]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False))
    return str(val)


def _compute_eq_token(task_key: bytes, op: str, raw_target: str, raw_params: Any) -> str:
    payload = {
        "op": str(op).strip(),
        "target": str(raw_target or "").strip(),
        "params": _canonical_raw(raw_params if isinstance(raw_params, dict) else {}),
    }
    raw_bytes = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8", errors="replace"
    )
    return hmac.new(task_key, raw_bytes, hashlib.sha256).hexdigest()[:32]


def _normalize_python_code(code: str) -> str:
    src = str(code or "")
    if not src.strip():
        return ""
    skip_types = {tokenize.NL, tokenize.COMMENT, tokenize.ENCODING, tokenize.ENDMARKER}
    tokens: list[tuple[int, str]] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type in skip_types:
                continue
            if tok.type == tokenize.NEWLINE:
                if tokens and tokens[-1][0] != tokenize.NEWLINE:
                    tokens.append((tokenize.NEWLINE, "\n"))
                continue
            tokens.append((tok.type, tok.string))
        while tokens and tokens[-1][0] == tokenize.NEWLINE:
            tokens.pop()
        return json.dumps(tokens, ensure_ascii=False, separators=(",", ":"))
    except (tokenize.TokenError, IndentationError):
        return "\n".join(line.strip() for line in src.splitlines() if line.strip())


def _extract_raw_params(path_params: dict[str, Any], kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    merged: dict[str, Any] = {}
    if isinstance(path_params, dict):
        merged.update(path_params)
    for field_name in ("params", "json", "data"):
        cand = kwargs.get(field_name)
        if isinstance(cand, dict):
            merged.update(cand)
        elif field_name in ("json", "data") and isinstance(cand, (str, bytes)):
            try:
                raw_txt = cand.decode("utf-8", errors="ignore") if isinstance(cand, bytes) else cand
                parsed = json.loads(raw_txt)
                if isinstance(parsed, dict):
                    merged.update(parsed)
            except (ValueError, TypeError):
                pass
    raw_for_eq = dict(merged)
    headers = kwargs.get("headers")
    if isinstance(headers, dict):
        for k, v in headers.items():
            if str(k).lower() == "authorization":
                raw_for_eq["__auth_header__"] = str(v)
                merged["access_token"] = "<REDACTED>"
                break
    return raw_for_eq, merged


def _send(obj: dict[str, Any]) -> None:
    _PROTO_OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


def _obs_hash(obs: str) -> str:
    return hashlib.sha256(obs.encode("utf-8", errors="replace")).hexdigest()


def _isolated_world_class():
    from appworld import AppWorld

    class IsolatedAppWorld(AppWorld):
        def __setattr__(self, name: str, value: Any) -> None:
            if name == "output_db_home_path_in_memory":
                value = f"{value}-{Path(self.experiment_name).name}"
            super().__setattr__(name, value)

    return IsolatedAppWorld


class _Capture:
    def __init__(self, world: Any, task_key: bytes):
        self.task_key = task_key
        self.client = getattr(getattr(world, "requester", None), "client", None)
        self.routes: dict[str, tuple[Any, ...]] = {}
        if self.client is not None:
            for mount in self.client.app.routes:
                app = getattr(mount, "path", "").strip("/")
                self.routes[app] = tuple(
                    r for r in getattr(mount, "routes", ())
                    if getattr(r, "methods", None) and hasattr(r, "path_regex")
                )

    def execute(self, world: Any, code: str) -> tuple[str, list[dict[str, Any]]]:
        calls: list[dict[str, Any]] = []
        if self.client is None:
            return str(world.execute(code)), calls
        original = self.client.request

        def tracked(method: str, url: Any, *args: Any, **kwargs: Any):
            verb = method.upper()
            path = urlsplit(str(url)).path
            parts = path.lstrip("/").split("/", 1)
            app = parts[0]
            local_path = "/" + parts[1] if len(parts) == 2 else "/"
            route = None
            path_params: dict[str, Any] = {}
            for r in self.routes.get(app, ()):
                if verb in r.methods:
                    m = r.path_regex.fullmatch(local_path)
                    if m is not None:
                        route = r
                        path_params = m.groupdict()
                        break
            if route is None:
                return original(method, url, *args, **kwargs)
            api = route.name
            op_name = f"{app}.{api}"
            raw_for_eq, raw_for_pub = _extract_raw_params(path_params, kwargs)
            eq_token = _compute_eq_token(self.task_key, op_name, local_path, raw_for_eq)
            target = _sanitize_target(local_path, path_params)
            sanitized_params = _sanitize_params(raw_for_pub)
            event_idx = len(calls)
            try:
                resp = original(method, url, *args, **kwargs)
            except Exception:
                calls.append({
                    "api": op_name, "method": verb, "status": 0,
                    "event_index": event_idx, "target": target, "params": sanitized_params,
                    "ok": False, "rejected": True, "_eq_token": eq_token,
                })
                raise
            status_code = int(resp.status_code)
            calls.append({
                "api": op_name, "method": verb, "status": status_code,
                "event_index": event_idx, "target": target, "params": sanitized_params,
                "ok": 200 <= status_code < 300,
                "rejected": status_code == 0 or status_code >= 400,
                "_eq_token": eq_token,
            })
            return resp

        with patch.object(self.client, "request", tracked):
            output = str(world.execute(code))
        return output, calls


def _step_payload(
    step_num: int,
    code: str,
    output: str,
    calls: list[dict[str, Any]],
    done: bool,
    *,
    task_key: bytes,
) -> dict[str, Any]:
    apis = list(dict.fromkeys(c["api"] for c in calls))
    op = apis[-1] if apis else "python"
    ok = bool(code.strip()) and not output.startswith("Execution failed") and all(200 <= c["status"] < 300 for c in calls)
    # 完整原始输出哈希 (不得在截断 obs[:2000] 后计算)
    full_obs_hash = _obs_hash(output)
    obs = output[:2000]
    if calls:
        # 严格保留逐次调用顺序、重复、失败及拒绝记录 (禁止去重)
        actions = [
            {
                "step": int(step_num),
                "event_index": int(c.get("event_index", idx)),
                "op": str(c["api"]),
                "target": str(c.get("target", "")),
                "params": dict(c.get("params", {})),
                "ok": bool(c["ok"]),
                "rejected": bool(c["rejected"]),
                "_eq_token": str(c["_eq_token"]),
            }
            for idx, c in enumerate(calls)
        ]
    elif code.strip():
        norm_code = _normalize_python_code(code)
        eq_token = hmac.new(
            task_key, ("python:" + norm_code).encode("utf-8", errors="replace"), hashlib.sha256
        ).hexdigest()[:32]
        # 公开 params 留空, 不再写入可反查的裸哈希 exec_sig
        actions = [
            {
                "step": int(step_num),
                "event_index": 0,
                "op": "python",
                "target": "",
                "params": {},
                "ok": bool(ok),
                "rejected": not bool(ok),
                "_eq_token": eq_token,
            }
        ]
    else:
        actions = []
    return {
        "step": step_num,
        "op": op,
        "args": code,
        "ok": ok,
        "obs": obs,
        "apis": apis,
        "actions": actions,
        "obs_hash": full_obs_hash,
        "done": bool(done),
    }


class Worker:
    def __init__(self, root: Path):
        self.root = root
        self.world: Any = None
        self.capture: _Capture | None = None
        self.exp_name: str | None = None
        self.step_num = 0
        self.world_cls = _isolated_world_class()
        self._active_task_id: str | None = None
        self._active_task_key: bytes = os.urandom(32)

    def _cleanup(self) -> None:
        if self.world is not None:
            try:
                self.world.close()
            except Exception:
                pass
            self.world = None
        if self.exp_name:
            tmp = self.root / "experiments" / "outputs" / self.exp_name
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
            self.exp_name = None
        self.capture = None
        self.step_num = 0

    def load_split(self, split: str) -> list[dict[str, Any]]:
        from appworld.task import Task

        txt = self.root / "data" / "datasets" / f"{split}.txt"
        tids = [line.strip() for line in txt.read_text(encoding="utf-8").splitlines() if line.strip()]
        out = []
        for tid in tids:
            t = Task.load(tid, load_ground_truth=False)
            out.append({
                "task_id": t.id,
                "scenario_id": tid.rsplit("_", 1)[0] if "_" in tid else tid,
                "instruction": str(t.instruction),
                "metadata": {
                    "supervisor": dict(t.supervisor),
                    "datetime": str(t.datetime),
                    "allowed_apps": list(t.allowed_apps),
                },
            })
        return out

    def reset(self, task_id: str, max_interactions: int = 30) -> dict[str, Any]:
        self._cleanup()
        # 同题 reset/replay_prefix 共享临时内存密钥, 换题即轮换擦除旧密钥
        if task_id != self._active_task_id:
            self._active_task_id = task_id
            self._active_task_key = os.urandom(32)
        self.exp_name = "cegis_" + uuid4().hex[:12]
        self.world = self.world_cls(
            task_id=task_id,
            experiment_name=self.exp_name,
            random_seed=WORLD_SEED,
            max_interactions=max_interactions,
            timeout_seconds=60,
            load_ground_truth=True,
        )
        self.capture = _Capture(self.world, self._active_task_key)
        self.step_num = 0
        return {"ok": True, "exp_name": self.exp_name, "done": bool(self.world.task_completed())}

    def step(self, code: str) -> dict[str, Any]:
        assert self.world is not None and self.capture is not None
        self.step_num += 1
        output, calls = self.capture.execute(self.world, code)
        done = bool(self.world.task_completed())
        return _step_payload(self.step_num, code, output, calls, done, task_key=self._active_task_key)

    def replay_prefix(self, task_id: str, codes: list[str], expected_hashes: list[str], max_interactions: int = 30) -> dict[str, Any]:
        """重置并由程序确定性重放前 t_trig-1 步 (0 次 LLM 调用), 严格核验长度、完整 obs_hash 及未提前结束。"""
        self.reset(task_id, max_interactions=max_interactions)
        if len(codes) != len(expected_hashes):
            return {
                "prefix_ok": False,
                "steps": [],
                "done": bool(self.world.task_completed()),
                "expected_len": len(codes),
                "reason": "prefix_hash_count_mismatch",
            }
        steps: list[dict[str, Any]] = []
        prefix_ok = True
        for i, code in enumerate(codes):
            rec = self.step(code)
            steps.append(rec)
            if rec["obs_hash"] != expected_hashes[i]:
                prefix_ok = False
                break
            if rec["done"]:
                prefix_ok = False
                break
        return {
            "prefix_ok": prefix_ok and len(steps) == len(codes),
            "steps": steps,
            "done": bool(self.world.task_completed()),
            "expected_len": len(codes),
        }

    def evaluate(self) -> dict[str, Any]:
        assert self.world is not None
        tracker = self.world.evaluate(suppress_errors=True)
        success = bool(tracker.success)
        return {
            "success": success,
            "reward": float(tracker.pass_percentage) / 100.0,
            "reward_upper_bound": 1.0,
            "pass_percentage": float(tracker.pass_percentage),
            "passes": int(tracker.pass_count),
            "fails": int(tracker.fail_count),
            "num_tests": int(tracker.num_tests),
        }


def main() -> None:
    root = Path(os.environ["APPWORLD_ROOT"])
    worker = Worker(root)
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                cmd = req["cmd"]
                if cmd == "load_split":
                    _send({"ok": True, "tasks": worker.load_split(req["split"])})
                elif cmd == "reset":
                    _send({"ok": True, "result": worker.reset(req["task_id"], int(req.get("max_interactions", 30)))})
                elif cmd == "step":
                    _send({"ok": True, "result": worker.step(req["code"])})
                elif cmd == "replay_prefix":
                    _send({"ok": True, "result": worker.replay_prefix(
                        req["task_id"], list(req["codes"]), list(req["expected_hashes"]),
                        int(req.get("max_interactions", 30)),
                    )})
                elif cmd == "evaluate":
                    _send({"ok": True, "result": worker.evaluate()})
                elif cmd == "close":
                    worker._active_task_id = None
                    worker._active_task_key = os.urandom(32)
                    worker._cleanup()
                    _send({"ok": True})
                    break
                else:
                    _send({"ok": False, "error": f"unknown cmd: {cmd}"})
            except Exception as exc:
                _send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        worker._cleanup()


if __name__ == "__main__":
    main()
