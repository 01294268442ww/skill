"""AppWorld 环境封装: 通过子进程隔离依赖与 freezegun, 提供标准 reset/step/replay_prefix/evaluate。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Sequence

from cegis_skill.types import ActionAttempt, StepRecord, TaskInfo

ACTOR_SYSTEM_PROMPT = """Complete the user's task in the local AppWorld simulation.
You can run Python with the prebound `apis` object. Discover interfaces using:
- print(apis.api_docs.show_app_descriptions())
- print(apis.api_docs.show_api_descriptions(app_name="..."))
- print(apis.api_docs.show_api_doc(app_name="...", api_name="..."))
Call app APIs using the documented arguments. Print values you need to inspect.
Check observable state after making changes. Continue until the requested work is complete.
Submit through apis.supervisor.complete_task(answer=...) if the task asks for an answer,
or apis.supervisor.complete_task() for an action-only task.
Return one JSON object with key "code" containing Python code to execute.
Example: {"code": "print(apis.api_docs.show_app_descriptions())"}
"""

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def build_actor_messages(
    task: TaskInfo,
    history: Sequence[StepRecord],
    *,
    guidance: str | None = None,
) -> list[dict[str, str]]:
    """构造单步 Actor Prompt; guidance 仅在触发当步临时附带 (非持久)。"""
    hist_view = [
        {"step": s.step, "code": s.args[:1200], "ok": s.ok, "obs": s.obs[:2000]}
        for s in history[-10:]
    ]
    payload: dict[str, Any] = {
        "task_id": task.task_id,
        "instruction": task.instruction,
        "supervisor": task.metadata.get("supervisor", {}),
        "datetime": task.metadata.get("datetime", ""),
        "allowed_apps": task.metadata.get("allowed_apps", []),
        "step": len(history) + 1,
        "history": hist_view,
    }
    if guidance:
        payload["hint_for_this_step_only"] = guidance
    return [
        {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def parse_actor_code(text: str) -> str:
    """从模型响应提取待执行的 Python 代码。"""
    raw = (text or "").strip()
    if not raw:
        return ""
    for candidate in (raw, (_JSON_RE.search(raw).group(0) if _JSON_RE.search(raw) else "")):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict) and isinstance(obj.get("code"), str):
                code = obj["code"].strip()
                if code.startswith("```") and code.endswith("```"):
                    m = _FENCE_RE.search(code)
                    if m:
                        return m.group(1).strip()
                return code
        except (ValueError, TypeError):
            pass
    m = _FENCE_RE.search(raw)
    if m:
        return m.group(1).strip()
    return ""


def _dict_to_step(d: dict[str, Any]) -> tuple[StepRecord, str, bool]:
    raw_actions = d.get("actions")
    actions: tuple[ActionAttempt, ...] | None = None
    if raw_actions is not None:
        if not isinstance(raw_actions, list):
            raise TypeError(f"step actions must be list or None, got {type(raw_actions).__name__}")
        parsed: list[ActionAttempt] = []
        for item in raw_actions:
            if not isinstance(item, dict):
                raise TypeError(f"action item must be dict, got {type(item).__name__}")
            eq_tok = item.get("_eq_token")
            if eq_tok is not None and not isinstance(eq_tok, str):
                raise TypeError(f"action _eq_token must be str or None, got {type(eq_tok).__name__}")
            parsed.append(ActionAttempt.from_dict(item, eq_token=eq_tok))
        actions = tuple(parsed)
    rec = StepRecord(
        step=int(d["step"]),
        op=str(d["op"]),
        args=str(d["args"]),
        ok=bool(d["ok"]),
        obs=str(d["obs"]),
        apis=tuple(str(a) for a in d.get("apis", ())),
        actions=actions,
    )
    return rec, str(d["obs_hash"]), bool(d["done"])


class AppWorldClient:
    def __init__(
        self,
        python_bin: str | None = None,
        appworld_root: str | None = None,
        *,
        allowed_splits: frozenset[str] | None = None,
    ):
        self.python_bin = python_bin or os.environ.get("APPWORLD_PYTHON", "/root/ww/envs/appworld_env/bin/python")
        self.appworld_root = appworld_root or os.environ.get("APPWORLD_ROOT", "/root/ww/appworld_data")
        self.allowed_splits = allowed_splits
        worker_script = str(Path(__file__).resolve().parent / "appworld_worker.py")
        env = dict(os.environ)
        env["APPWORLD_ROOT"] = self.appworld_root
        self._proc = subprocess.Popen(
            [self.python_bin, worker_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"AppWorld worker exited unexpectedly: {err[-800:]}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"AppWorld worker error: {resp.get('error')}")
        return resp

    def load_split(self, split: str) -> list[TaskInfo]:
        if self.allowed_splits is not None and split not in self.allowed_splits:
            raise PermissionError(f"split '{split}' is forbidden; allowed={sorted(self.allowed_splits)}")
        resp = self._rpc({"cmd": "load_split", "split": split})
        return [
            TaskInfo(
                task_id=t["task_id"],
                instruction=t["instruction"],
                metadata=t["metadata"],
                scenario_id=t.get("scenario_id"),
            )
            for t in resp["tasks"]
        ]

    def reset(self, task_id: str, max_interactions: int = 30) -> None:
        self._rpc({"cmd": "reset", "task_id": task_id, "max_interactions": max_interactions})

    def step(self, code: str) -> tuple[StepRecord, str, bool]:
        resp = self._rpc({"cmd": "step", "code": code})
        return _dict_to_step(resp["result"])

    def replay_prefix(
        self,
        task_id: str,
        codes: Sequence[str],
        expected_hashes: Sequence[str],
        max_interactions: int = 30,
    ) -> tuple[bool, list[StepRecord], list[str], bool]:
        resp = self._rpc({
            "cmd": "replay_prefix",
            "task_id": task_id,
            "codes": list(codes),
            "expected_hashes": list(expected_hashes),
            "max_interactions": max_interactions,
        })
        r = resp["result"]
        steps, hashes = [], []
        for d in r["steps"]:
            rec, h, _ = _dict_to_step(d)
            steps.append(rec)
            hashes.append(h)
        return bool(r["prefix_ok"]), steps, hashes, bool(r["done"])

    def evaluate(self) -> tuple[float, bool, dict[str, Any]]:
        r = self._rpc({"cmd": "evaluate"})["result"]
        return float(r["reward"]), bool(r["success"]), r

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._rpc({"cmd": "close"})
            except Exception:
                self._proc.kill()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=10)
