"""AppWorld 子进程 Worker (由 /root/ww/envs/appworld_env/bin/python 运行)。

与主 uv 环境隔离依赖及 freezegun; 协议 JSON 独占原始 stdout, AppWorld 输出全部重定向至 stderr。
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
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
    def __init__(self, world: Any):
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
            route = next(
                (r for r in self.routes.get(app, ()) if verb in r.methods and r.path_regex.fullmatch(local_path)),
                None,
            )
            if route is None:
                return original(method, url, *args, **kwargs)
            api = route.name
            try:
                resp = original(method, url, *args, **kwargs)
            except Exception:
                calls.append({"api": f"{app}.{api}", "method": verb, "status": 0})
                raise
            calls.append({"api": f"{app}.{api}", "method": verb, "status": int(resp.status_code)})
            return resp

        with patch.object(self.client, "request", tracked):
            output = str(world.execute(code))
        return output, calls


def _step_payload(step_num: int, code: str, output: str, calls: list[dict[str, Any]], done: bool) -> dict[str, Any]:
    apis = list(dict.fromkeys(c["api"] for c in calls))
    op = apis[-1] if apis else "python"
    ok = bool(code.strip()) and not output.startswith("Execution failed") and all(200 <= c["status"] < 300 for c in calls)
    obs = output[:2000]
    return {
        "step": step_num,
        "op": op,
        "args": code,
        "ok": ok,
        "obs": obs,
        "apis": apis,
        "obs_hash": _obs_hash(obs),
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
        self.exp_name = "cegis_" + uuid4().hex[:12]
        self.world = self.world_cls(
            task_id=task_id,
            experiment_name=self.exp_name,
            random_seed=WORLD_SEED,
            max_interactions=max_interactions,
            timeout_seconds=60,
            load_ground_truth=True,
        )
        self.capture = _Capture(self.world)
        self.step_num = 0
        return {"ok": True, "exp_name": self.exp_name, "done": bool(self.world.task_completed())}

    def step(self, code: str) -> dict[str, Any]:
        assert self.world is not None and self.capture is not None
        self.step_num += 1
        output, calls = self.capture.execute(self.world, code)
        done = bool(self.world.task_completed())
        return _step_payload(self.step_num, code, output, calls, done)

    def replay_prefix(self, task_id: str, codes: list[str], expected_hashes: list[str], max_interactions: int = 30) -> dict[str, Any]:
        """重置并由程序确定性重放前 t_trig-1 步 (0 次 LLM 调用), 校验每步 obs_hash 完全一致。"""
        self.reset(task_id, max_interactions=max_interactions)
        steps: list[dict[str, Any]] = []
        prefix_ok = True
        for i, code in enumerate(codes):
            rec = self.step(code)
            steps.append(rec)
            if i < len(expected_hashes) and rec["obs_hash"] != expected_hashes[i]:
                prefix_ok = False
        return {"prefix_ok": prefix_ok, "steps": steps, "done": bool(self.world.task_completed())}

    def evaluate(self) -> dict[str, Any]:
        assert self.world is not None
        tracker = self.world.evaluate(suppress_errors=True)
        success = bool(tracker.success)
        return {
            "success": success,
            "reward": float(tracker.pass_percentage) / 100.0,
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
