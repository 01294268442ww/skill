"""Stage 1 核心数据结构 (对应 docs/spec.md §2–§4)。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from cegis_skill.sanitize import (
    compute_ephemeral_eq_token,
    has_lossy_redaction,
    sanitize_params,
    sanitize_target,
)


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


@dataclass(frozen=True)
class ActionAttempt:
    """单次有序动作尝试记录 (公开严格 7 字段白名单; 内部临时判等摘要永不序列化/暴露)。"""

    step: int
    event_index: int
    op: str
    target: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    ok: bool = True
    rejected: bool = False
    _eq_token: str | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not _is_strict_int(self.step) or self.step < 1:
            raise ValueError(f"invalid action step: {self.step!r}")
        if not _is_strict_int(self.event_index) or self.event_index < 0:
            raise ValueError(f"invalid action event_index: {self.event_index!r}")
        if not isinstance(self.op, str) or not self.op.strip():
            raise ValueError(f"invalid action op: {self.op!r}")
        if not isinstance(self.ok, bool):
            raise TypeError(f"action ok must be bool, got {type(self.ok).__name__}")
        if not isinstance(self.rejected, bool):
            raise TypeError(f"action rejected must be bool, got {type(self.rejected).__name__}")
        if self.ok and self.rejected:
            raise ValueError("contradictory action result: ok=True with rejected=True")
        if not isinstance(self.params, dict):
            raise TypeError(f"action params must be dict, got {type(self.params).__name__}")
        if self.target is None:
            raise TypeError("action target must be str, got None")
        if not isinstance(self.target, str):
            raw_target = str(self.target)
        else:
            raw_target = self.target
        op_clean = self.op.strip()
        # 在有损脱敏前保留内部判等能力; 若输入已含占位符或截断标记则置 None (判等未知)
        eq_tok = self._eq_token
        if eq_tok is not None and not isinstance(eq_tok, str):
            raise TypeError(f"invalid _eq_token type: {type(eq_tok).__name__}")
        if eq_tok is None and not has_lossy_redaction(raw_target, self.params):
            eq_tok = compute_ephemeral_eq_token(op_clean, raw_target, self.params)
        object.__setattr__(self, "op", op_clean)
        object.__setattr__(self, "target", sanitize_target(raw_target))
        object.__setattr__(self, "params", sanitize_params(self.params))
        object.__setattr__(self, "_eq_token", eq_tok)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "event_index": int(self.event_index),
            "op": str(self.op),
            "target": sanitize_target(self.target),
            "params": sanitize_params(self.params),
            "ok": bool(self.ok),
            "rejected": bool(self.rejected),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, eq_token: str | None = None) -> "ActionAttempt":
        if not isinstance(data, dict):
            raise TypeError(f"ActionAttempt data must be dict, got {type(data).__name__}")
        required = ("step", "event_index", "op", "ok", "rejected")
        missing = [k for k in required if k not in data]
        if missing:
            raise KeyError(f"missing required ActionAttempt field(s): {','.join(missing)}")
        step = data["step"]
        event_index = data["event_index"]
        op = data["op"]
        ok = data["ok"]
        rejected = data["rejected"]
        raw_params = data.get("params", {})
        raw_target = data.get("target", "")
        if not _is_strict_int(step) or step < 1:
            raise ValueError(f"invalid action step: {step!r}")
        if not _is_strict_int(event_index) or event_index < 0:
            raise ValueError(f"invalid action event_index: {event_index!r}")
        if not isinstance(op, str) or not op.strip():
            raise ValueError(f"invalid action op: {op!r}")
        if not isinstance(ok, bool):
            raise TypeError(f"action ok must be explicit bool, got {type(ok).__name__}")
        if not isinstance(rejected, bool):
            raise TypeError(f"action rejected must be explicit bool, got {type(rejected).__name__}")
        if ok and rejected:
            raise ValueError("contradictory action result: ok=True with rejected=True")
        if not isinstance(raw_params, dict):
            raise TypeError(f"action params must be dict, got {type(raw_params).__name__}")
        if not isinstance(raw_target, str):
            raise TypeError(f"action target must be str, got {type(raw_target).__name__}")
        # 绝不读取 data 内的 "_eq_token", 仅接受受信任的内存参数 eq_token
        return cls(
            step=step,
            event_index=event_index,
            op=op,
            target=raw_target,
            params=raw_params,
            ok=ok,
            rejected=rejected,
            _eq_token=eq_token,
        )


@dataclass(frozen=True)
class StepRecord:
    """跨基准统一的轨迹单步记录 (op, args, ok, obs; v3 可选有序 actions)。"""

    step: int
    op: str
    args: str
    ok: bool
    obs: str
    apis: tuple[str, ...] = ()
    # None = 证据缺失 (如旧日志或未采集); () = 该步确无已执行动作。
    actions: tuple[ActionAttempt, ...] | None = None

    @property
    def code(self) -> str:
        """AppWorld 别名: args 即该步执行的 Python 代码。"""
        return self.args


@dataclass(frozen=True)
class TaskInfo:
    task_id: str
    instruction: str
    metadata: dict[str, Any] = field(default_factory=dict)
    scenario_id: str | None = None


@dataclass
class Trajectory:
    task_id: str
    steps: list[StepRecord]
    reward: float
    success: bool
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    infra_error: bool = False
    error_detail: str = ""
    obs_hashes: list[str] = field(default_factory=list)
    # 记录每步实际注入的技能 ID (None 表示显式弃权 empty)
    injected_skill_ids: list[str | None] = field(default_factory=list)
    # 可选奖励上界与可比性元数据 (缺失时不预设上界)
    reward_upper_bound: float | None = None
    comparable: bool = True
    incomparable_reason: str = ""

    @property
    def total_tokens(self) -> int:
        # 实测反代 reasoning_tokens 已包含在 completion_tokens 中, 不重复相加。
        return self.prompt_tokens + self.completion_tokens


@dataclass
class Skill:
    """极简三元组 s = (e_s, c_s, g_s) (docs/spec.md §2.1)。"""

    id: str
    source_task_id: str
    embedding: list[float]
    trigger_src: str
    match_src: str
    guidance: str
    status: str = "pending"  # pending | verified | suppressed
    wins: int = 0
    losses: int = 0
    pairs: int = 0
    created_order: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_task_id": self.source_task_id,
            "embedding": self.embedding,
            "trigger_src": self.trigger_src,
            "match_src": self.match_src,
            "guidance": self.guidance,
            "status": self.status,
            "wins": self.wins,
            "losses": self.losses,
            "pairs": self.pairs,
            "created_order": self.created_order,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Skill":
        return cls(
            id=str(data["id"]),
            source_task_id=str(data["source_task_id"]),
            embedding=[float(x) for x in data["embedding"]],
            trigger_src=str(data["trigger_src"]),
            match_src=str(data["match_src"]),
            guidance=str(data["guidance"]),
            status=str(data.get("status", "pending")),
            wins=int(data.get("wins", 0)),
            losses=int(data.get("losses", 0)),
            pairs=int(data.get("pairs", 0)),
            created_order=int(data.get("created_order", 0)),
        )
