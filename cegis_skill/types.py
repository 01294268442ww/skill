"""Stage 1 核心数据结构 (对应 docs/spec.md §2–§4)。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class StepRecord:
    """跨基准统一的轨迹单步记录 (op, args, ok, obs)。"""

    step: int
    op: str
    args: str
    ok: bool
    obs: str
    apis: tuple[str, ...] = ()

    @property
    def code(self) -> str:
        """AppWorld 别名: args 即该步执行的 Python 代码。"""
        return self.args


@dataclass(frozen=True)
class TaskInfo:
    task_id: str
    instruction: str
    metadata: dict[str, Any] = field(default_factory=dict)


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
