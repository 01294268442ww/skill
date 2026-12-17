"""零 LLM 双侧执行日志归因与唯一准入规则 (docs/spec.md Eq. 1–3)。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from cegis_skill.sandbox import SandboxError, eval_match
from cegis_skill.types import Skill, Trajectory

_REWARD_EPS = 1e-9


@dataclass(frozen=True)
class AttributionResult:
    valid: bool
    a_s: int
    d_s: int
    f_s: int
    w_s: int
    l_s: int
    w_out: int
    l_out: int
    tag: str
    t_trig: int | None
    t_div: int | None
    t_do: int | None
    t_do_try: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "a_s": self.a_s,
            "d_s": self.d_s,
            "f_s": self.f_s,
            "w_s": self.w_s,
            "l_s": self.l_s,
            "w_out": self.w_out,
            "l_out": self.l_out,
            "tag": self.tag,
            "t_trig": self.t_trig,
            "t_div": self.t_div,
            "t_do": self.t_do,
            "t_do_try": self.t_do_try,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AttributionResult":
        return cls(
            valid=bool(d["valid"]),
            a_s=int(d["a_s"]),
            d_s=int(d["d_s"]),
            f_s=int(d["f_s"]),
            w_s=int(d["w_s"]),
            l_s=int(d["l_s"]),
            w_out=int(d["w_out"]),
            l_out=int(d["l_out"]),
            tag=str(d["tag"]),
            t_trig=int(d["t_trig"]) if d.get("t_trig") is not None else None,
            t_div=int(d["t_div"]) if d.get("t_div") is not None else None,
            t_do=int(d["t_do"]) if d.get("t_do") is not None else None,
            t_do_try=int(d["t_do_try"]) if d.get("t_do_try") is not None else None,
        )


def _norm_action(args: str) -> str:
    return (args or "").strip()


def attribute_pair(
    tau_empty: Trajectory,
    tau_plus: Trajectory,
    skill: Skill,
    t_trig: int | None,
    *,
    prefix_ok: bool,
) -> AttributionResult:
    """严格按 docs/spec.md §3.2 Eq. (1) 和 6 行真值表执行零 LLM 归因。"""
    if not prefix_ok or tau_empty.infra_error or tau_plus.infra_error or t_trig is None:
        return AttributionResult(
            valid=False, a_s=0, d_s=0, f_s=0, w_s=0, l_s=0,
            w_out=0, l_out=0, tag="invalid_infra_or_replay",
            t_trig=t_trig, t_div=None, t_do=None, t_do_try=None,
        )

    # 定位首次动作分叉步 t_div (>= t_trig, 1-indexed)
    max_len = max(len(tau_empty.steps), len(tau_plus.steps))
    t_div: int | None = None
    for t in range(t_trig, max_len + 1):
        a0 = _norm_action(tau_empty.steps[t - 1].args) if t <= len(tau_empty.steps) else "<END>"
        a1 = _norm_action(tau_plus.steps[t - 1].args) if t <= len(tau_plus.steps) else "<END>"
        if a0 != a1:
            t_div = t
            break

    # 定位首次尝试匹配 match(action) 与首次有效匹配 (ok=True)
    t_do_try: int | None = None
    t_do: int | None = None
    try:
        for t in range(t_trig, len(tau_plus.steps) + 1):
            step = tau_plus.steps[t - 1]
            if eval_match(skill.match_src, step):
                if t_do_try is None:
                    t_do_try = t
                if step.ok and t_do is None:
                    t_do = t
                    break
        baseline_matched_div = (
            t_div is not None
            and t_div <= len(tau_empty.steps)
            and eval_match(skill.match_src, tau_empty.steps[t_div - 1])
        )
    except SandboxError:
        return AttributionResult(
            valid=False, a_s=0, d_s=0, f_s=0, w_s=0, l_s=0,
            w_out=0, l_out=0, tag="invalid_match_sandbox",
            t_trig=t_trig, t_div=t_div, t_do=None, t_do_try=None,
        )

    a_s = 1 if t_do is not None else 0
    # 首分叉直接对应 match(action), 或紧接其前 1 步是无报错的合法准备动作
    d_s = 0
    if t_div is not None and t_do is not None and not baseline_matched_div:
        if t_do == t_div:
            d_s = 1
        elif t_do == t_div + 1 and t_div <= len(tau_plus.steps) and tau_plus.steps[t_div - 1].ok:
            d_s = 1
    f_s = 1 if (t_do_try is not None and not tau_plus.steps[t_do_try - 1].ok) else 0

    diff = tau_plus.reward - tau_empty.reward
    w_out = 1 if diff > _REWARD_EPS else 0
    l_out = 1 if diff < -_REWARD_EPS else 0

    w_s = 1 if (w_out == 1 and a_s == 1 and d_s == 1 and f_s == 0) else 0
    l_s = 1 if (l_out == 1 and t_div is not None) else 0

    if w_s == 1:
        tag = "causal_win"
    elif w_out == 1 and a_s == 0:
        tag = "false_credit_not_A_s"
    elif w_out == 1:
        tag = "false_credit_ambiguous_or_fallback"
    elif l_s == 1:
        tag = "confirmed_harm"
    else:
        tag = "tie"

    return AttributionResult(
        valid=True, a_s=a_s, d_s=d_s, f_s=f_s, w_s=w_s, l_s=l_s,
        w_out=w_out, l_out=l_out, tag=tag,
        t_trig=t_trig, t_div=t_div, t_do=t_do, t_do_try=t_do_try,
    )


def compute_fcr(results: Sequence[AttributionResult]) -> float | None:
    """Eq. (2): 虚假记功率 FCR (分母为 0 返回 None)。"""
    valid = [r for r in results if r.valid]
    denom = sum(r.w_out for r in valid)
    if denom == 0:
        return None
    numer = sum(1 for r in valid if r.w_out == 1 and r.w_s == 0)
    return numer / denom


def admit_decision(wins: int, losses: int, pairs: int, *, n_pair: int = 4, k_win: int = 2) -> str:
    """Eq. (3): 唯一准入规则 (1 负早停, 满 n 对且 >=k 胜且 0 负转正)。"""
    if losses >= 1:
        return "suppressed"
    if pairs < n_pair:
        return "pending"
    return "verified" if wins >= k_win else "suppressed"
