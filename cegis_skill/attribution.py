"""零 LLM 双侧执行日志归因与唯一准入规则 (docs/spec.md Eq. 1–3)。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from cegis_skill.sandbox import SandboxError, eval_match, eval_match_v3
from cegis_skill.sanitize import canonical_action_key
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


# ==================== Stage 1 v3 方案 A 正式归因 ====================


@dataclass(frozen=True)
class AttributionResultV3:
    valid: bool
    evidence_complete: bool
    unknown_reason: str
    a_s: int
    f_s: int
    w_s: int
    l_s: int
    w_out: int
    l_out: int
    reward_improved: bool
    reward_degraded: bool
    success_flip: bool
    success_regressed: bool
    tag: str
    t_trig: int | None
    t_div: int | None
    t_do_try: int | None
    t_do: int | None
    gap: int | None
    baseline_matched_div: bool | None
    div_ok: bool | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "evidence_complete": self.evidence_complete,
            "unknown_reason": self.unknown_reason,
            "a_s": self.a_s,
            "f_s": self.f_s,
            "w_s": self.w_s,
            "l_s": self.l_s,
            "w_out": self.w_out,
            "l_out": self.l_out,
            "reward_improved": self.reward_improved,
            "reward_degraded": self.reward_degraded,
            "success_flip": self.success_flip,
            "success_regressed": self.success_regressed,
            "tag": self.tag,
            "t_trig": self.t_trig,
            "t_div": self.t_div,
            "t_do_try": self.t_do_try,
            "t_do": self.t_do,
            "gap": self.gap,
            "baseline_matched_div": self.baseline_matched_div,
            "div_ok": self.div_ok,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AttributionResultV3":
        return cls(
            valid=bool(d["valid"]),
            evidence_complete=bool(d.get("evidence_complete", True)),
            unknown_reason=str(d.get("unknown_reason", "")),
            a_s=int(d["a_s"]),
            f_s=int(d["f_s"]),
            w_s=int(d["w_s"]),
            l_s=int(d["l_s"]),
            w_out=int(d["w_out"]),
            l_out=int(d["l_out"]),
            reward_improved=bool(d.get("reward_improved", bool(d["w_out"]))),
            reward_degraded=bool(d.get("reward_degraded", bool(d["l_out"]))),
            success_flip=bool(d.get("success_flip", False)),
            success_regressed=bool(d.get("success_regressed", False)),
            tag=str(d["tag"]),
            t_trig=int(d["t_trig"]) if d.get("t_trig") is not None else None,
            t_div=int(d["t_div"]) if d.get("t_div") is not None else None,
            t_do_try=int(d["t_do_try"]) if d.get("t_do_try") is not None else None,
            t_do=int(d["t_do"]) if d.get("t_do") is not None else None,
            gap=int(d["gap"]) if d.get("gap") is not None else None,
            baseline_matched_div=d.get("baseline_matched_div"),
            div_ok=d.get("div_ok"),
        )


def attribute_pair_v3(
    tau_empty: Trajectory,
    tau_plus: Trajectory,
    skill: Skill,
    t_trig: int | None,
    *,
    prefix_ok: bool,
) -> AttributionResultV3:
    """Stage 1 v3 方案 A (唯一正式归因规则, 原题与跨题共用, 零 LLM)。

    common = valid AND evidence_complete AND reward_improved AND A_s AND NOT F_s
             AND t_div is not None AND t_do is not None AND baseline_matched_div is False
    W_A    = common AND (gap == 0 OR (gap == 1 AND div_ok is True))
    L      = valid AND t_div is not None AND reward_degraded
    """
    diff = tau_plus.reward - tau_empty.reward
    reward_improved = diff > _REWARD_EPS
    reward_degraded = diff < -_REWARD_EPS
    success_flip = (not tau_empty.success) and bool(tau_plus.success)
    success_regressed = bool(tau_empty.success) and (not tau_plus.success)

    if not prefix_ok or tau_empty.infra_error or tau_plus.infra_error or not tau_empty.comparable or not tau_plus.comparable or t_trig is None or t_trig < 1:
        if not prefix_ok:
            tag = "invalid_prefix_mismatch"
        elif tau_empty.infra_error or tau_plus.infra_error:
            tag = "invalid_infra_error"
        elif not tau_empty.comparable or not tau_plus.comparable:
            tag = "invalid_uncomparable"
        else:
            tag = "invalid_no_trigger"
        return AttributionResultV3(
            valid=False, evidence_complete=False, unknown_reason=tag,
            a_s=0, f_s=0, w_s=0, l_s=0, w_out=0, l_out=0,
            reward_improved=reward_improved, reward_degraded=reward_degraded,
            success_flip=success_flip, success_regressed=success_regressed,
            tag=tag, t_trig=t_trig, t_div=None, t_do_try=None, t_do=None,
            gap=None, baseline_matched_div=None, div_ok=None,
        )

    w_out = 1 if reward_improved else 0
    l_out = 1 if reward_degraded else 0

    missing_empty = any(s.actions is None for s in tau_empty.steps[t_trig - 1 :])
    missing_plus = any(s.actions is None for s in tau_plus.steps[t_trig - 1 :])
    evidence_complete = not (missing_empty or missing_plus)
    unknown_reason = "missing_action_evidence" if not evidence_complete else ""

    # 按规范化的 (op, target, params) 与步内事件顺序查找首个分叉步 t_div (>= t_trig)
    max_len = max(len(tau_empty.steps), len(tau_plus.steps))
    t_div: int | None = None
    for t in range(t_trig, max_len + 1):
        if t > len(tau_empty.steps) or t > len(tau_plus.steps):
            t_div = t
            break
        s0 = tau_empty.steps[t - 1]
        s1 = tau_plus.steps[t - 1]
        if s0.actions is None or s1.actions is None:
            evidence_complete = False
            unknown_reason = "missing_action_evidence_at_divergence"
            t_div = None
            break
        k0 = tuple(canonical_action_key(a) for a in sorted(s0.actions, key=lambda a: a.event_index))
        k1 = tuple(canonical_action_key(a) for a in sorted(s1.actions, key=lambda a: a.event_index))
        if k0 != k1:
            t_div = t
            break

    # 计算 div_ok (注入臂首分叉步是否执行成功)
    div_ok: bool | None = None
    if t_div is not None:
        if t_div <= len(tau_plus.steps):
            s1_div = tau_plus.steps[t_div - 1]
            if s1_div.actions is None:
                div_ok = None
                evidence_complete = False
                if not unknown_reason:
                    unknown_reason = "missing_action_evidence_at_div_step"
            else:
                div_ok = bool(s1_div.ok) and all(bool(a.ok) and not bool(a.rejected) for a in s1_div.actions)
        else:
            div_ok = False

    # 逐次按 (step, event_index) 评估 match_py (受限视图), 避免缺失证据猜测
    t_do_try: int | None = None
    t_do: int | None = None
    first_match_ok: bool | None = None
    baseline_matched_div: bool | None = None
    try:
        for t in range(t_trig, len(tau_plus.steps) + 1):
            step = tau_plus.steps[t - 1]
            if step.actions is None:
                break
            for attempt in sorted(step.actions, key=lambda a: a.event_index):
                if eval_match_v3(skill.match_src, attempt):
                    attempt_ok = bool(attempt.ok) and not bool(attempt.rejected)
                    if t_do_try is None:
                        t_do_try = t
                        first_match_ok = attempt_ok
                    if attempt_ok and t_do is None:
                        t_do = t
            if t_do is not None and t_do_try is not None:
                break

        if t_div is not None:
            if t_div <= len(tau_empty.steps):
                s0_div = tau_empty.steps[t_div - 1]
                if s0_div.actions is None:
                    baseline_matched_div = None
                    evidence_complete = False
                    if not unknown_reason:
                        unknown_reason = "missing_action_evidence_at_baseline_div"
                else:
                    baseline_matched_div = any(
                        eval_match_v3(skill.match_src, a)
                        for a in sorted(s0_div.actions, key=lambda a: a.event_index)
                    )
            else:
                baseline_matched_div = False
    except SandboxError:
        return AttributionResultV3(
            valid=False, evidence_complete=False, unknown_reason="invalid_match_sandbox",
            a_s=0, f_s=0, w_s=0, l_s=0, w_out=0, l_out=0,
            reward_improved=reward_improved, reward_degraded=reward_degraded,
            success_flip=success_flip, success_regressed=success_regressed,
            tag="invalid_match_sandbox", t_trig=t_trig, t_div=t_div, t_do_try=None, t_do=None,
            gap=None, baseline_matched_div=None, div_ok=div_ok,
        )

    a_s = 1 if t_do is not None else 0
    f_s = 1 if (first_match_ok is False) else 0
    gap = (t_do - t_div) if (t_div is not None and t_do is not None) else None

    common = (
        evidence_complete
        and w_out == 1
        and a_s == 1
        and f_s == 0
        and t_div is not None
        and t_do is not None
        and baseline_matched_div is False
    )
    w_s = 1 if (common and gap is not None and (gap == 0 or (gap == 1 and div_ok is True))) else 0
    l_s = 1 if (t_div is not None and l_out == 1) else 0

    if l_s == 1:
        tag = "confirmed_harm"
    elif not evidence_complete:
        tag = "unknown_missing_evidence"
    elif w_s == 1:
        tag = "causal_win"
    elif w_out == 1 and t_div is None:
        tag = "credit_rejected_no_divergence"
    elif w_out == 1 and a_s == 0:
        tag = "credit_rejected_not_A_s"
    elif w_out == 1 and f_s == 1:
        tag = "credit_rejected_first_attempt_failed"
    elif w_out == 1 and baseline_matched_div is True:
        tag = "credit_rejected_baseline_matched_div"
    elif w_out == 1 and gap is not None and gap > 1:
        tag = "credit_rejected_delay_gt_1"
    elif w_out == 1 and gap == 1 and div_ok is not True:
        tag = "credit_rejected_div_step_failed"
    elif w_out == 1:
        tag = "credit_rejected_other"
    else:
        tag = "tie"

    return AttributionResultV3(
        valid=True, evidence_complete=evidence_complete, unknown_reason=unknown_reason,
        a_s=a_s, f_s=f_s, w_s=w_s, l_s=l_s, w_out=w_out, l_out=l_out,
        reward_improved=reward_improved, reward_degraded=reward_degraded,
        success_flip=success_flip, success_regressed=success_regressed,
        tag=tag, t_trig=t_trig, t_div=t_div, t_do_try=t_do_try, t_do=t_do,
        gap=gap, baseline_matched_div=baseline_matched_div, div_ok=div_ok,
    )
