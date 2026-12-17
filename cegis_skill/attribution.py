"""零 LLM 双侧执行日志归因与唯一准入规则 (docs/spec.md Eq. 1–3)。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from cegis_skill.sandbox import SandboxError, eval_match, eval_match_v3_safe
from cegis_skill.sanitize import canonical_action_key
from cegis_skill.types import Skill, StepRecord, Trajectory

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
    """Eq. (2): 虚假记功率 FCR (仅纳入有效且胜场证据可判定的配对; 分母为 0 返回 None)。"""
    valid = [r for r in results if r.valid and getattr(r, "evidence_complete", True)]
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


def _validate_step_actions(step: StepRecord, expected_step_num: int) -> tuple[bool, str]:
    if step.actions is None:
        return False, "missing_action_evidence"
    if not isinstance(step.actions, tuple):
        return False, "invalid_action_container"
    if step.step != expected_step_num:
        return False, f"step_number_mismatch:{step.step}!={expected_step_num}"
    for idx, att in enumerate(step.actions):
        if att.step != expected_step_num:
            return False, f"action_step_mismatch:{att.step}!={expected_step_num}"
        if att.event_index != idx:
            return False, f"action_event_index_invalid:{att.event_index}!={idx}"
        if not isinstance(att.ok, bool) or not isinstance(att.rejected, bool):
            return False, "invalid_action_bool_fields"
        if att.ok and att.rejected:
            return False, "contradictory_action_result"
    return True, ""


def _compare_step_actions(s0: StepRecord, s1: StepRecord) -> str:
    """比较两臂单步动作序列: 返回 'equal' | 'different' | 'unknown' (判等与公开脱敏分离)。"""
    assert s0.actions is not None and s1.actions is not None
    if len(s0.actions) != len(s1.actions):
        return "different"
    saw_unknown = False
    for a0, a1 in zip(s0.actions, s1.actions):
        if canonical_action_key(a0) != canonical_action_key(a1):
            return "different"
        t0 = getattr(a0, "_eq_token", None)
        t1 = getattr(a1, "_eq_token", None)
        if t0 is not None and t1 is not None:
            if t0 != t1:
                return "different"
        else:
            saw_unknown = True
    return "unknown" if saw_unknown else "equal"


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

    evidence_complete = True
    unknown_reason = ""

    # 严格校验触发步及之后的动作容器、步号、顺序与布尔结果字段
    for arm_name, traj in (("baseline", tau_empty), ("branch", tau_plus)):
        for t in range(t_trig, len(traj.steps) + 1):
            ok_step, bad_reason = _validate_step_actions(traj.steps[t - 1], t)
            if not ok_step:
                evidence_complete = False
                if not unknown_reason:
                    unknown_reason = f"{arm_name}_{bad_reason}"
                break
        if not evidence_complete:
            break

    # 按规范化公开键 + 内部临时判等摘要 (严格保留重复与事件顺序) 查找首分叉步 t_div
    max_len = max(len(tau_empty.steps), len(tau_plus.steps))
    t_div: int | None = None
    for t in range(t_trig, max_len + 1):
        if t > len(tau_empty.steps) or t > len(tau_plus.steps):
            t_div = t
            break
        s0 = tau_empty.steps[t - 1]
        s1 = tau_plus.steps[t - 1]
        ok0, bad0 = _validate_step_actions(s0, t)
        ok1, bad1 = _validate_step_actions(s1, t)
        if not ok0 or not ok1:
            evidence_complete = False
            if not unknown_reason:
                unknown_reason = f"divergence_{bad0 or bad1}"
            t_div = None
            break
        cmp_res = _compare_step_actions(s0, s1)
        if cmp_res == "different":
            t_div = t
            break
        if cmp_res == "unknown":
            evidence_complete = False
            if not unknown_reason:
                unknown_reason = "lossy_action_equality_unknown"
            t_div = None
            break

    # 独立计算 div_ok 与伤害 L (不依赖 match_py 求值是否成功)
    div_ok: bool | None = None
    if t_div is not None:
        if t_div <= len(tau_plus.steps):
            s1_div = tau_plus.steps[t_div - 1]
            ok_div, bad_div = _validate_step_actions(s1_div, t_div)
            if not ok_div:
                div_ok = None
                evidence_complete = False
                if not unknown_reason:
                    unknown_reason = f"branch_div_{bad_div}"
            else:
                div_ok = bool(s1_div.ok) and all(bool(a.ok) and not bool(a.rejected) for a in (s1_div.actions or ()))
        else:
            div_ok = False
    l_s = 1 if (t_div is not None and l_out == 1) else 0

    # 逐次按步内顺序评估 match_py (受限视图 + 运行期异常隔离, 不得吞掉引擎 bug 或掩盖伤害)
    t_do_try: int | None = None
    t_do: int | None = None
    first_match_ok: bool | None = None
    baseline_matched_div: bool | None = None
    try:
        for t in range(t_trig, len(tau_plus.steps) + 1):
            step = tau_plus.steps[t - 1]
            ok_step, _ = _validate_step_actions(step, t)
            if not ok_step:
                break
            for attempt in step.actions or ():
                matched, eval_err = eval_match_v3_safe(skill.match_src, attempt)
                if matched is None:
                    evidence_complete = False
                    if not unknown_reason:
                        unknown_reason = eval_err
                    break
                if matched:
                    attempt_ok = bool(attempt.ok) and not bool(attempt.rejected)
                    if t_do_try is None:
                        t_do_try = t
                        first_match_ok = attempt_ok
                    if attempt_ok and t_do is None:
                        t_do = t
            if not evidence_complete and unknown_reason.startswith("match_eval_error:"):
                break
            if t_do is not None and t_do_try is not None:
                break

        if t_div is not None:
            if t_div <= len(tau_empty.steps):
                s0_div = tau_empty.steps[t_div - 1]
                ok0_div, bad0_div = _validate_step_actions(s0_div, t_div)
                if not ok0_div:
                    baseline_matched_div = None
                    evidence_complete = False
                    if not unknown_reason:
                        unknown_reason = f"baseline_div_{bad0_div}"
                else:
                    saw_match = False
                    saw_err = False
                    for a in s0_div.actions or ():
                        m_res, m_err = eval_match_v3_safe(skill.match_src, a)
                        if m_res is None:
                            saw_err = True
                            evidence_complete = False
                            if not unknown_reason:
                                unknown_reason = m_err
                            break
                        if m_res:
                            saw_match = True
                    baseline_matched_div = None if saw_err else saw_match
            else:
                baseline_matched_div = False
    except SandboxError as exc:
        if l_s == 1:
            return AttributionResultV3(
                valid=True, evidence_complete=False, unknown_reason=f"invalid_match_sandbox:{exc}",
                a_s=0, f_s=0, w_s=0, l_s=1, w_out=w_out, l_out=l_out,
                reward_improved=reward_improved, reward_degraded=reward_degraded,
                success_flip=success_flip, success_regressed=success_regressed,
                tag="confirmed_harm", t_trig=t_trig, t_div=t_div, t_do_try=None, t_do=None,
                gap=None, baseline_matched_div=None, div_ok=div_ok,
            )
        return AttributionResultV3(
            valid=False, evidence_complete=False, unknown_reason=f"invalid_match_sandbox:{exc}",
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

    if l_s == 1:
        tag = "confirmed_harm"
    elif not evidence_complete:
        tag = "unknown_match_eval_error" if unknown_reason.startswith("match_eval_error:") else "unknown_missing_evidence"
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
