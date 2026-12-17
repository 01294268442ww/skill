"""Stage 1 v3 离线确定性测试 (零 LLM 调用, 不触碰 dev/test 或历史 runs/)。"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from cegis_skill.attribution import attribute_pair_v3
from cegis_skill.engine import (
    ALGO_V3,
    PROPOSER_SYSTEM_PROMPT_V3,
    run_stage1_train,
    summarize_train_ledger,
)
from cegis_skill.llm import LLMResponse
from cegis_skill.sandbox import (
    SandboxError,
    eval_match_v3,
    eval_trigger_v3,
    first_trigger_step_v3,
    parse_safe_match_v3,
    validate_skill_v3,
)
from cegis_skill.sanitize import (
    canonical_action_key,
    contains_sensitive_info,
    sanitize_params,
    sanitize_text,
)
from cegis_skill.types import ActionAttempt, Skill, StepRecord, TaskInfo, Trajectory

REPO_ROOT = Path(__file__).resolve().parent.parent


def _mk_skill(
    match_src: str,
    trigger_src: str = "len(history) >= 1",
    guidance: str = "Perform the verified corrective action once.",
    sid: str = "s_001",
    src_tid: str = "taskA",
    emb: list[float] | None = None,
) -> Skill:
    return Skill(
        id=sid,
        source_task_id=src_tid,
        embedding=emb if emb is not None else [1.0, 0.0, 0.0],
        trigger_src=trigger_src,
        match_src=match_src,
        guidance=guidance,
        status="pending",
        created_order=1,
    )


def _mk_step(
    step: int,
    actions: tuple[ActionAttempt, ...] | None,
    *,
    op: str = "act",
    ok: bool = True,
    obs: str = "ok",
    args: str = "",
) -> StepRecord:
    return StepRecord(step=step, op=op, args=args, ok=ok, obs=obs, apis=(), actions=actions)


def _mk_traj(
    tid: str,
    steps: list[StepRecord],
    reward: float,
    success: bool,
    *,
    infra_error: bool = False,
    comparable: bool = True,
    upper_bound: float | None = 1.0,
) -> Trajectory:
    return Trajectory(
        task_id=tid,
        steps=steps,
        reward=reward,
        success=success,
        prompt_tokens=10,
        completion_tokens=5,
        obs_hashes=[hashlib.sha256(f"{tid}:{s.step}".encode()).hexdigest() for s in steps],
        injected_skill_ids=[None] * len(steps),
        infra_error=infra_error,
        comparable=comparable,
        reward_upper_bound=upper_bound,
    )


def _run_scheme_b(run_dir: Path, out_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "eval_scheme_b_offline.py"),
            "--run-dir", str(run_dir),
            "--out", str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_restricted_match_v3_and_prompt_agnostic() -> None:
    forbidden_attrs = ("ok", "obs", "args", "code", "apis", "status", "reward", "success", "rejected")
    for attr in forbidden_attrs:
        with pytest.raises(SandboxError):
            parse_safe_match_v3(f"action.{attr}")
        ok, reason = validate_skill_v3(
            "len(history) >= 0",
            f"action.{attr}",
            "Do the corrective action.",
            [],
        )
        assert not ok and reason.startswith("sandbox_error:")

    # 允许的受限属性正常求值
    att = ActionAttempt(step=1, event_index=0, op="open", target="/door/1", params={"mode": "slow"}, ok=False, rejected=True)
    assert eval_match_v3('action.op == "open" and action.params.get("mode") == "slow"', att) is True
    assert eval_match_v3('action.target == "/door/1"', att) is True

    # 空泛 / 不引用 action / 含敏感字面量均被拦截
    assert validate_skill_v3("True", "True", "Do fix.", []) == (False, "vacuous_match_constant_true")
    assert validate_skill_v3("True", "1 == 1", "Do fix.", []) == (False, "vacuous_match_no_action_ref")
    ok_pii, r_pii = validate_skill_v3("True", 'action.op == "send"', "Email alice@example.com now.", [])
    assert not ok_pii and r_pii == "sensitive_info_in_guidance"

    # 缺少 actions 证据时拒绝校验
    missing_step = _mk_step(1, None)
    assert validate_skill_v3("True", 'action.op == "fix"', "Do fix.", [missing_step]) == (False, "missing_action_evidence")

    # 通用提示词不得预设基准应用名、API、HTTP 或 Python 动作源码
    low = PROPOSER_SYSTEM_PROMPT_V3.lower()
    for banned in ("appworld", "alfworld", "gmail", "spotify", "venmo", "http", "2xx", "python code", "api_docs", "task_id"):
        assert banned not in low, f"found banned term {banned!r} in PROPOSER_SYSTEM_PROMPT_V3"
    assert "api" not in low.replace("capital", "")  # sanity check no API phrasing


def test_sanitize_scrubs_before_truncate_and_redacts_params() -> None:
    secret_tok = "sk-1234567890abcdefghij"
    raw = f"prefix sk-1234567890abcdefghij alice@example.com Bearer eyJhbGciOiJIUzI1NiJ9.abcdef.ghijkl +1 (555) 234-5678 password='mysecret'"
    scrubbed = sanitize_text(raw, max_len=60)
    assert "sk-123456" not in scrubbed
    assert "alice@example.com" not in scrubbed
    assert "eyJhbGciOi" not in scrubbed
    assert "mysecret" not in scrubbed
    assert "555" not in scrubbed
    assert not contains_sensitive_info(scrubbed)

    # 即使长度卡在密钥中间, 先脱敏再截断也不会泄露前半截
    edge = "a" * 18 + " " + secret_tok
    assert "sk-1234" not in sanitize_text(edge, max_len=27)

    # 参数白名单脱敏
    params = sanitize_params({
        "mode": "fast",
        "count": 3,
        "password": "pw",
        "access_token": "tok",
        "user_email": "bob@example.com",
        "note": "private note",
        "long_field": "x" * 80,
        "nested": {"api_key": "k", "k2": 2},
    })
    assert params["mode"] == "fast" and params["count"] == 3
    assert params["password"] == "<REDACTED>"
    assert params["access_token"] == "<REDACTED>"
    assert params["user_email"] == "<REDACTED>"
    assert params["note"] == "<REDACTED>"
    assert params["long_field"] == "<TEXT_REDACTED>"
    assert params["nested"]["api_key"] == "<REDACTED>"
    assert params["nested"]["k2"] == 2

    # ISO 日期不应误触发电话脱敏
    assert not contains_sensitive_info("2023-05-18 12:30:00")


def test_attribution_v3_single_step_multi_action_and_edge_cases() -> None:
    s_fix = _mk_skill('action.op == "submit" and action.params.get("verified") == True')

    # 1) 同一步先失败再成功 -> A_s=1, F_s=1, W_A=0
    t0 = _mk_traj("t1", [
        _mk_step(1, (ActionAttempt(1, 0, "inspect", "/item"),)),
        _mk_step(2, (ActionAttempt(2, 0, "submit", "/item", {"verified": False}),)),
    ], 0.0, False)
    t1_fail_then_ok = _mk_traj("t1", [
        _mk_step(1, (ActionAttempt(1, 0, "inspect", "/item"),)),
        _mk_step(2, (
            ActionAttempt(2, 0, "submit", "/item", {"verified": True}, ok=False, rejected=False),
            ActionAttempt(2, 1, "submit", "/item", {"verified": True}, ok=True, rejected=False),
        )),
    ], 1.0, True)
    r1 = attribute_pair_v3(t0, t1_fail_then_ok, s_fix, 2, prefix_ok=True)
    assert r1.valid and r1.a_s == 1 and r1.f_s == 1 and r1.w_s == 0 and r1.w_out == 1
    assert r1.tag == "credit_rejected_first_attempt_failed"

    # 2) 同一步先 rejected 再成功 -> A_s=1, F_s=1, W_A=0
    t1_rej_then_ok = _mk_traj("t1", [
        _mk_step(1, (ActionAttempt(1, 0, "inspect", "/item"),)),
        _mk_step(2, (
            ActionAttempt(2, 0, "submit", "/item", {"verified": True}, ok=True, rejected=True),
            ActionAttempt(2, 1, "submit", "/item", {"verified": True}, ok=True, rejected=False),
        )),
    ], 1.0, True)
    r2 = attribute_pair_v3(t0, t1_rej_then_ok, s_fix, 2, prefix_ok=True)
    assert r2.a_s == 1 and r2.f_s == 1 and r2.w_s == 0

    # 3) 仅准备动作 / 文本提及未执行 (actions=()) -> A_s=0, W_A=0
    t1_unexec = _mk_traj("t1", [
        _mk_step(1, (ActionAttempt(1, 0, "inspect", "/item"),)),
        _mk_step(2, (), ok=False, obs="I will submit verified=True"),
        _mk_step(3, (ActionAttempt(3, 0, "prep", "/item"),)),
    ], 1.0, True)
    r3 = attribute_pair_v3(t0, t1_unexec, s_fix, 2, prefix_ok=True)
    assert r3.valid and r3.a_s == 0 and r3.w_s == 0 and r3.tag == "credit_rejected_not_A_s"

    # 4) 双方未执行文本均为空 () -> 无分叉
    t0_empty_txt = _mk_traj("t1", [_mk_step(1, (), ok=False, obs="bad A")], 0.0, False)
    t1_empty_txt = _mk_traj("t1", [_mk_step(1, (), ok=False, obs="bad B with submit")], 1.0, True)
    r4 = attribute_pair_v3(t0_empty_txt, t1_empty_txt, s_fix, 1, prefix_ok=True)
    assert r4.valid and r4.t_div is None and r4.w_s == 0 and r4.l_s == 0
    assert r4.tag == "credit_rejected_no_divergence"

    # 5) 基线在 t_div 已匹配目标动作 (baseline_matched_div=True) -> W_A=0
    t0_same_op = _mk_traj("t1", [
        _mk_step(1, (ActionAttempt(1, 0, "submit", "/item", {"verified": True}, ok=False, rejected=True),), ok=False),
    ], 0.0, False)
    t1_other_param = _mk_traj("t1", [
        _mk_step(1, (ActionAttempt(1, 0, "submit", "/item", {"verified": True}, ok=True, rejected=False),), ok=True),
    ], 1.0, True)
    # 规范化动作键相同 (params/op/target 相同) -> 无分叉; 再测参数多一无关字段导致分叉但 baseline 已匹配
    t1_extra_param = _mk_traj("t1", [
        _mk_step(1, (ActionAttempt(1, 0, "submit", "/item", {"verified": True, "retry": 1}, ok=True, rejected=False),), ok=True),
    ], 1.0, True)
    assert canonical_action_key(t0_same_op.steps[0].actions[0]) != canonical_action_key(t1_extra_param.steps[0].actions[0])
    r5 = attribute_pair_v3(t0_same_op, t1_extra_param, s_fix, 1, prefix_ok=True)
    assert r5.t_div == 1 and r5.baseline_matched_div is True and r5.w_s == 0
    assert r5.tag == "credit_rejected_baseline_matched_div"

    # 6) 延迟分叉 (t_div > t_trig) 且 gap == 0 -> 合法 W_A=1
    t0_delay = _mk_traj("t1", [
        _mk_step(1, (ActionAttempt(1, 0, "inspect", "/item"),)),
        _mk_step(2, (ActionAttempt(2, 0, "read", "/item"),)),
        _mk_step(3, (ActionAttempt(3, 0, "submit", "/item", {"verified": False}),)),
    ], 0.0, False)
    t1_delay = _mk_traj("t1", [
        _mk_step(1, (ActionAttempt(1, 0, "inspect", "/item"),)),
        _mk_step(2, (ActionAttempt(2, 0, "read", "/item"),)),
        _mk_step(3, (ActionAttempt(3, 0, "submit", "/item", {"verified": True}),)),
    ], 1.0, True)
    r6 = attribute_pair_v3(t0_delay, t1_delay, s_fix, 2, prefix_ok=True)
    assert r6.t_trig == 2 and r6.t_div == 3 and r6.t_do == 3 and r6.gap == 0 and r6.w_s == 1

    # 7) 前缀失配 / infra_error / 不可比 -> valid=False
    r7a = attribute_pair_v3(t0, t1_delay, s_fix, 2, prefix_ok=False)
    r7b = attribute_pair_v3(_mk_traj("t1", t0.steps, 0.0, False, infra_error=True), t1_delay, s_fix, 2, prefix_ok=True)
    r7c = attribute_pair_v3(t0, _mk_traj("t1", t1_delay.steps, 1.0, True, comparable=False), s_fix, 2, prefix_ok=True)
    assert not r7a.valid and r7a.tag == "invalid_prefix_mismatch"
    assert not r7b.valid and r7b.tag == "invalid_infra_error"
    assert not r7c.valid and r7c.tag == "invalid_uncomparable"

    # 8) 满分受损 -> L=1
    t0_ceil = _mk_traj("t1", [_mk_step(1, (ActionAttempt(1, 0, "safe", "/a"),))], 1.0, True)
    t1_harm = _mk_traj("t1", [_mk_step(1, (ActionAttempt(1, 0, "bad", "/a"),))], 0.0, False)
    r8 = attribute_pair_v3(t0_ceil, t1_harm, s_fix, 1, prefix_ok=True)
    assert r8.valid and r8.l_s == 1 and r8.w_s == 0 and r8.success_regressed and r8.tag == "confirmed_harm"

    # 9) 缺失动作证据: 无法授胜 (W_A=0, unknown_missing_evidence), 但已知分叉受损仍计 L=1
    t0_miss = _mk_traj("t1", [
        _mk_step(1, (ActionAttempt(1, 0, "a", "/1"),)),
        _mk_step(2, None),
    ], 0.0, False)
    t1_miss = _mk_traj("t1", [
        _mk_step(1, (ActionAttempt(1, 0, "b", "/1"),)),
        _mk_step(2, (ActionAttempt(2, 0, "submit", "/item", {"verified": True}),)),
    ], 1.0, True)
    r9a = attribute_pair_v3(t0_miss, t1_miss, s_fix, 1, prefix_ok=True)
    assert r9a.valid and not r9a.evidence_complete and r9a.w_s == 0 and r9a.tag == "unknown_missing_evidence"

    t0_miss_harm = _mk_traj("t1", [
        _mk_step(1, (ActionAttempt(1, 0, "a", "/1"),)),
        _mk_step(2, None),
    ], 1.0, True)
    t1_miss_harm = _mk_traj("t1", [
        _mk_step(1, (ActionAttempt(1, 0, "b", "/1"),)),
        _mk_step(2, (ActionAttempt(2, 0, "c", "/1"),)),
    ], 0.0, False)
    r9b = attribute_pair_v3(t0_miss_harm, t1_miss_harm, s_fix, 1, prefix_ok=True)
    assert r9b.valid and not r9b.evidence_complete and r9b.t_div == 1 and r9b.l_s == 1 and r9b.tag == "confirmed_harm"


def test_scheme_a_vs_b_gap_boundaries_and_readonly_legacy(tmp_path: Path) -> None:
    s_fix = _mk_skill('action.op == "fix"')
    t0 = _mk_traj("t", [_mk_step(1, (ActionAttempt(1, 0, "bad"),))], 0.0, False)

    audit_rows: list[dict] = []
    for gap, div_ok in ((0, True), (0, False), (1, True), (1, False), (2, True), (2, False), (6, True), (6, False)):
        plus_steps = []
        if gap == 0:
            plus_steps.append(_mk_step(1, (ActionAttempt(1, 0, "fix", ok=div_ok, rejected=not div_ok),), ok=div_ok))
        else:
            plus_steps.append(_mk_step(1, (ActionAttempt(1, 0, "prep", ok=div_ok, rejected=not div_ok),), ok=div_ok))
            for k in range(2, 1 + gap):
                plus_steps.append(_mk_step(k, (ActionAttempt(k, 0, f"mid_{k}"),), ok=True))
            plus_steps.append(_mk_step(1 + gap, (ActionAttempt(1 + gap, 0, "fix"),), ok=True))
        t1 = _mk_traj("t", plus_steps, 1.0, True)
        attr = attribute_pair_v3(t0, t1, s_fix, 1, prefix_ok=True)
        # 校验方案 A 边界
        if gap == 0 and div_ok:
            assert attr.w_s == 1
        elif gap == 0 and not div_ok:
            assert attr.w_s == 0 and attr.a_s == 0
        elif gap == 1 and div_ok:
            assert attr.w_s == 1
        else:
            assert attr.w_s == 0

        audit_rows.append({
            "pair_id": f"p_{gap}_{div_ok}",
            "pair_type": "cross_task",
            "task_id": f"t_{gap}_{div_ok}",
            "skill_id": "s_001",
            "valid": attr.valid,
            "evidence_complete": attr.evidence_complete,
            "unknown_reason": attr.unknown_reason,
            "reward_improved": attr.reward_improved,
            "baseline_reward": 0.0,
            "branch_reward": 1.0,
            "baseline_success": False,
            "branch_success": True,
            "success_flip": True,
            "t_trig": attr.t_trig,
            "t_div": attr.t_div,
            "t_do_try": attr.t_do_try,
            "t_do": attr.t_do,
            "gap": attr.gap,
            "A_s": attr.a_s,
            "F_s": attr.f_s,
            "baseline_matched_div": attr.baseline_matched_div,
            "div_ok": attr.div_ok,
            "W_out": attr.w_out,
            "W_A": attr.w_s,
            "L": attr.l_s,
        })

    # 加一条缺少证据的记录, B 也必须标记 unknown
    audit_rows.append({
        "pair_id": "p_unk",
        "pair_type": "source",
        "task_id": "t_unk",
        "skill_id": "s_001",
        "valid": True,
        "evidence_complete": False,
        "unknown_reason": "missing_action_evidence",
        "W_out": 1,
        "A_s": 1,
        "F_s": 0,
        "t_div": 1,
        "t_do": 7,
        "gap": 6,
        "baseline_matched_div": None,
        "div_ok": None,
        "W_A": 0,
        "L": 0,
    })

    run_dir = tmp_path / "v3_run"
    run_dir.mkdir()
    audit_file = run_dir / "pair_audit.jsonl"
    audit_file.write_text("\n".join(json.dumps(r) for r in audit_rows) + "\n", encoding="utf-8")
    before_bytes = audit_file.read_bytes()
    before_mtime = audit_file.stat().st_mtime_ns

    # 禁止输出写入 run_dir 内
    bad = _run_scheme_b(run_dir, run_dir / "scheme_b.json")
    assert bad.returncode != 0 and "refusing to write output inside run_dir" in bad.stderr

    out_json = tmp_path / "out" / "scheme_b.json"
    ok_res = _run_scheme_b(run_dir, out_json)
    assert ok_res.returncode == 0, ok_res.stderr
    report = json.loads(out_json.read_text(encoding="utf-8"))
    xc = report["cross_task"]
    assert xc["determinable"] == 8 and xc["unknown"] == 0
    assert xc["w_a_count"] == 2  # gap=0/True, gap=1/True
    assert xc["w_b_count"] == 4  # + gap=2/True, gap=6/True (gap=2/6 False 仍被拒!)
    assert xc["a_subset_of_b_verified"] is True
    assert xc["audit_consistency_mismatches"] == 0
    assert [a["pair_id"] for a in xc["b_only_additions"]] == ["p_2_True", "p_6_True"]
    assert report["source"]["unknown"] == 1 and report["source"]["w_b_count"] == 0

    # 确认 run_dir 字节与 mtime 未变
    assert audit_file.read_bytes() == before_bytes
    assert audit_file.stat().st_mtime_ns == before_mtime

    # 旧版 v2 日志 (模拟 s_047 gap=6) -> 标记 unknown, 不追认
    legacy_dir = tmp_path / "legacy_v2"
    legacy_dir.mkdir()
    ev_path = legacy_dir / "events.jsonl"
    st_path = legacy_dir / "state.json"
    ev_path.write_text(json.dumps({
        "task_id": "ce359b5_1",
        "pair": {"skill_id": "s_047", "valid": True, "tag": "false_credit_ambiguous_or_fallback", "W_s": 0, "W_out": 1},
    }) + "\n", encoding="utf-8")
    st_path.write_text(json.dumps({
        "config": {"algo_version": "stage1_v2_trigger_first"},
        "train_pairs": [{
            "valid": True, "a_s": 1, "d_s": 0, "f_s": 0, "w_s": 0, "l_s": 0,
            "w_out": 1, "l_out": 0, "tag": "false_credit_ambiguous_or_fallback",
            "t_trig": 1, "t_div": 1, "t_do": 7, "t_do_try": 7,
        }],
    }), encoding="utf-8")
    legacy_out = tmp_path / "legacy_b.json"
    res_l = _run_scheme_b(legacy_dir, legacy_out)
    assert res_l.returncode == 0, res_l.stderr
    rep_l = json.loads(legacy_out.read_text(encoding="utf-8"))
    assert rep_l["cross_task"]["unknown"] == 1 and rep_l["cross_task"]["determinable"] == 0
    assert rep_l["cross_task"]["w_b_count"] == 0
    assert rep_l["cross_task"]["unknown_records"][0]["legacy_gap_only"] == 6


class _NonAPIEnv:
    """模拟非 API 命令环境: scenario_id=None, reward_upper_bound=None, 含敏感文本测试脱敏。"""

    def __init__(self) -> None:
        self._tid = ""
        self._steps: list[StepRecord] = []
        self._hashes: list[str] = []
        self._guided = False
        self._branch_idx = 0

    def reset(self, task_id: str, max_interactions: int = 30) -> None:
        self._tid = task_id
        self._steps = []
        self._hashes = []
        self._guided = False

    def step(self, cmd: str) -> tuple[StepRecord, str, bool]:
        t = len(self._steps) + 1
        if "FIX" in cmd:
            self._guided = True
            att = ActionAttempt(t, 0, "run_cmd", "slot_a", {"mode": "fix", "password": "secret_pw"}, ok=True, rejected=False)
            obs = "done alice@example.com sk-1234567890abcdef"
        elif cmd == "RAW_CODE_ONLY":
            att = ActionAttempt(t, 0, "noop", "slot_a", {"flag": 0}, ok=True, rejected=False)
            obs = "raw_secret_obs password=topsecret"
        else:
            att = ActionAttempt(t, 0, "run_cmd", "slot_a", {"mode": "old"}, ok=True, rejected=False)
            obs = "still broken"
        rec = StepRecord(step=t, op=att.op, args=f"RAW_PY_SECRET_{cmd}", ok=True, obs=obs, apis=(), actions=(att,))
        h = hashlib.sha256(f"{self._tid}:{t}:{att.op}:{att.params.get('mode')}".encode()).hexdigest()
        self._steps.append(rec)
        self._hashes.append(h)
        return rec, h, t >= 2

    def replay_prefix(self, task_id: str, codes, expected_hashes, max_interactions: int = 30):
        self.reset(task_id, max_interactions=max_interactions)
        ok = True
        for i, c in enumerate(codes):
            _, h, _ = self.step(c)
            if i < len(expected_hashes) and h != expected_hashes[i]:
                ok = False
        return ok, list(self._steps), list(self._hashes), len(self._steps) >= 2

    def evaluate(self):
        # reward 与 success 分离测试: 第一题未修复时 reward=0.4 success=False, 修复后 reward=1.0 success=True
        if self._guided:
            return 1.0, True, {}  # 无 reward_upper_bound -> unknown_upper_bound
        return 0.4, False, {}


class _FakeLLM:
    def __init__(self) -> None:
        self.proposer_calls: list[list[dict[str, str]]] = []
        self._p_idx = 0

    def chat_actor(self, messages: list[dict[str, str]]) -> LLMResponse:
        payload = json.loads(messages[-1]["content"])
        hint = payload.get("hint_for_this_step_only", "")
        if hint and "good_fix" in hint:
            return LLMResponse("FIX", "", "mock", 20, 5, 0, 0.0, "stop")
        return LLMResponse("OLD", "", "mock", 20, 5, 0, 0.0, "stop")

    def chat_proposer(self, messages: list[dict[str, str]]) -> LLMResponse:
        self.proposer_calls.append(messages)
        idx = self._p_idx
        self._p_idx += 1
        if idx == 0:
            # 第一次故意给出会在原题触发但无法修复的假设 -> 触发 retry 反馈
            obj = {
                "abstain": False,
                "trigger_py": "len(history) == 1",
                "match_py": 'action.op == "run_cmd" and action.params.get("mode") == "fix"',
                "guidance": "wrong_hint without keyword",
            }
            return LLMResponse(json.dumps(obj), "", "mock", 50, 30, 15, 0.0, "stop")
        if idx == 1:
            # 第二次给出有效修复 -> 写入 pending
            obj = {
                "abstain": False,
                "trigger_py": "len(history) == 1",
                "match_py": 'action.op == "run_cmd" and action.params.get("mode") == "fix"',
                "guidance": "Apply good_fix mode on slot_a.",
            }
            return LLMResponse(json.dumps(obj), "", "mock", 60, 40, 20, 0.0, "stop")
        return LLMResponse(json.dumps({"abstain": True}), "", "mock", 10, 5, 0, 0.0, "stop")


def _build_msgs(task: TaskInfo, history, guidance: str | None = None):
    d = {"task": task.instruction, "step": len(history) + 1}
    if guidance:
        d["hint_for_this_step_only"] = guidance
    return [{"role": "user", "content": json.dumps(d)}]


def _embed(_texts):
    return np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32)


def test_stage1_v3_end_to_end_desensitized_and_strict_resume(tmp_path: Path) -> None:
    tasks = [TaskInfo(task_id=f"plain-{i}", instruction=f"Run step {i} alice@example.com") for i in range(3)]
    meta = {"llm_config": {"model": "mock"}, "embed_config": {"model": "mock"}}

    # 1) 不中断运行
    full_dir = tmp_path / "full"
    env_full = _NonAPIEnv()
    llm_full = _FakeLLM()
    v1, p1, s1, l1 = run_stage1_train(
        tasks, env_full, llm_full, _embed, _build_msgs, lambda x: x,
        tau=0.80, r_max=2, n_pair=4, k_win=2, max_steps=4,
        algo_version=ALGO_V3, checkpoint_dir=full_dir, resume_meta=meta,
    )
    assert len(p1) == 1 and not v1 and not s1
    # 确认 retry 反馈收到上一假设与动作差异, 且不含原始代码/密钥/邮箱
    assert len(llm_full.proposer_calls) == 2
    retry_user = json.loads(llm_full.proposer_calls[1][-1]["content"])
    assert "previous_attempt_feedback" in retry_user
    assert retry_user["previous_attempt_feedback"]["previous_hypothesis"]["guidance"] == "wrong_hint without keyword"
    assert "baseline_actions_from_trig" in retry_user["previous_attempt_feedback"]
    retry_raw = json.dumps(retry_user)
    for leaked in ("RAW_PY_SECRET", "secret_pw", "topsecret", "alice@example.com", "sk-123456"):
        assert leaked not in retry_raw

    # 确认 pair_audit.jsonl 严格白名单脱敏且不含 Scheme B 字段
    audit_text = (full_dir / "pair_audit.jsonl").read_text(encoding="utf-8")
    for leaked in ("RAW_PY_SECRET", "secret_pw", "topsecret", "alice@example.com", "sk-123456", "W_B", "scheme_b"):
        assert leaked not in audit_text
    audit_lines = [json.loads(ln) for ln in audit_text.splitlines() if ln.strip()]
    assert len(audit_lines) == 4  # 2 source attempts + 2 cross-task pairs
    assert audit_lines[0]["pair_type"] == "source" and audit_lines[0]["decision"] == "rejected"
    assert audit_lines[1]["pair_type"] == "source" and audit_lines[1]["decision"] == "admitted_pending"
    assert audit_lines[2]["pair_type"] == "cross_task" and audit_lines[2]["same_scenario"] is None
    assert audit_lines[2]["reward_upper_bound"] is None

    # summary 校验 unknown_scenario / unknown_upper_bound / cost 拆分 / 不含 Scheme B
    summary = json.loads((full_dir / "summary.json").read_text(encoding="utf-8"))
    assert "unknown_scenario" in summary["transfer_breakdown"]
    assert summary["transfer_breakdown"]["unknown_scenario"]["pairs"] == 2
    assert "unknown_upper_bound" in summary["pair_ceiling_split"]
    assert summary["pair_ceiling_split"]["unknown_upper_bound"]["pairs"] == 2
    assert summary["retry_count"] == 1 and summary["retry_cost_tokens"] > 0
    assert summary["candidate_count"] == 1 and summary["cost_per_candidate"] > 0
    assert summary["success_flips"] == 2 and summary["reward_improvements"] == 2
    assert "W_B" not in json.dumps(summary)

    # 2) 分两段断点续跑 -> 必须与不中断完全等价
    res_dir = tmp_path / "resumed"
    run_stage1_train(
        tasks[:1], _NonAPIEnv(), _FakeLLM(), _embed, _build_msgs, lambda x: x,
        tau=0.80, r_max=2, n_pair=4, k_win=2, max_steps=4,
        algo_version=ALGO_V3, checkpoint_dir=res_dir, resume_meta=meta,
    )
    # 恢复前先校验 3 类错配均抛 ValueError
    with pytest.raises(ValueError, match="config mismatch"):
        run_stage1_train(
            tasks, _NonAPIEnv(), _FakeLLM(), _embed, _build_msgs, lambda x: x,
            tau=0.75, r_max=2, n_pair=4, k_win=2, max_steps=4,
            algo_version=ALGO_V3, checkpoint_dir=res_dir, resume_meta=meta,
        )
    with pytest.raises(ValueError, match="resume_meta mismatch"):
        run_stage1_train(
            tasks, _NonAPIEnv(), _FakeLLM(), _embed, _build_msgs, lambda x: x,
            tau=0.80, r_max=2, n_pair=4, k_win=2, max_steps=4,
            algo_version=ALGO_V3, checkpoint_dir=res_dir,
            resume_meta={"llm_config": {"model": "other"}, "embed_config": {"model": "mock"}},
        )
    with pytest.raises(ValueError, match="task prefix mismatch"):
        run_stage1_train(
            [tasks[1], tasks[0], tasks[2]], _NonAPIEnv(), _FakeLLM(), _embed, _build_msgs, lambda x: x,
            tau=0.80, r_max=2, n_pair=4, k_win=2, max_steps=4,
            algo_version=ALGO_V3, checkpoint_dir=res_dir, resume_meta=meta,
        )

    # 合法续跑剩余题目
    llm_res = _FakeLLM()
    llm_res._p_idx = 2
    v2, p2, s2, l2 = run_stage1_train(
        tasks, _NonAPIEnv(), llm_res, _embed, _build_msgs, lambda x: x,
        tau=0.80, r_max=2, n_pair=4, k_win=2, max_steps=4,
        algo_version=ALGO_V3, checkpoint_dir=res_dir, resume_meta=meta,
    )
    assert [s.to_dict() for s in v2] == [s.to_dict() for s in v1]
    assert [s.to_dict() for s in p2] == [s.to_dict() for s in p1]
    assert [s.to_dict() for s in s2] == [s.to_dict() for s in s1]
    assert (res_dir / "events.jsonl").read_text(encoding="utf-8") == (full_dir / "events.jsonl").read_text(encoding="utf-8")
    assert (res_dir / "pair_audit.jsonl").read_text(encoding="utf-8") == (full_dir / "pair_audit.jsonl").read_text(encoding="utf-8")
    assert (res_dir / "summary.json").read_text(encoding="utf-8") == (full_dir / "summary.json").read_text(encoding="utf-8")
    assert (res_dir / "state.json").read_text(encoding="utf-8") == (full_dir / "state.json").read_text(encoding="utf-8")

    # 离线 Scheme B 可直接消费 v3 pair_audit.jsonl 且保证 A == B (本例 gap 全为 0)
    b_out = tmp_path / "b_v3.json"
    b_res = _run_scheme_b(full_dir, b_out)
    assert b_res.returncode == 0, b_res.stderr
    b_rep = json.loads(b_out.read_text(encoding="utf-8"))
    assert b_rep["source"]["determinable"] == 2 and b_rep["source"]["w_a_count"] == 1 and b_rep["source"]["w_b_count"] == 1
    assert b_rep["cross_task"]["determinable"] == 2 and b_rep["cross_task"]["w_a_count"] == 2 and b_rep["cross_task"]["w_b_count"] == 2


def test_real_appworld_worker_emits_ordered_sanitized_actions() -> None:
    py_bin = os.environ.get("APPWORLD_PYTHON", "/root/ww/envs/appworld_env/bin/python")
    aw_root = os.environ.get("APPWORLD_ROOT", "/root/ww/appworld_data")
    if not (Path(py_bin).exists() and Path(aw_root).exists()):
        pytest.skip("AppWorld environment not available locally")

    from cegis_skill.envs.appworld_env import AppWorldClient

    env = AppWorldClient(python_bin=py_bin, appworld_root=aw_root, allowed_splits=frozenset({"train"}))
    try:
        tasks = env.load_split("train")[:1]
        task = tasks[0]
        assert task.scenario_id is not None and task.scenario_id != ""
        env.reset(task.task_id, max_interactions=5)
        # 单步执行重复调用 + 失败/拒绝调用 + 传入敏感字段
        code = (
            "print(apis.api_docs.show_api_descriptions(app_name='spotify'))\n"
            "print(apis.api_docs.show_api_descriptions(app_name='spotify'))\n"
            "try:\n"
            "    apis.spotify.login(username='alice@example.com', password='secret_value_123')\n"
            "except Exception:\n"
            "    pass\n"
        )
        rec, _, _ = env.step(code)
        assert rec.actions is not None and len(rec.actions) >= 2
        assert [a.event_index for a in rec.actions] == list(range(len(rec.actions)))
        # 保留重复调用 (不得去重)
        ops = [a.op for a in rec.actions]
        assert ops.count("api_docs.show_api_descriptions") == 2 or ops[0] == ops[1]
        # 脱敏核查: 严禁明文密码或邮箱进入 actions
        dumped = json.dumps([a.to_dict() for a in rec.actions], ensure_ascii=False)
        assert "secret_value_123" not in dumped
        assert "alice@example.com" not in dumped
        # 空代码产生 actions=()
        rec_empty, _, _ = env.step("")
        assert rec_empty.actions == ()
        # evaluate 返回 reward_upper_bound == 1.0
        _, _, eval_meta = env.evaluate()
        assert eval_meta.get("reward_upper_bound") == 1.0
    finally:
        env.close()
