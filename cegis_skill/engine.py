"""Stage 1 核心引擎: 支持 stage1_v2_trigger_first (默认) 与 stage1_v1_tau_gated (保留消融)。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from cegis_skill.attribution import AttributionResult, admit_decision, attribute_pair, compute_fcr
from cegis_skill.embedder import cos
from cegis_skill.llm import GatewayBreakerError, LLMClientProtocol
from cegis_skill.sandbox import eval_trigger, first_trigger_step, validate_skill
from cegis_skill.types import Skill, StepRecord, TaskInfo, Trajectory

PROPOSER_SYSTEM_PROMPT = """You synthesize a minimal, falsifiable behavioral patch (skill) from a failed agent trajectory.
The agent interacts with an environment where every logged step has read-only fields:
  step (int, 1-indexed), op (str, last API called or "python"), args (str, executed Python code),
  code (str, alias of args), ok (bool, True if no error and HTTP 2xx), obs (str, truncated output),
  apis (tuple[str], unique API names called in this step).

Output ONLY one JSON object:
{
  "abstain": false,
  "trigger_py": "<one-line read-only Python boolean expression using `task` (str) and `history` (list of prior steps)>",
  "match_py": "<one-line read-only Python boolean expression using `action` (the step executed after injection)>",
  "guidance": "<concise <=50 tokens instruction telling the actor what to do on that step>"
}
Rules:
1. Both trigger_py and match_py MUST be single-line expressions using ONLY safe builtins
   (len, any, all, str, int, float, bool, min, max, sum, set, list, tuple, sorted),
   safe string/dict methods (lower, upper, strip, startswith, endswith, split, count, find, get, keys, values, items),
   and step attributes (step, op, args, code, ok, obs, apis). Bounded read-only comprehensions
   (e.g. `any(h.op == "..." for h in history)`, max depth 2) are allowed; imports, assignments,
   walrus (`:=`), statements, and lambdas are forbidden.
2. trigger_py must evaluate to True at the exact decision step BEFORE the failure happened (history = steps[:t-1]).
3. match_py must return True ONLY when the actor follows the proposed corrective action, and MUST return False
   on the baseline's mistaken action at that step (never write vacuous expressions like `True`).
4. Generalization rules:
   - trigger_py MUST prioritize reusable API call history (`op`/`apis`), execution status (`ok`), error types,
     and missing required prerequisite operations. Avoid relying on single-task phrasing in `task`,
     incidental output substrings, or instance-specific literals.
   - guidance and match_py MUST NOT hardcode task-specific instance values such as email addresses,
     user IDs, product/song names, or specific person names.
5. If no clear, generalizable fix exists, set "abstain": true.
"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

ALGO_V1 = "stage1_v1_tau_gated"
ALGO_V2 = "stage1_v2_trigger_first"
VALID_ALGO_VERSIONS = frozenset({ALGO_V1, ALGO_V2})


def scenario_id(task_id: str) -> str:
    return task_id.rsplit("_", 1)[0] if "_" in task_id else task_id


def _is_same_scenario(src_task_id: str, dst_task_id: str) -> bool:
    return scenario_id(src_task_id) == scenario_id(dst_task_id)


def _check_algo_version(algo_version: str) -> None:
    if algo_version not in VALID_ALGO_VERSIONS:
        raise ValueError(f"unsupported algo_version={algo_version!r}; expected one of {sorted(VALID_ALGO_VERSIONS)}")


@dataclass(frozen=True)
class EpisodeWatch:
    locked_skill: Skill | None = None
    t_trig: int | None = None
    pending_pool_at_start: int = 0
    tau_neighbor_pending_at_start: int = 0
    lock_step_hit_ids: tuple[str, ...] = ()
    pending_competitions: tuple[dict[str, Any], ...] = ()
    verified_injections: tuple[dict[str, Any], ...] = ()


def _cos_list(a: Sequence[float], b: Sequence[float]) -> float:
    return cos(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32))


def _first_fifo(pending: Sequence[Skill], e_q: Sequence[float], tau: float) -> Skill | None:
    hits = [s for s in pending if _cos_list(e_q, s.embedding) >= tau]
    if not hits:
        return None
    return min(hits, key=lambda s: s.created_order)


def _select_verified_for_step(
    verified: Sequence[Skill],
    e_q: Sequence[float],
    task_instruction: str,
    history: Sequence[StepRecord],
    used_ids: set[str],
    tau: float,
    *,
    use_tau_gate: bool = False,
) -> tuple[Skill | None, float | None]:
    """纯 Python 筛活跃正式技能集: v1 启用 cos>=tau, v2 由 trigger_py 主导 (sim 仅作排序)。"""
    active: list[tuple[float, Skill]] = []
    for s in verified:
        if s.id in used_ids:
            continue
        sim = float(_cos_list(e_q, s.embedding))
        if use_tau_gate and sim < tau:
            continue
        try:
            hit = eval_trigger(s.trigger_src, task_instruction, history)
        except Exception:
            hit = False
        if hit:
            active.append((sim, s))
    if not active:
        return None, None
    max_wins = max(s.wins for _, s in active)
    top_w = [(sim, s) for sim, s in active if s.wins == max_wins]
    max_sim = max(sim for sim, _ in top_w)
    top_s = [(sim, s) for sim, s in top_w if abs(sim - max_sim) <= 1e-12]
    top_s.sort(key=lambda x: x[1].id)
    return top_s[0][1], top_s[0][0]


def run_episode(
    env: Any,
    task: TaskInfo,
    llm: LLMClientProtocol,
    build_messages: Callable[..., list[dict[str, str]]],
    parse_action: Callable[[str], str],
    *,
    verified_skills: Sequence[Skill],
    e_q: Sequence[float],
    tau: float,
    max_steps: int,
    pending_skills: Sequence[Skill] = (),
    s_watch: Skill | None = None,
    algo_version: str = ALGO_V2,
    use_step0_static: bool = False,
) -> tuple[Trajectory, EpisodeWatch]:
    """主跑: v2 按步扫描待验库并在首个无冲突触发步按 FIFO 盲锁唯一候选; 锁定后不可变更。"""
    _check_algo_version(algo_version)
    use_tau_gate = (algo_version == ALGO_V1)

    env.reset(task.task_id, max_interactions=max_steps)
    steps: list[StepRecord] = []
    obs_hashes: list[str] = []
    injected_ids: list[str | None] = []
    used_ids: set[str] = set()
    p_tok = c_tok = r_tok = 0

    if algo_version == ALGO_V1:
        watch_candidates = [s_watch] if s_watch is not None else []
    else:
        watch_candidates = sorted(pending_skills, key=lambda s: s.created_order)
    pending_pool_at_start = len(pending_skills) if algo_version == ALGO_V2 else (1 if s_watch is not None else 0)
    tau_nbr_at_start = sum(
        1 for s in (pending_skills if algo_version == ALGO_V2 else watch_candidates)
        if _cos_list(e_q, s.embedding) >= tau
    )

    locked_skill: Skill | None = None
    t_trig_watch: int | None = None
    lock_step_hit_ids: tuple[str, ...] = ()
    pending_competitions: list[dict[str, Any]] = []
    verified_injections: list[dict[str, Any]] = []

    static_guidance = (
        "\n".join(f"- {s.guidance}" for s in verified_skills)
        if (use_step0_static and verified_skills)
        else None
    )

    def _make_watch() -> EpisodeWatch:
        return EpisodeWatch(
            locked_skill=locked_skill,
            t_trig=t_trig_watch,
            pending_pool_at_start=pending_pool_at_start,
            tau_neighbor_pending_at_start=tau_nbr_at_start,
            lock_step_hit_ids=lock_step_hit_ids,
            pending_competitions=tuple(pending_competitions),
            verified_injections=tuple(verified_injections),
        )

    for t in range(1, max_steps + 1):
        s_star: Skill | None = None
        s_star_sim: float | None = None
        if not use_step0_static and verified_skills:
            s_star, s_star_sim = _select_verified_for_step(
                verified_skills, e_q, task.instruction, steps, used_ids, tau, use_tau_gate=use_tau_gate
            )
            if s_star is not None:
                used_ids.add(s_star.id)
                verified_injections.append({
                    "step": t,
                    "skill_id": s_star.id,
                    "source_task_id": s_star.source_task_id,
                    "same_scenario": _is_same_scenario(s_star.source_task_id, task.task_id),
                    "task_similarity": round(float(s_star_sim), 6) if s_star_sim is not None else None,
                })

        # 途中盲锁: 仅在未锁定前按步骤可见历史检查; 同一步正式技能优先; 锁定后绝不换人
        if watch_candidates and locked_skill is None and not use_step0_static:
            hits: list[Skill] = []
            for cand in watch_candidates:
                try:
                    if eval_trigger(cand.trigger_src, task.instruction, steps):
                        hits.append(cand)
                except Exception:
                    pass
            if hits:
                hit_ids = [s.id for s in hits]
                if s_star is not None:
                    pending_competitions.append({
                        "step": t,
                        "hit_ids": hit_ids,
                        "blocked_by_verified": s_star.id,
                        "locked_id": None,
                    })
                else:
                    locked_skill = hits[0]
                    t_trig_watch = t
                    lock_step_hit_ids = tuple(hit_ids)
                    if len(hits) > 1:
                        pending_competitions.append({
                            "step": t,
                            "hit_ids": hit_ids,
                            "blocked_by_verified": None,
                            "locked_id": locked_skill.id,
                        })

        guidance = static_guidance if use_step0_static else (s_star.guidance if s_star is not None else None)
        msgs = build_messages(task, steps, guidance=guidance)
        try:
            resp = llm.chat_actor(msgs)
        except GatewayBreakerError:
            raise
        except Exception as exc:
            return Trajectory(
                task_id=task.task_id, steps=steps, reward=0.0, success=False,
                prompt_tokens=p_tok, completion_tokens=c_tok, reasoning_tokens=r_tok,
                infra_error=True, error_detail=str(exc)[:200],
                obs_hashes=obs_hashes, injected_skill_ids=injected_ids,
            ), _make_watch()

        p_tok += resp.prompt_tokens
        c_tok += resp.completion_tokens
        r_tok += resp.reasoning_tokens
        injected_ids.append(s_star.id if s_star is not None else None)

        code = parse_action(resp.content)
        rec, h, done = env.step(code)
        steps.append(rec)
        obs_hashes.append(h)
        if done:
            break

    reward, success, _ = env.evaluate()
    return Trajectory(
        task_id=task.task_id, steps=steps, reward=reward, success=success,
        prompt_tokens=p_tok, completion_tokens=c_tok, reasoning_tokens=r_tok,
        infra_error=False, obs_hashes=obs_hashes, injected_skill_ids=injected_ids,
    ), _make_watch()


def replay_and_branch(
    env: Any,
    task: TaskInfo,
    tau_empty: Trajectory,
    llm: LLMClientProtocol,
    build_messages: Callable[..., list[dict[str, str]]],
    parse_action: Callable[[str], str],
    *,
    verified_skills: Sequence[Skill],
    e_q: Sequence[float],
    target_skill: Skill,
    t_trig: int,
    tau: float,
    max_steps: int,
    algo_version: str = ALGO_V2,
) -> tuple[Trajectory, bool]:
    """统一前缀程序强制重放 (0 前序 LLM Token): 前 t_trig-1 步重放, 第 t_trig 步注入 g_s 续跑后缀。"""
    _check_algo_version(algo_version)
    use_tau_gate = (algo_version == ALGO_V1)
    prefix_codes = [s.args for s in tau_empty.steps[: t_trig - 1]]
    prefix_hashes = tau_empty.obs_hashes[: t_trig - 1]
    prefix_ok, steps, obs_hashes, done = env.replay_prefix(
        task.task_id, prefix_codes, prefix_hashes, max_interactions=max_steps,
    )
    if not prefix_ok:
        return Trajectory(
            task_id=task.task_id, steps=steps, reward=0.0, success=False,
            infra_error=False, error_detail="prefix_hash_mismatch", obs_hashes=obs_hashes,
        ), False

    injected_ids: list[str | None] = list(tau_empty.injected_skill_ids[: t_trig - 1])
    used_ids: set[str] = {sid for sid in injected_ids if sid is not None}
    p_tok = c_tok = r_tok = 0

    if not done:
        for t in range(t_trig, max_steps + 1):
            if t == t_trig:
                s_star: Skill | None = target_skill
                used_ids.add(target_skill.id)
            else:
                s_star, _ = _select_verified_for_step(
                    verified_skills, e_q, task.instruction, steps, used_ids, tau, use_tau_gate=use_tau_gate
                )
                if s_star is not None:
                    used_ids.add(s_star.id)
            guidance = s_star.guidance if s_star is not None else None
            msgs = build_messages(task, steps, guidance=guidance)
            try:
                resp = llm.chat_actor(msgs)
            except GatewayBreakerError:
                raise
            except Exception as exc:
                return Trajectory(
                    task_id=task.task_id, steps=steps, reward=0.0, success=False,
                    prompt_tokens=p_tok, completion_tokens=c_tok, reasoning_tokens=r_tok,
                    infra_error=True, error_detail=str(exc)[:200],
                    obs_hashes=obs_hashes, injected_skill_ids=injected_ids,
                ), True
            p_tok += resp.prompt_tokens
            c_tok += resp.completion_tokens
            r_tok += resp.reasoning_tokens
            injected_ids.append(s_star.id if s_star is not None else None)

            code = parse_action(resp.content)
            rec, h, done = env.step(code)
            steps.append(rec)
            obs_hashes.append(h)
            if done:
                break

    reward, success, _ = env.evaluate()
    return Trajectory(
        task_id=task.task_id, steps=steps, reward=reward, success=success,
        prompt_tokens=p_tok, completion_tokens=c_tok, reasoning_tokens=r_tok,
        infra_error=False, obs_hashes=obs_hashes, injected_skill_ids=injected_ids,
    ), True


def _format_trace(steps: Sequence[StepRecord], limit: int = 12) -> list[dict[str, Any]]:
    return [
        {"step": s.step, "op": s.op, "args": s.args[:600], "ok": s.ok, "obs": s.obs[:600], "apis": list(s.apis)}
        for s in steps[:limit]
    ]


@dataclass(frozen=True)
class ProposalOutcome:
    skill: Skill | None
    total_tokens: int
    reasoning_tokens: int
    finish_reason: str
    note: str


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def propose_skill(
    task: TaskInfo,
    tau_empty: Trajectory,
    llm: LLMClientProtocol,
    e_q: Sequence[float],
    *,
    skill_id: str,
    created_order: int,
    prev_fail: Any = None,
) -> ProposalOutcome:
    """调用 Proposer 生成极简三元组 (trigger_py, match_py, guidance), 返回 ProposalOutcome。"""
    payload: dict[str, Any] = {
        "task": task.instruction,
        "baseline_reward": tau_empty.reward,
        "baseline_trace": _format_trace(tau_empty.steps, limit=25),
    }
    if prev_fail is not None:
        if isinstance(prev_fail, str):
            payload["previous_attempt_feedback"] = prev_fail
        elif isinstance(prev_fail, Trajectory):
            payload["previous_attempt_failed_trace"] = _format_trace(prev_fail.steps, limit=25)
            payload["previous_attempt_reward"] = prev_fail.reward

    resp = llm.chat_proposer([
        {"role": "system", "content": PROPOSER_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ])
    fr = str(getattr(resp, "finish_reason", "") or "")
    raw = (resp.content or "").strip()
    m = _JSON_RE.search(raw)
    if not m:
        return ProposalOutcome(None, resp.total_tokens, resp.reasoning_tokens, fr, "no_json")
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return ProposalOutcome(None, resp.total_tokens, resp.reasoning_tokens, fr, "bad_json")
    if not isinstance(obj, dict) or obj.get("abstain"):
        return ProposalOutcome(None, resp.total_tokens, resp.reasoning_tokens, fr, "abstain")

    trig = str(obj.get("trigger_py", "")).strip()
    match = str(obj.get("match_py", "")).strip()
    guidance = str(obj.get("guidance", "")).strip()
    ok, reason = validate_skill(trig, match, guidance, tau_empty.steps, task.instruction)
    if not ok:
        return ProposalOutcome(None, resp.total_tokens, resp.reasoning_tokens, fr, f"invalid:{reason}")
    skill = Skill(
        id=skill_id,
        source_task_id=task.task_id,
        embedding=list(e_q),
        trigger_src=trig,
        match_src=match,
        guidance=guidance,
        status="pending",
        created_order=created_order,
    )
    return ProposalOutcome(skill, resp.total_tokens, resp.reasoning_tokens, fr, "ok")


def _shadow_v1_fifo_eval(
    task: TaskInfo,
    tau_0: Trajectory,
    pending_at_start: Sequence[Skill],
    e_q: Sequence[float],
    tau: float,
    locked_skill: Skill | None,
    t_trig: int | None,
) -> dict[str, Any]:
    """零 LLM 影子评估: 在同一轨迹上计算旧 v1 开题 FIFO 策略会选中/触发哪条技能及是否错失触发机会。"""
    v1_watch = _first_fifo(pending_at_start, e_q, tau)
    v1_step: int | None = None
    if v1_watch is not None and not tau_0.infra_error:
        for t in range(1, len(tau_0.steps) + 1):
            if t - 1 < len(tau_0.injected_skill_ids) and tau_0.injected_skill_ids[t - 1] is not None:
                continue
            try:
                if eval_trigger(v1_watch.trigger_src, task.instruction, tau_0.steps[: t - 1]):
                    v1_step = t
                    break
            except Exception:
                pass
    missed = locked_skill is not None and t_trig is not None and v1_step is None
    if not missed:
        miss_reason = "none"
    elif v1_watch is None:
        miss_reason = "v1_no_tau_neighbor"
    else:
        miss_reason = "v1_head_blocked"
    return {
        "v1_watch_id": v1_watch.id if v1_watch else None,
        "v1_would_trigger_step": v1_step,
        "missed_by_v1_fifo": missed,
        "miss_reason": miss_reason,
    }


def _new_lifecycle(skill: Skill, task_index: int) -> dict[str, Any]:
    return {
        "skill_id": skill.id,
        "source_task_id": skill.source_task_id,
        "source_scenario": scenario_id(skill.source_task_id),
        "created_at_task_index": task_index,
        "resolved_at_task_index": None,
        "status": skill.status,
        "observable_future_tasks": 0,
        "observable_future_tau_neighbors": 0,
        "triggered_count": 0,
        "blocked_or_lost_fifo_hits": 0,
        "valid_pairs": 0,
        "wins": 0,
        "losses": 0,
        "ties": 0,
        "false_credits": 0,
        "full_success_flips": 0,
        "same_scenario_pairs": 0,
        "same_scenario_wins": 0,
        "same_scenario_losses": 0,
        "same_scenario_ties": 0,
        "same_scenario_false_credits": 0,
        "cross_scenario_pairs": 0,
        "cross_scenario_wins": 0,
        "cross_scenario_losses": 0,
        "cross_scenario_ties": 0,
        "cross_scenario_false_credits": 0,
        "verified_injections_same": 0,
        "verified_injections_cross": 0,
    }


@dataclass
class RunLedger:
    t_train: int = 0
    t_train_reasoning: int = 0
    t_deploy: int = 0
    algo_version: str = ALGO_V2
    train_pairs: list[AttributionResult] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    skill_lifecycles: dict[str, dict[str, Any]] = field(default_factory=dict)


def compute_pool_evolution(events: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """逐题技能库演化曲线: 若日志已有 pool_counts 则直读, 否则从 synth/decision 确定性重建。"""
    p = v = s = 0
    curve: list[dict[str, Any]] = []
    for idx, e in enumerate(events):
        pc = e.get("pool_counts")
        if isinstance(pc, dict):
            p = int(pc["pending"])
            v = int(pc["verified"])
            s = int(pc["suppressed"])
        else:
            pair = e.get("pair")
            if pair and pair.get("decision") == "verified":
                p = max(0, p - 1)
                v += 1
            elif pair and pair.get("decision") == "suppressed":
                p = max(0, p - 1)
                s += 1
            if any(a.get("W_h") == 1 for a in e.get("synthesis", [])):
                p += 1
        curve.append({"index": idx, "task_id": e["task_id"], "pending": p, "verified": v, "suppressed": s})
    return curve


def summarize_pair_ceiling_split(events: Sequence[dict[str, Any]], *, theta_win: float = 1.0) -> dict[str, dict[str, Any]]:
    """按基线是否满分 (r0 >= theta_win vs r0 < theta_win) 拆分跨题有效配对统计。"""
    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        pairs = len(rows)
        wins = sum(1 for p in rows if p.get("W_s") == 1)
        flips = sum(1 for p in rows if p.get("full_success_flip"))
        harms = sum(1 for p in rows if p.get("L_s") == 1)
        fcs = sum(1 for p in rows if p.get("W_out") == 1 and p.get("W_s") == 0)
        denom = sum(1 for p in rows if p.get("W_out") == 1)
        return {
            "pairs": pairs,
            "causal_wins": wins,
            "full_success_flips": flips,
            "confirmed_harms": harms,
            "false_credits": fcs,
            "ties": pairs - wins - harms - fcs,
            "fcr": (fcs / denom) if denom > 0 else None,
        }

    ceil_rows = [
        e["pair"] for e in events
        if e.get("pair") and e["pair"].get("valid") and float(e.get("r0", 0.0)) >= theta_win
    ]
    non_ceil_rows = [
        e["pair"] for e in events
        if e.get("pair") and e["pair"].get("valid") and float(e.get("r0", 0.0)) < theta_win
    ]
    return {
        "baseline_ceiling": _agg(ceil_rows),
        "baseline_non_ceiling": _agg(non_ceil_rows),
    }


def summarize_train_ledger(
    verified: Sequence[Skill],
    pending: Sequence[Skill],
    suppressed: Sequence[Skill],
    ledger: RunLedger,
    *,
    theta_win: float = 1.0,
) -> dict[str, Any]:
    """汇总 Stage 1 训练流核心指标与 v2 诊断 (逐题可落盘)。"""
    events = ledger.events
    n_tasks = len(events)
    successes = sum(1 for e in events if e.get("s0"))
    avg_reward = sum(float(e.get("r0", 0.0)) for e in events) / max(1, n_tasks)

    failed_events = [e for e in events if not e.get("infra0") and float(e.get("r0", 0.0)) < theta_win]
    failed_no_synth_reasons: dict[str, int] = {}
    bp_untriggered_cases: list[dict[str, Any]] = []
    for e in events:
        if e.get("infra0"):
            r = e.get("synth_gate_status") or "skipped_infra_error"
            failed_no_synth_reasons[r] = failed_no_synth_reasons.get(r, 0) + 1
        elif float(e.get("r0", 0.0)) < theta_win:
            st = e.get("synth_gate_status")
            if st and st != "synthesized":
                failed_no_synth_reasons[st] = failed_no_synth_reasons.get(st, 0) + 1
                if st == "skipped_backpressure_pending_untriggered":
                    bp_untriggered_cases.append({
                        "task_id": e["task_id"],
                        "blocking_skill_ids": list(e.get("backpressure_skill_ids", [])),
                    })

    synth_events = [e["synthesis"] for e in events if "synthesis" in e]
    source_causal_wins = sum(1 for sl in synth_events if any(a.get("W_h") == 1 for a in sl))
    source_full_flips = sum(
        1 for e in events if "synthesis" in e and any(a.get("W_h") == 1 and float(a.get("r_h", 0.0)) >= theta_win for a in e["synthesis"])
    )
    source_partial_gains = sum(
        1 for e in events if "synthesis" in e and any(a.get("W_h") == 1 and float(a.get("r_h", 0.0)) < theta_win for a in e["synthesis"])
    )
    source_false_credits = sum(
        1 for sl in synth_events for a in sl if a.get("W_out") == 1 and a.get("W_h") == 0
    )
    finish_reasons: dict[str, int] = {}
    proposer_r_tok = 0
    for sl in synth_events:
        for a in sl:
            fr = str(a.get("finish_reason") or "unknown")
            finish_reasons[fr] = finish_reasons.get(fr, 0) + 1
            proposer_r_tok += int(a.get("r_tok") or 0)

    valid_pairs = [r for r in ledger.train_pairs if r.valid]
    cross_causal_wins = sum(1 for r in valid_pairs if r.w_s == 1)
    cross_harms = sum(1 for r in valid_pairs if r.l_s == 1)
    cross_false_credits = sum(1 for r in valid_pairs if r.w_out == 1 and r.w_s == 0)
    cross_ties = len(valid_pairs) - cross_causal_wins - cross_harms - cross_false_credits
    cross_full_flips = sum(1 for e in events if e.get("pair") and e["pair"].get("full_success_flip"))

    def _bucket_stats(same: bool) -> dict[str, int]:
        pairs_e = [
            e["pair"] for e in events
            if e.get("pair") and e["pair"].get("valid") and bool(e["pair"].get("same_scenario")) == same
        ]
        wins_b = sum(1 for p in pairs_e if p.get("W_s") == 1)
        loss_b = sum(1 for p in pairs_e if p.get("L_s") == 1)
        fc_b = sum(1 for p in pairs_e if p.get("W_out") == 1 and p.get("W_s") == 0)
        flips_b = sum(1 for p in pairs_e if p.get("full_success_flip"))
        inj_b = sum(
            1 for e in events for inj in e.get("verified_injections", [])
            if bool(inj.get("same_scenario")) == same
        )
        return {
            "pairs": len(pairs_e),
            "causal_wins": wins_b,
            "confirmed_harms": loss_b,
            "false_credits": fc_b,
            "ties": len(pairs_e) - wins_b - loss_b - fc_b,
            "full_success_flips": flips_b,
            "verified_injections": inj_b,
        }

    verified_inj_tasks = sum(1 for e in events if int(e.get("injected_verified_steps", 0)) > 0)
    verified_inj_steps = sum(int(e.get("injected_verified_steps", 0)) for e in events)
    total_steps = sum(int(e.get("steps0", 0)) for e in events)

    # 修正触发率分母: 绝不使用“命中锁定后”作为分母
    tasks_with_pending = sum(1 for e in events if int(e.get("pending_pool_at_start", 0)) > 0)
    tasks_with_tau_nbr = sum(1 for e in events if int(e.get("tau_neighbor_pending_at_start", 0)) > 0)
    triggered_tasks = sum(1 for e in events if e.get("watch_id") is not None and e.get("t_trig") is not None)
    triggered_with_tau_nbr = sum(
        1 for e in events
        if e.get("watch_id") is not None and e.get("t_trig") is not None and int(e.get("tau_neighbor_pending_at_start", 0)) > 0
    )
    lifecycles_list = sorted(ledger.skill_lifecycles.values(), key=lambda x: x["created_at_task_index"])
    total_obs_opps = sum(int(lc.get("observable_future_tasks", 0)) for lc in lifecycles_list)
    total_skill_trigs = sum(int(lc.get("triggered_count", 0)) for lc in lifecycles_list)

    v1_shadows = [e["v1_fifo_shadow"] for e in events if e.get("v1_fifo_shadow") is not None]
    missed_cases = [
        {"task_id": e["task_id"], "v2_watch_id": e.get("watch_id"), "v2_t_trig": e.get("t_trig"), **e["v1_fifo_shadow"]}
        for e in events
        if e.get("v1_fifo_shadow") and e["v1_fifo_shadow"].get("missed_by_v1_fifo")
    ]

    return {
        "algo_version": ledger.algo_version,
        "completed_tasks": n_tasks,
        "train_successes": successes,
        "train_success_rate": successes / max(1, n_tasks),
        "train_avg_reward": avg_reward,
        "failed_tasks_count": len(failed_events),
        "failed_synthesized_count": len(synth_events),
        "failed_no_synth_count": sum(failed_no_synth_reasons.values()),
        "failed_no_synth_reasons": failed_no_synth_reasons,
        "backpressured_by_untriggered_similar_pending": {
            "count": len(bp_untriggered_cases),
            "cases": bp_untriggered_cases,
        },
        "source_synth_tasks": len(synth_events),
        "source_causal_wins": source_causal_wins,
        "source_causal_win_rate": (source_causal_wins / len(synth_events)) if synth_events else None,
        "source_full_success_flips": source_full_flips,
        "source_partial_reward_gains": source_partial_gains,
        "source_false_credits": source_false_credits,
        "pending_count": len(pending),
        "verified_count": len(verified),
        "suppressed_count": len(suppressed),
        "cross_task_valid_pairs": len(valid_pairs),
        "cross_task_causal_wins": cross_causal_wins,
        "cross_task_confirmed_harms": cross_harms,
        "cross_task_false_credits": cross_false_credits,
        "cross_task_ties": cross_ties,
        "cross_task_full_success_flips": cross_full_flips,
        "transfer_breakdown": {
            "same_scenario": _bucket_stats(True),
            "cross_scenario": _bucket_stats(False),
        },
        "pair_ceiling_split": summarize_pair_ceiling_split(events, theta_win=theta_win),
        "pool_evolution": compute_pool_evolution(events),
        "verified_injected_tasks": verified_inj_tasks,
        "verified_injected_steps": verified_inj_steps,
        "total_steps": total_steps,
        "tasks_with_nonempty_pending": tasks_with_pending,
        "tasks_with_tau_neighbor_pending": tasks_with_tau_nbr,
        "pending_watched_tasks": tasks_with_pending,
        "pending_triggered_tasks": triggered_tasks,
        "pending_triggered_with_tau_neighbor": triggered_with_tau_nbr,
        "task_trigger_rate_given_pending": (triggered_tasks / tasks_with_pending) if tasks_with_pending else None,
        "skill_opportunity_trigger_rate": (total_skill_trigs / total_obs_opps) if total_obs_opps else None,
        "tau_neighbor_trigger_rate": (triggered_with_tau_nbr / tasks_with_tau_nbr) if tasks_with_tau_nbr else None,
        "skill_trigger_rate": (triggered_tasks / tasks_with_pending) if tasks_with_pending else None,
        "v1_fifo_shadow_summary": {
            "v2_triggered_tasks": triggered_tasks,
            "v1_shadow_would_trigger_tasks": sum(1 for sh in v1_shadows if sh.get("v1_would_trigger_step") is not None),
            "missed_by_v1_fifo_total": len(missed_cases),
            "missed_due_to_no_tau_neighbor": sum(1 for mc in missed_cases if mc.get("miss_reason") == "v1_no_tau_neighbor"),
            "missed_due_to_fifo_head_blocking": sum(1 for mc in missed_cases if mc.get("miss_reason") == "v1_head_blocked"),
            "missed_cases": missed_cases,
        },
        "skill_lifecycles": lifecycles_list,
        "fcr_train": compute_fcr(valid_pairs),
        "t_train": ledger.t_train,
        "t_train_reasoning": ledger.t_train_reasoning,
        "proposer_reasoning_tokens": proposer_r_tok,
        "proposer_finish_reasons": finish_reasons,
    }


def run_stage1_train(
    tasks: Sequence[TaskInfo],
    env: Any,
    llm: LLMClientProtocol,
    embed_fn: Callable[[Sequence[str]], np.ndarray],
    build_messages: Callable[..., list[dict[str, str]]],
    parse_action: Callable[[str], str],
    *,
    tau: float = 0.80,
    r_max: int = 3,
    n_pair: int = 4,
    k_win: int = 2,
    theta_win: float = 1.0,
    max_steps: int = 30,
    outcome_only: bool = False,
    algo_version: str = ALGO_V2,
    checkpoint_dir: Path | None = None,
) -> tuple[list[Skill], list[Skill], list[Skill], RunLedger]:
    """Phase A: 单一连续训练流 (支持 v2 trigger-first 与 v1 tau-gated 消融), 逐题落盘断点续跑。"""
    _check_algo_version(algo_version)
    expected_cfg = {
        "algo_version": algo_version,
        "tau": float(tau),
        "r_max": int(r_max),
        "n_pair": int(n_pair),
        "k_win": int(k_win),
        "theta_win": float(theta_win),
        "max_steps": int(max_steps),
        "outcome_only": bool(outcome_only),
    }

    verified: list[Skill] = []
    pending: list[Skill] = []
    suppressed: list[Skill] = []
    ledger = RunLedger(algo_version=algo_version)
    next_id = 1
    completed_ids: set[str] = set()

    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        state_path = checkpoint_dir / "state.json"
        events_path = checkpoint_dir / "events.jsonl"
        summary_path = checkpoint_dir / "summary.json"
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            saved_cfg = state.get("config") or {}
            if saved_cfg != expected_cfg:
                raise ValueError(f"checkpoint config mismatch: saved={saved_cfg} expected={expected_cfg}")
            verified = [Skill.from_dict(d) for d in state.get("verified", [])]
            pending = [Skill.from_dict(d) for d in state.get("pending", [])]
            suppressed = [Skill.from_dict(d) for d in state.get("suppressed", [])]
            next_id = int(state.get("next_id", 1))
            completed_ids = set(state.get("completed_task_ids", []))
            ledger.t_train = int(state.get("t_train", 0))
            ledger.t_train_reasoning = int(state.get("t_train_reasoning", 0))
            ledger.train_pairs = [AttributionResult.from_dict(d) for d in state.get("train_pairs", [])]
            ledger.skill_lifecycles = dict(state.get("skill_lifecycles", {}))
            if events_path.exists():
                for line in events_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line:
                        ledger.events.append(json.loads(line))
    else:
        state_path = events_path = summary_path = None

    for task_idx, task in enumerate(tasks):
        if task.task_id in completed_ids:
            continue
        e_q = embed_fn([task.instruction])[0].tolist()
        pending_at_start = list(pending)
        bp_candidates_start = [s for s in pending_at_start if _cos_list(e_q, s.embedding) >= tau]
        for s in pending_at_start:
            lc = ledger.skill_lifecycles.setdefault(s.id, _new_lifecycle(s, task_idx))
            lc["observable_future_tasks"] = int(lc["observable_future_tasks"]) + 1
            if s in bp_candidates_start:
                lc["observable_future_tau_neighbors"] = int(lc["observable_future_tau_neighbors"]) + 1

        s_watch_v1 = _first_fifo(pending_at_start, e_q, tau) if algo_version == ALGO_V1 else None
        tau_0, watch = run_episode(
            env, task, llm, build_messages, parse_action,
            verified_skills=verified, e_q=e_q, tau=tau, max_steps=max_steps,
            pending_skills=pending_at_start, s_watch=s_watch_v1, algo_version=algo_version,
        )
        ledger.t_train += tau_0.total_tokens
        ledger.t_train_reasoning += tau_0.reasoning_tokens
        inj_ver_steps = sum(1 for sid in tau_0.injected_skill_ids if sid is not None)
        s_watch = watch.locked_skill
        t_trig = watch.t_trig

        # 记录正式技能注入与待验竞争日志
        for inj in watch.verified_injections:
            lc_v = ledger.skill_lifecycles.get(inj["skill_id"])
            if lc_v is not None:
                key = "verified_injections_same" if inj["same_scenario"] else "verified_injections_cross"
                lc_v[key] = int(lc_v.get(key, 0)) + 1
        for comp in watch.pending_competitions:
            locked_id = comp.get("locked_id")
            for hid in comp.get("hit_ids", []):
                if hid != locked_id:
                    lc_c = ledger.skill_lifecycles.get(hid)
                    if lc_c is not None:
                        lc_c["blocked_or_lost_fifo_hits"] = int(lc_c.get("blocked_or_lost_fifo_hits", 0)) + 1
        if s_watch is not None and t_trig is not None:
            lc_w = ledger.skill_lifecycles.setdefault(s_watch.id, _new_lifecycle(s_watch, task_idx))
            lc_w["triggered_count"] = int(lc_w["triggered_count"]) + 1

        shadow = _shadow_v1_fifo_eval(task, tau_0, pending_at_start, e_q, tau, s_watch, t_trig)

        ev: dict[str, Any] = {
            "task_id": task.task_id,
            "scenario_id": scenario_id(task.task_id),
            "r0": tau_0.reward, "s0": tau_0.success,
            "steps0": len(tau_0.steps), "tok0": tau_0.total_tokens, "infra0": tau_0.infra_error,
            "pending_pool_at_start": len(pending_at_start),
            "tau_neighbor_pending_at_start": len(bp_candidates_start),
            "watch_id": s_watch.id if s_watch else None,
            "t_trig": t_trig,
            "lock_step_hit_ids": list(watch.lock_step_hit_ids),
            "pending_competitions": list(watch.pending_competitions),
            "verified_injections": list(watch.verified_injections),
            "injected_verified_steps": inj_ver_steps,
            "v1_fifo_shadow": shadow,
        }

        just_verified_and_solved = False
        if not tau_0.infra_error and s_watch is not None and t_trig is not None:
            tau_1, prefix_ok = replay_and_branch(
                env, task, tau_0, llm, build_messages, parse_action,
                verified_skills=verified, e_q=e_q, target_skill=s_watch,
                t_trig=t_trig, tau=tau, max_steps=max_steps, algo_version=algo_version,
            )
            ledger.t_train += tau_1.total_tokens
            ledger.t_train_reasoning += tau_1.reasoning_tokens
            attr = attribute_pair(tau_0, tau_1, s_watch, t_trig, prefix_ok=prefix_ok)
            same_sc = _is_same_scenario(s_watch.source_task_id, task.task_id)
            sim_val = round(float(_cos_list(e_q, s_watch.embedding)), 6)
            full_flip = bool(attr.valid and attr.w_s == 1 and tau_0.reward < theta_win and tau_1.reward >= theta_win)
            ev["pair"] = {
                "skill_id": s_watch.id, "source_task_id": s_watch.source_task_id,
                "same_scenario": same_sc, "task_similarity": sim_val,
                "r1": tau_1.reward, "prefix_ok": prefix_ok, "valid": attr.valid,
                "tag": attr.tag, "W_s": attr.w_s, "L_s": attr.l_s,
                "W_out": attr.w_out, "L_out": attr.l_out,
                "full_success_flip": full_flip,
                "pair_tok": tau_1.total_tokens, "pair_r_tok": tau_1.reasoning_tokens,
            }
            if attr.valid:
                ledger.train_pairs.append(attr)
                w = attr.w_out if outcome_only else attr.w_s
                l_val = attr.l_out if outcome_only else attr.l_s
                s_watch.wins += w
                s_watch.losses += l_val
                s_watch.pairs += 1
                lc_p = ledger.skill_lifecycles.setdefault(s_watch.id, _new_lifecycle(s_watch, task_idx))
                lc_p["valid_pairs"] = int(lc_p["valid_pairs"]) + 1
                pref = "same_scenario_" if same_sc else "cross_scenario_"
                lc_p[pref + "pairs"] = int(lc_p[pref + "pairs"]) + 1
                if attr.w_s == 1:
                    lc_p["wins"] = int(lc_p["wins"]) + 1
                    lc_p[pref + "wins"] = int(lc_p[pref + "wins"]) + 1
                    if full_flip:
                        lc_p["full_success_flips"] = int(lc_p["full_success_flips"]) + 1
                elif attr.l_s == 1:
                    lc_p["losses"] = int(lc_p["losses"]) + 1
                    lc_p[pref + "losses"] = int(lc_p[pref + "losses"]) + 1
                elif attr.w_out == 1 and attr.w_s == 0:
                    lc_p["false_credits"] = int(lc_p["false_credits"]) + 1
                    lc_p[pref + "false_credits"] = int(lc_p[pref + "false_credits"]) + 1
                else:
                    lc_p["ties"] = int(lc_p["ties"]) + 1
                    lc_p[pref + "ties"] = int(lc_p[pref + "ties"]) + 1

                status = admit_decision(s_watch.wins, s_watch.losses, s_watch.pairs, n_pair=n_pair, k_win=k_win)
                if status != "pending":
                    pending.remove(s_watch)
                    s_watch.status = status
                    (verified if status == "verified" else suppressed).append(s_watch)
                    lc_p["status"] = status
                    lc_p["resolved_at_task_index"] = task_idx
                    ev["pair"]["decision"] = status
                    if status == "verified" and tau_1.reward >= theta_win:
                        just_verified_and_solved = True

        # §3.3 Eq. (4): 本局失败且邻域 (tau=0.80) 无 pending -> 反例驱动合成 (R_max=3, 明确记录未启动原因)
        bp_remaining = [s for s in pending if _cos_list(e_q, s.embedding) >= tau]
        if tau_0.infra_error:
            ev["synth_gate_status"] = "skipped_infra_error"
        elif tau_0.reward >= theta_win:
            ev["synth_gate_status"] = "not_needed_success"
        elif just_verified_and_solved:
            ev["synth_gate_status"] = "skipped_just_verified_and_solved"
        elif bp_remaining:
            bp_ids = [s.id for s in bp_remaining]
            ev["backpressure_skill_ids"] = bp_ids
            similar_triggered = s_watch is not None and t_trig is not None and s_watch.id in bp_ids
            ev["synth_gate_status"] = (
                "skipped_backpressure_pending_triggered" if similar_triggered
                else "skipped_backpressure_pending_untriggered"
            )
        else:
            ev["synth_gate_status"] = "synthesized"
            prev_fail: Any = None
            synth_log: list[dict[str, Any]] = []
            for attempt in range(1 + r_max):
                sid = f"s_{next_id:03d}"
                next_id += 1
                prop = propose_skill(
                    task, tau_0, llm, e_q, skill_id=sid, created_order=next_id, prev_fail=prev_fail,
                )
                ledger.t_train += prop.total_tokens
                ledger.t_train_reasoning += prop.reasoning_tokens
                if prop.skill is None:
                    synth_log.append({
                        "attempt": attempt, "status": prop.note,
                        "tok": prop.total_tokens, "r_tok": prop.reasoning_tokens,
                        "finish_reason": prop.finish_reason,
                    })
                    if prop.note == "abstain":
                        break
                    prev_fail = f"previous_proposal_rejected:{prop.note}"
                    continue

                h = prop.skill
                t_h = first_trigger_step(h.trigger_src, task.instruction, tau_0.steps)
                if t_h is None:
                    synth_log.append({
                        "attempt": attempt, "skill_id": sid, "status": "untriggered",
                        "tok": prop.total_tokens, "r_tok": prop.reasoning_tokens,
                        "finish_reason": prop.finish_reason,
                    })
                    prev_fail = "untriggered: trigger_py returned False for every step of baseline_trace"
                    continue

                tau_h, prefix_ok = replay_and_branch(
                    env, task, tau_0, llm, build_messages, parse_action,
                    verified_skills=verified, e_q=e_q, target_skill=h,
                    t_trig=t_h, tau=tau, max_steps=max_steps, algo_version=algo_version,
                )
                ledger.t_train += tau_h.total_tokens
                ledger.t_train_reasoning += tau_h.reasoning_tokens
                attr_h = attribute_pair(tau_0, tau_h, h, t_h, prefix_ok=prefix_ok)
                win_h = attr_h.w_out if outcome_only else attr_h.w_s
                synth_log.append({
                    "attempt": attempt, "skill_id": sid, "t_trig": t_h, "prefix_ok": prefix_ok,
                    "r0": tau_0.reward, "r_h": tau_h.reward, "tag": attr_h.tag,
                    "W_h": attr_h.w_s, "W_out": attr_h.w_out,
                    "full_success_flip": bool(attr_h.valid and attr_h.w_s == 1 and tau_h.reward >= theta_win),
                    "partial_reward_gain": bool(attr_h.valid and attr_h.w_s == 1 and tau_h.reward < theta_win),
                    "tok": prop.total_tokens + tau_h.total_tokens,
                    "r_tok": prop.reasoning_tokens, "finish_reason": prop.finish_reason,
                })
                if attr_h.valid and win_h == 1:
                    pending.append(h)
                    ledger.skill_lifecycles[h.id] = _new_lifecycle(h, task_idx)
                    break
                prev_fail = tau_h
            ev["synthesis"] = synth_log

        ev["pool_counts"] = {"pending": len(pending), "verified": len(verified), "suppressed": len(suppressed)}
        ledger.events.append(ev)
        completed_ids.add(task.task_id)
        if checkpoint_dir is not None and events_path is not None and state_path is not None and summary_path is not None:
            with events_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
                fh.flush()
            _atomic_write_json(state_path, {
                "config": expected_cfg,
                "next_id": next_id,
                "completed_task_ids": sorted(completed_ids),
                "verified": [s.to_dict() for s in verified],
                "pending": [s.to_dict() for s in pending],
                "suppressed": [s.to_dict() for s in suppressed],
                "t_train": ledger.t_train,
                "t_train_reasoning": ledger.t_train_reasoning,
                "train_pairs": [r.to_dict() for r in ledger.train_pairs],
                "skill_lifecycles": ledger.skill_lifecycles,
            })
            _atomic_write_json(
                summary_path,
                summarize_train_ledger(verified, pending, suppressed, ledger, theta_win=theta_win),
            )

    return verified, pending, suppressed, ledger


def run_eval_frozen(
    tasks: Sequence[TaskInfo],
    env: Any,
    llm: LLMClientProtocol,
    embed_fn: Callable[[Sequence[str]], np.ndarray],
    build_messages: Callable[..., list[dict[str, str]]],
    parse_action: Callable[[str], str],
    *,
    verified_skills: Sequence[Skill],
    tau: float = 0.80,
    max_steps: int = 30,
    algo_version: str = ALGO_V2,
    use_step0_static: bool = False,
) -> tuple[list[Trajectory], int]:
    """Phase B: 冻结 L_ver, 严格只读, T_module == 0。"""
    _check_algo_version(algo_version)
    trajs: list[Trajectory] = []
    t_deploy = 0
    for task in tasks:
        e_q = embed_fn([task.instruction])[0].tolist()
        traj, _ = run_episode(
            env, task, llm, build_messages, parse_action,
            verified_skills=verified_skills, e_q=e_q, tau=tau, max_steps=max_steps,
            pending_skills=(), s_watch=None, algo_version=algo_version, use_step0_static=use_step0_static,
        )
        t_deploy += traj.total_tokens
        trajs.append(traj)
    return trajs, t_deploy
