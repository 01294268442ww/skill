"""Stage 1 核心引擎: 严格按 docs/spec.md §3–§5 实现 (Eq. 1–6, 无多余门限)。"""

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
4. If no clear fix exists, set "abstain": true.
"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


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
) -> Skill | None:
    """Eq. (5)–(6): 纯 Python 筛活跃集, 至多选唯一 Top-1, 否则显式弃权 None。"""
    active: list[tuple[tuple[int, float, str], Skill]] = []
    for s in verified:
        if s.id in used_ids:
            continue
        sim = _cos_list(e_q, s.embedding)
        if sim < tau:
            continue
        try:
            hit = eval_trigger(s.trigger_src, task_instruction, history)
        except Exception:
            hit = False
        if hit:
            # 确定性排序: (wins 降序, sim 降序, id 字典序最小)
            active.append(((s.wins, sim, ""), s))
    if not active:
        return None
    max_wins = max(x[1].wins for x in active)
    top_w = [x for x in active if x[1].wins == max_wins]
    max_sim = max(x[0][1] for x in top_w)
    top_s = [x for x in top_w if abs(x[0][1] - max_sim) <= 1e-12]
    top_s.sort(key=lambda x: x[1].id)
    return top_s[0][1]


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
    s_watch: Skill | None = None,
    use_step0_static: bool = False,
) -> tuple[Trajectory, int | None]:
    """主跑: 只带正式库 L_ver; 途中监听至多 1 条 FIFO 待验技能 s_watch (同一步正式优先)。"""
    env.reset(task.task_id, max_interactions=max_steps)
    steps: list[StepRecord] = []
    obs_hashes: list[str] = []
    injected_ids: list[str | None] = []
    used_ids: set[str] = set()
    t_trig_watch: int | None = None
    p_tok = c_tok = r_tok = 0

    static_guidance = (
        "\n".join(f"- {s.guidance}" for s in verified_skills)
        if (use_step0_static and verified_skills)
        else None
    )

    for t in range(1, max_steps + 1):
        s_star: Skill | None = None
        if not use_step0_static and verified_skills:
            s_star = _select_verified_for_step(verified_skills, e_q, task.instruction, steps, used_ids, tau)
            if s_star is not None:
                used_ids.add(s_star.id)
        # 途中盲锁 s_watch: 尚未结束不知道 R, 且同一步有正式技能注入时不碰撞盲锁
        if s_watch is not None and t_trig_watch is None and s_star is None and not use_step0_static:
            try:
                if eval_trigger(s_watch.trigger_src, task.instruction, steps):
                    t_trig_watch = t
            except Exception:
                pass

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
            ), t_trig_watch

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
    ), t_trig_watch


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
) -> tuple[Trajectory, bool]:
    """统一前缀程序强制重放 (0 前序 LLM Token): 前 t_trig-1 步重放, 第 t_trig 步注入 g_s 续跑后缀。"""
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
                s_star = _select_verified_for_step(verified_skills, e_q, task.instruction, steps, used_ids, tau)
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


@dataclass
class RunLedger:
    t_train: int = 0
    t_train_reasoning: int = 0
    t_deploy: int = 0
    train_pairs: list[AttributionResult] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)


def summarize_train_ledger(
    verified: Sequence[Skill],
    pending: Sequence[Skill],
    suppressed: Sequence[Skill],
    ledger: RunLedger,
) -> dict[str, Any]:
    """汇总 Stage 1 训练流核心指标 (逐题可落盘)。"""
    events = ledger.events
    n_tasks = len(events)
    successes = sum(1 for e in events if e.get("s0"))
    avg_reward = sum(float(e.get("r0", 0.0)) for e in events) / max(1, n_tasks)

    synth_events = [e["synthesis"] for e in events if "synthesis" in e]
    source_causal_wins = sum(
        1 for sl in synth_events if any(a.get("W_h") == 1 for a in sl)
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

    verified_inj_tasks = sum(1 for e in events if int(e.get("injected_verified_steps", 0)) > 0)
    verified_inj_steps = sum(int(e.get("injected_verified_steps", 0)) for e in events)
    total_steps = sum(int(e.get("steps0", 0)) for e in events)
    pending_watched = sum(1 for e in events if e.get("watch_id") is not None)
    pending_triggered = sum(1 for e in events if e.get("watch_id") is not None and e.get("t_trig") is not None)

    return {
        "completed_tasks": n_tasks,
        "train_successes": successes,
        "train_success_rate": successes / max(1, n_tasks),
        "train_avg_reward": avg_reward,
        "source_synth_tasks": len(synth_events),
        "source_causal_wins": source_causal_wins,
        "source_causal_win_rate": (source_causal_wins / len(synth_events)) if synth_events else None,
        "pending_count": len(pending),
        "verified_count": len(verified),
        "suppressed_count": len(suppressed),
        "cross_task_valid_pairs": len(valid_pairs),
        "cross_task_causal_wins": cross_causal_wins,
        "cross_task_confirmed_harms": cross_harms,
        "cross_task_false_credits": cross_false_credits,
        "verified_injected_tasks": verified_inj_tasks,
        "verified_injected_steps": verified_inj_steps,
        "total_steps": total_steps,
        "pending_watched_tasks": pending_watched,
        "pending_triggered_tasks": pending_triggered,
        "skill_trigger_rate": (pending_triggered / pending_watched) if pending_watched else None,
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
    checkpoint_dir: Path | None = None,
) -> tuple[list[Skill], list[Skill], list[Skill], RunLedger]:
    """Phase A: 单一连续训练流 (docs/spec.md §5), 支持逐题落盘与断点续跑。"""
    expected_cfg = {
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
    ledger = RunLedger()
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
            if events_path.exists():
                for line in events_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line:
                        ledger.events.append(json.loads(line))
    else:
        state_path = events_path = summary_path = None

    for task in tasks:
        if task.task_id in completed_ids:
            continue
        e_q = embed_fn([task.instruction])[0].tolist()
        s_watch = _first_fifo(pending, e_q, tau)
        tau_0, t_trig = run_episode(
            env, task, llm, build_messages, parse_action,
            verified_skills=verified, e_q=e_q, tau=tau, max_steps=max_steps, s_watch=s_watch,
        )
        ledger.t_train += tau_0.total_tokens
        ledger.t_train_reasoning += tau_0.reasoning_tokens
        inj_ver_steps = sum(1 for sid in tau_0.injected_skill_ids if sid is not None)

        ev: dict[str, Any] = {
            "task_id": task.task_id, "r0": tau_0.reward, "s0": tau_0.success,
            "steps0": len(tau_0.steps), "tok0": tau_0.total_tokens, "infra0": tau_0.infra_error,
            "watch_id": s_watch.id if s_watch else None, "t_trig": t_trig,
            "injected_verified_steps": inj_ver_steps,
        }

        just_verified_and_solved = False
        if not tau_0.infra_error and s_watch is not None and t_trig is not None:
            tau_1, prefix_ok = replay_and_branch(
                env, task, tau_0, llm, build_messages, parse_action,
                verified_skills=verified, e_q=e_q, target_skill=s_watch,
                t_trig=t_trig, tau=tau, max_steps=max_steps,
            )
            ledger.t_train += tau_1.total_tokens
            ledger.t_train_reasoning += tau_1.reasoning_tokens
            attr = attribute_pair(tau_0, tau_1, s_watch, t_trig, prefix_ok=prefix_ok)
            ev["pair"] = {
                "skill_id": s_watch.id, "r1": tau_1.reward, "prefix_ok": prefix_ok,
                "tag": attr.tag, "W_s": attr.w_s, "L_s": attr.l_s,
                "W_out": attr.w_out, "L_out": attr.l_out,
            }
            if attr.valid:
                ledger.train_pairs.append(attr)
                w = attr.w_out if outcome_only else attr.w_s
                l_val = attr.l_out if outcome_only else attr.l_s
                s_watch.wins += w
                s_watch.losses += l_val
                s_watch.pairs += 1
                status = admit_decision(s_watch.wins, s_watch.losses, s_watch.pairs, n_pair=n_pair, k_win=k_win)
                if status != "pending":
                    pending.remove(s_watch)
                    s_watch.status = status
                    (verified if status == "verified" else suppressed).append(s_watch)
                    ev["pair"]["decision"] = status
                    if status == "verified" and tau_1.reward >= theta_win:
                        just_verified_and_solved = True

        # §3.3 Eq. (4): 本局失败且邻域无 pending -> 反例驱动合成 (R_max=3, 无多余门限)
        if not just_verified_and_solved and not tau_0.infra_error and tau_0.reward < theta_win and not any(_cos_list(e_q, s.embedding) >= tau for s in pending):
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
                    t_trig=t_h, tau=tau, max_steps=max_steps,
                )
                ledger.t_train += tau_h.total_tokens
                ledger.t_train_reasoning += tau_h.reasoning_tokens
                attr_h = attribute_pair(tau_0, tau_h, h, t_h, prefix_ok=prefix_ok)
                win_h = attr_h.w_out if outcome_only else attr_h.w_s
                synth_log.append({
                    "attempt": attempt, "skill_id": sid, "t_trig": t_h, "prefix_ok": prefix_ok,
                    "r_h": tau_h.reward, "tag": attr_h.tag, "W_h": attr_h.w_s,
                    "tok": prop.total_tokens + tau_h.total_tokens,
                    "r_tok": prop.reasoning_tokens, "finish_reason": prop.finish_reason,
                })
                if attr_h.valid and win_h == 1:
                    pending.append(h)
                    break
                prev_fail = tau_h
            ev["synthesis"] = synth_log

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
            })
            _atomic_write_json(summary_path, summarize_train_ledger(verified, pending, suppressed, ledger))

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
    use_step0_static: bool = False,
) -> tuple[list[Trajectory], int]:
    """Phase B: 冻结 L_ver, 严格只读, T_module == 0。"""
    trajs: list[Trajectory] = []
    t_deploy = 0
    for task in tasks:
        e_q = embed_fn([task.instruction])[0].tolist()
        traj, _ = run_episode(
            env, task, llm, build_messages, parse_action,
            verified_skills=verified_skills, e_q=e_q, tau=tau, max_steps=max_steps,
            s_watch=None, use_step0_static=use_step0_static,
        )
        t_deploy += traj.total_tokens
        trajs.append(traj)
    return trajs, t_deploy
