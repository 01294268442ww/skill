#!/usr/bin/env python3
"""AppWorld Stage 1 入口: 支持 smoke / neighbor-audit / train-only (严禁读取 dev/test) 与 4 臂对比。"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from cegis_skill.attribution import compute_fcr
from cegis_skill.config import load_llm_config, load_stage_config
from cegis_skill.embedder import build_embedder
from cegis_skill.engine import (
    ALGO_V1,
    ALGO_V2,
    ALGO_V3,
    attribute_pair,
    first_trigger_step,
    propose_skill,
    replay_and_branch,
    run_episode,
    run_eval_frozen,
    run_stage1_train,
    summarize_train_ledger,
)
from cegis_skill.envs.appworld_env import AppWorldClient, build_actor_messages, parse_actor_code
from cegis_skill.llm import ProxyLLMClient

_TRAIN_ONLY = frozenset({"train"})


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def run_smoke(args: argparse.Namespace) -> None:
    llm_cfg = load_llm_config()
    stage_cfg = load_stage_config()
    out_dir = stage_cfg.runs_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    embedder = build_embedder(stage_cfg, args.embed_backend)
    llm = ProxyLLMClient(llm_cfg)
    env = AppWorldClient(allowed_splits=_TRAIN_ONLY)
    try:
        tasks = env.load_split("train")[: args.num_tasks]
        rows = []
        failed_candidates = []
        t_total = 0
        t_reasoning = 0

        for task in tasks:
            e_q = embedder.encode([task.instruction])[0].tolist()
            traj, _ = run_episode(
                env, task, llm, build_actor_messages, parse_actor_code,
                verified_skills=[], e_q=e_q, tau=stage_cfg.tau, max_steps=args.max_steps,
            )
            t_total += traj.total_tokens
            t_reasoning += traj.reasoning_tokens
            row = {
                "task_id": task.task_id,
                "success": traj.success,
                "reward": traj.reward,
                "steps": len(traj.steps),
                "prompt_tokens": traj.prompt_tokens,
                "completion_tokens": traj.completion_tokens,
                "reasoning_tokens": traj.reasoning_tokens,
                "infra_error": traj.infra_error,
                "error_detail": traj.error_detail,
            }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if not traj.infra_error and traj.reward < 1.0:
                failed_candidates.append((task, e_q, traj))

        synth_reports = []
        for idx, (task, e_q, tau_0) in enumerate(failed_candidates[: args.max_synth_tasks]):
            prev_fail = None
            attempts = []
            accepted = None
            for attempt in range(1 + stage_cfg.r_max):
                sid = f"smoke_{idx + 1}_{attempt}"
                prop = propose_skill(
                    task, tau_0, llm, e_q, skill_id=sid, created_order=idx * 10 + attempt, prev_fail=prev_fail,
                )
                t_total += prop.total_tokens
                t_reasoning += prop.reasoning_tokens
                if prop.skill is None:
                    attempts.append({
                        "attempt": attempt, "status": prop.note,
                        "propose_tok": prop.total_tokens, "r_tok": prop.reasoning_tokens,
                        "finish_reason": prop.finish_reason,
                    })
                    if prop.note == "abstain":
                        break
                    prev_fail = f"previous_proposal_rejected:{prop.note}"
                    continue

                h = prop.skill
                t_h = first_trigger_step(h.trigger_src, task.instruction, tau_0.steps)
                if t_h is None:
                    attempts.append({
                        "attempt": attempt, "status": "untriggered",
                        "propose_tok": prop.total_tokens, "r_tok": prop.reasoning_tokens,
                        "finish_reason": prop.finish_reason,
                        "trigger_py": h.trigger_src, "match_py": h.match_src, "guidance": h.guidance,
                    })
                    prev_fail = "untriggered: trigger_py returned False for every step of baseline_trace"
                    continue

                tau_h, prefix_ok = replay_and_branch(
                    env, task, tau_0, llm, build_actor_messages, parse_actor_code,
                    verified_skills=[], e_q=e_q, target_skill=h, t_trig=t_h,
                    tau=stage_cfg.tau, max_steps=args.max_steps,
                )
                t_total += tau_h.total_tokens
                t_reasoning += tau_h.reasoning_tokens
                attr = attribute_pair(tau_0, tau_h, h, t_h, prefix_ok=prefix_ok)
                rec = {
                    "attempt": attempt, "status": attr.tag, "t_trig": t_h, "prefix_ok": prefix_ok,
                    "r0": tau_0.reward, "r_h": tau_h.reward, "W_h": attr.w_s, "W_out": attr.w_out,
                    "A_s": attr.a_s, "D_s": attr.d_s, "F_s": attr.f_s,
                    "trigger_py": h.trigger_src, "match_py": h.match_src, "guidance": h.guidance,
                    "propose_tok": prop.total_tokens, "r_tok": prop.reasoning_tokens,
                    "finish_reason": prop.finish_reason, "branch_tok": tau_h.total_tokens,
                }
                attempts.append(rec)
                if attr.valid and attr.w_s == 1:
                    accepted = rec
                    break
                prev_fail = tau_h

            report = {"task_id": task.task_id, "accepted": accepted is not None, "attempts": attempts}
            synth_reports.append(report)
            print("SYNTH", json.dumps(report, ensure_ascii=False), flush=True)

        summary = {
            "mode": "smoke",
            "split": "train",
            "num_tasks": len(rows),
            "baseline_successes": sum(1 for r in rows if r["success"]),
            "baseline_avg_reward": sum(r["reward"] for r in rows) / max(1, len(rows)),
            "llm_config": llm_cfg.masked(),
            "stage_config": {"tau": stage_cfg.tau, "r_max": stage_cfg.r_max, "n_pair": stage_cfg.n_pair, "k_win": stage_cfg.k_win},
            "total_tokens": t_total,
            "reasoning_tokens": t_reasoning,
            "baseline_rows": rows,
            "synthesis_reports": synth_reports,
        }
        _write_json(out_dir / "summary.json", summary)
        print("SAVED", out_dir / "summary.json", flush=True)
    finally:
        env.close()
        llm.close()


def run_neighbor_audit(args: argparse.Namespace) -> None:
    """零 LLM 成本: 按原始任务顺序审计完整 train 集的 embedding 邻域覆盖 (不改 tau/n/k)。"""
    stage_cfg = load_stage_config()
    out_dir = stage_cfg.runs_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    embedder = build_embedder(stage_cfg, args.embed_backend)
    env = AppWorldClient(allowed_splits=_TRAIN_ONLY)
    try:
        tasks = env.load_split("train")
    finally:
        env.close()

    vecs = embedder.encode([t.instruction for t in tasks])
    embed_dim = int(vecs.shape[1]) if vecs.ndim == 2 else 0
    sims = vecs @ vecs.T
    n = len(tasks)
    tau = stage_cfg.tau
    n_pair = stage_cfg.n_pair
    per_task = []
    future_counts = []
    for i, t in enumerate(tasks):
        nbrs = [tasks[j].task_id for j in range(i + 1, n) if float(sims[i, j]) >= tau]
        fc = len(nbrs)
        future_counts.append(fc)
        per_task.append({
            "index": i,
            "task_id": t.task_id,
            "future_neighbors_ge_tau": fc,
            "future_neighbor_ids": nbrs,
            "future_in_first24": sum(1 for j in range(i + 1, min(24, n)) if float(sims[i, j]) >= tau) if i < 24 else None,
        })

    prefixes = [t.task_id.split("_")[0] for t in tasks]
    same_scen = [float(sims[i, j]) for i in range(n) for j in range(i + 1, n) if prefixes[i] == prefixes[j]]
    diff_scen_pairs = [
        (float(sims[i, j]), i, j)
        for i in range(n) for j in range(i + 1, n)
        if prefixes[i] != prefixes[j]
    ]
    diff_scen = [s for s, _, _ in diff_scen_pairs]
    diff_scen_pairs.sort(key=lambda x: x[0], reverse=True)
    top_cross_pairs = [
        {
            "a": tasks[i].task_id,
            "b": tasks[j].task_id,
            "sim": round(s, 4),
            "a_instr": tasks[i].instruction[:140],
            "b_instr": tasks[j].instruction[:140],
        }
        for s, i, j in diff_scen_pairs[:10]
    ]
    cross_ge_tau = [
        {"a": tasks[i].task_id, "b": tasks[j].task_id, "sim": round(s, 4)}
        for s, i, j in diff_scen_pairs
        if s >= tau
    ]
    same_med = float(np.median(same_scen)) if same_scen else 0.0
    diff_med = float(np.median(diff_scen)) if diff_scen else 0.0

    ref_thresholds = {}
    for ref_tau in (0.80, 0.70, 0.60, 0.50):
        fc_ref = [int(np.sum(sims[i, i + 1:] >= ref_tau)) for i in range(n)]
        fc24_ref = [int(np.sum(sims[i, i + 1:min(24, n)] >= ref_tau)) for i in range(min(24, n))]
        ref_thresholds[f"{ref_tau:.2f}"] = {
            "full_ge_n": sum(c >= n_pair for c in fc_ref),
            "full_ge_n_ratio": sum(c >= n_pair for c in fc_ref) / max(1, n),
            "full_max": max(fc_ref) if fc_ref else 0,
            "full_dist": dict(sorted(Counter(fc_ref).items())),
            "first24_ge_n": sum(c >= n_pair for c in fc24_ref),
            "first24_max": max(fc24_ref) if fc24_ref else 0,
        }

    first24_fc = [int(np.sum(sims[i, i + 1:min(24, n)] >= tau)) for i in range(min(24, n))]
    upper = sims[np.triu_indices(n, 1)]
    report = {
        "mode": "neighbor-audit",
        "split": "train",
        "n_train": n,
        "tau": tau,
        "n_pair": n_pair,
        "k_win": stage_cfg.k_win,
        "embed_config": stage_cfg.embed.masked(args.embed_backend),
        "embed_dim": embed_dim,
        "embed_model_path": stage_cfg.embed_model_path,
        "summary": {
            "max_future_neighbors": max(future_counts) if future_counts else 0,
            "ge_4_count": sum(c >= 4 for c in future_counts),
            "ge_4_ratio": sum(c >= 4 for c in future_counts) / max(1, n),
            "ge_2_count": sum(c >= 2 for c in future_counts),
            "ge_2_ratio": sum(c >= 2 for c in future_counts) / max(1, n),
            "ge_1_count": sum(c >= 1 for c in future_counts),
            "ge_1_ratio": sum(c >= 1 for c in future_counts) / max(1, n),
            "eq_0_count": sum(c == 0 for c in future_counts),
            "eq_0_ratio": sum(c == 0 for c in future_counts) / max(1, n),
            "bucket_dist": dict(sorted(Counter(future_counts).items())),
            "first24_ge_4_count": sum(c >= 4 for c in first24_fc),
            "first24_max": max(first24_fc) if first24_fc else 0,
            "first24_dist": dict(sorted(Counter(first24_fc).items())),
        },
        "scenario_structure": {
            "unique_scenarios": len(set(prefixes)),
            "tasks_per_scenario_dist": dict(Counter(Counter(prefixes).values())),
            "same_scenario_pairs": len(same_scen),
            "same_scenario_ge_tau_ratio": sum(x >= tau for x in same_scen) / max(1, len(same_scen)),
            "same_scenario_min_med_max": [
                round(min(same_scen), 4), round(same_med, 4), round(max(same_scen), 4)
            ] if same_scen else [],
            "diff_scenario_pairs": len(diff_scen),
            "diff_scenario_min_med_max": [
                round(min(diff_scen), 4), round(diff_med, 4), round(max(diff_scen), 4)
            ] if diff_scen else [],
            "median_separation": round(same_med - diff_med, 4),
            "diff_scenario_ge_tau_count": len(cross_ge_tau),
            "diff_scenario_ge_tau_ratio": len(cross_ge_tau) / max(1, len(diff_scen)),
            "diff_scenario_max": round(max(diff_scen), 4) if diff_scen else 0.0,
            "cross_scenario_ge_tau_pairs": cross_ge_tau,
            "top_cross_scenario_pairs": top_cross_pairs,
        },
        "sim_percentiles": {
            str(p): round(float(np.percentile(upper, p)), 4) for p in (50, 75, 90, 95, 98, 99, 99.5, 100)
        },
        "diagnostic_ref_thresholds": ref_thresholds,
        "per_task": per_task,
    }
    out_path = out_dir / "neighbor_audit.json"
    _write_json(out_path, report)
    print(json.dumps({
        "saved": str(out_path),
        "n_train": n,
        "tau": tau,
        "embed_config": report["embed_config"],
        "embed_dim": embed_dim,
        "summary": report["summary"],
        "scenario_structure": {
            k: v for k, v in report["scenario_structure"].items()
            if k not in ("cross_scenario_ge_tau_pairs", "top_cross_scenario_pairs")
        },
    }, ensure_ascii=False), flush=True)


def run_train_only(args: argparse.Namespace) -> None:
    """仅运行 train 切分 (严格禁止读取 dev/test_normal/test_challenge), 支持逐题落盘与断点续跑。"""
    llm_cfg = load_llm_config()
    stage_cfg = load_stage_config()
    out_dir = stage_cfg.runs_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    embedder = build_embedder(stage_cfg, args.embed_backend)
    llm = ProxyLLMClient(llm_cfg)
    env = AppWorldClient(allowed_splits=_TRAIN_ONLY)
    try:
        train_tasks = env.load_split("train")[: args.num_train]
        resume_meta = (
            {
                "llm_config": llm_cfg.masked(),
                "embed_config": stage_cfg.embed.masked(args.embed_backend),
            }
            if args.algo_version == ALGO_V3
            else None
        )
        verified, pending, suppressed, ledger = run_stage1_train(
            train_tasks, env, llm, embedder.encode, build_actor_messages, parse_actor_code,
            tau=stage_cfg.tau, r_max=stage_cfg.r_max, n_pair=stage_cfg.n_pair, k_win=stage_cfg.k_win,
            max_steps=args.max_steps, outcome_only=(args.arm == "outcome_only"),
            algo_version=args.algo_version, checkpoint_dir=out_dir, resume_meta=resume_meta,
        )
        summary = {
            "mode": "train-only",
            "arm": args.arm,
            "algo_version": args.algo_version,
            "split": "train",
            "requested_num_train": len(train_tasks),
            "llm_config": llm_cfg.masked(),
            "embed_config": stage_cfg.embed.masked(args.embed_backend),
            "stage_config": {
                "tau": stage_cfg.tau, "r_max": stage_cfg.r_max,
                "n_pair": stage_cfg.n_pair, "k_win": stage_cfg.k_win,
                "max_steps": args.max_steps, "vanilla_ib_steps_planned": args.vanilla_ib_steps,
            },
            **summarize_train_ledger(verified, pending, suppressed, ledger),
        }
        _write_json(out_dir / "summary.json", summary)
        _write_json(out_dir / "skills.json", {
            "verified": [s.to_dict() for s in verified],
            "pending": [s.to_dict() for s in pending],
            "suppressed": [s.to_dict() for s in suppressed],
        })
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    finally:
        env.close()
        llm.close()


def run_arm(args: argparse.Namespace) -> None:
    llm_cfg = load_llm_config()
    stage_cfg = load_stage_config()
    out_dir = stage_cfg.runs_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    embedder = build_embedder(stage_cfg, args.embed_backend)
    llm = ProxyLLMClient(llm_cfg)
    env = AppWorldClient()
    try:
        train_tasks = env.load_split("train")[: args.num_train]
        eval_tasks = env.load_split(args.eval_split)[: args.num_eval]

        if args.arm in ("no_memory", "vanilla_ib"):
            verified, pending, suppressed, ledger = [], [], [], None
            t_train = 0
        else:
            resume_meta = (
                {
                    "llm_config": llm_cfg.masked(),
                    "embed_config": stage_cfg.embed.masked(args.embed_backend),
                }
                if args.algo_version == ALGO_V3
                else None
            )
            verified, pending, suppressed, ledger = run_stage1_train(
                train_tasks, env, llm, embedder.encode, build_actor_messages, parse_actor_code,
                tau=stage_cfg.tau, r_max=stage_cfg.r_max, n_pair=stage_cfg.n_pair, k_win=stage_cfg.k_win,
                max_steps=args.max_steps, outcome_only=(args.arm == "outcome_only"),
                algo_version=args.algo_version, checkpoint_dir=out_dir / "train_ckpt",
                resume_meta=resume_meta,
            )
            t_train = ledger.t_train

        eval_max_steps = args.vanilla_ib_steps if args.arm == "vanilla_ib" else args.max_steps
        skill_scenarios = (
            {sid: str(lc.get("source_scenario", "unknown")) for sid, lc in ledger.skill_lifecycles.items()}
            if ledger is not None and args.algo_version == ALGO_V3
            else None
        )
        trajs, t_deploy = run_eval_frozen(
            eval_tasks, env, llm, embedder.encode, build_actor_messages, parse_actor_code,
            verified_skills=verified, tau=stage_cfg.tau, max_steps=eval_max_steps,
            algo_version=args.algo_version, use_step0_static=args.step0_static,
            skill_scenarios=skill_scenarios,
        )
        summary = {
            "arm": args.arm,
            "algo_version": args.algo_version,
            "eval_split": args.eval_split,
            "llm_config": llm_cfg.masked(),
            "t_train": t_train,
            "t_deploy": t_deploy,
            "t_module": 0,
            "verified_count": len(verified),
            "pending_count": len(pending),
            "suppressed_count": len(suppressed),
            "fcr_train": compute_fcr(ledger.train_pairs) if ledger else None,
            "eval_successes": sum(1 for tr in trajs if tr.success),
            "eval_total": len(trajs),
            "eval_avg_reward": sum(tr.reward for tr in trajs) / max(1, len(trajs)),
        }
        _write_json(out_dir / "summary.json", summary)
        _write_json(out_dir / "skills.json", {
            "verified": [s.to_dict() for s in verified],
            "pending": [s.to_dict() for s in pending],
            "suppressed": [s.to_dict() for s in suppressed],
        })
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    finally:
        env.close()
        llm.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["smoke", "neighbor-audit", "train-only", "arm"], default="smoke")
    p.add_argument("--arm", choices=["no_memory", "vanilla_ib", "outcome_only", "ours_stage1"], default="ours_stage1")
    p.add_argument("--algo-version", choices=[ALGO_V1, ALGO_V2, ALGO_V3], default=ALGO_V2)
    p.add_argument("--run-name", required=True)
    p.add_argument("--num-tasks", type=int, default=6)
    p.add_argument("--max-synth-tasks", type=int, default=2)
    p.add_argument("--num-train", type=int, default=90)
    p.add_argument("--eval-split", choices=["dev", "test_normal"], default="dev")
    p.add_argument("--num-eval", type=int, default=57)
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--vanilla-ib-steps", type=int, default=30)
    p.add_argument("--embed-backend", choices=["auto", "local", "api"], default="auto")
    p.add_argument("--step0-static", action="store_true")
    args = p.parse_args()
    if args.mode == "smoke":
        run_smoke(args)
    elif args.mode == "neighbor-audit":
        run_neighbor_audit(args)
    elif args.mode == "train-only":
        run_train_only(args)
    else:
        run_arm(args)


if __name__ == "__main__":
    main()
