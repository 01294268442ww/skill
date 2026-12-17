#!/usr/bin/env python3
"""独立只读离线脚本: 对比方案 A (W_A) 与方案 B (W_B, 仅取消延迟上限)。

约束:
- 零环境、零 LLM、零训练引擎依赖; 仅使用 Python 标准库读取日志。
- 拒绝将输出写入 --run-dir 内, 保证训练目录字节级只读不变。
- 对缺少 baseline_matched_div / div_ok / 动作证据的记录一律标记 unknown, 不推测、不追认。
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

OFFLINE_CAVEAT = (
    "同轨迹离线对比仅衡量在同一批配对记录上取消 gap<=1 上限后的差异,"
    "不代表真实重训、准入变化或独立部署收益; 旧日志缺失必要字段时标记为 unknown, 不推测、不追认。"
)


def _validate_out_path(run_dir: Path, out_path: Path) -> None:
    rd = run_dir.resolve()
    op = out_path.resolve()
    if op == rd or rd in op.parents:
        raise ValueError(f"refusing to write output inside run_dir: out={op} run_dir={rd}")


def _empty_bucket() -> dict[str, Any]:
    return {
        "total": 0,
        "invalid": 0,
        "determinable": 0,
        "unknown": 0,
        "unknown_reasons": {},
        "w_a_count": 0,
        "w_b_count": 0,
        "a_subset_of_b_verified": True,
        "audit_consistency_mismatches": 0,
        "w_a_success_flips": 0,
        "w_b_success_flips": 0,
        "b_only_success_flips": 0,
        "b_only_additions": [],
        "gap_distribution_all_with_gap": {},
        "gap_distribution_w_a": {},
        "gap_distribution_w_b": {},
        "gap_distribution_b_only": {},
        "unknown_records": [],
    }


def _eval_v3_records(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    buckets: dict[str, dict[str, Any]] = {
        "source": _empty_bucket(),
        "cross_task": _empty_bucket(),
    }
    stats: dict[str, dict[str, Any]] = {
        k: {
            "unk": Counter(),
            "g_all": Counter(),
            "g_a": Counter(),
            "g_b": Counter(),
            "g_bo": Counter(),
            "a_ids": set(),
            "b_ids": set(),
        }
        for k in buckets
    }

    for rec in records:
        ptype = str(rec.get("pair_type", "cross_task"))
        if ptype not in buckets:
            buckets[ptype] = _empty_bucket()
            stats[ptype] = {
                "unk": Counter(),
                "g_all": Counter(),
                "g_a": Counter(),
                "g_b": Counter(),
                "g_bo": Counter(),
                "a_ids": set(),
                "b_ids": set(),
            }
        b = buckets[ptype]
        st = stats[ptype]
        b["total"] += 1

        if not bool(rec.get("valid", False)):
            b["invalid"] += 1
            continue

        pid = str(rec.get("pair_id", ""))
        gap = rec.get("gap")
        t_div = rec.get("t_div")
        t_do = rec.get("t_do")
        if gap is None and t_div is not None and t_do is not None:
            gap = int(t_do) - int(t_div)
        if gap is not None:
            gap = int(gap)
            st["g_all"][str(gap)] += 1

        ev_complete = rec.get("evidence_complete")
        baseline_matched_div = rec.get("baseline_matched_div")
        div_ok = rec.get("div_ok")
        reward_improved = rec.get("reward_improved")
        if reward_improved is None:
            reward_improved = (int(rec.get("W_out", 0)) == 1)
        a_s = int(rec.get("A_s", 0))
        f_s = int(rec.get("F_s", 0))
        success_flip = bool(rec.get("success_flip", False))

        missing_reason: str | None = None
        if ev_complete is not True:
            missing_reason = str(rec.get("unknown_reason") or "missing_action_evidence")
        elif "baseline_matched_div" not in rec or (t_div is not None and baseline_matched_div is None):
            missing_reason = "missing_baseline_matched_div"
        elif gap is not None and gap > 0 and div_ok is None:
            missing_reason = "missing_div_ok"
        elif reward_improved is True and a_s == 1 and f_s == 0 and t_div is not None and t_do is not None and gap is None:
            missing_reason = "missing_gap"

        if missing_reason is not None:
            b["unknown"] += 1
            st["unk"][missing_reason] += 1
            b["unknown_records"].append({
                "pair_id": pid,
                "task_id": rec.get("task_id"),
                "skill_id": rec.get("skill_id"),
                "reason": missing_reason,
                "t_div": t_div,
                "t_do": t_do,
                "gap": gap,
            })
            continue

        b["determinable"] += 1
        common = (
            bool(reward_improved)
            and a_s == 1
            and f_s == 0
            and t_div is not None
            and t_do is not None
            and baseline_matched_div is False
        )
        w_a = 1 if (common and gap is not None and (gap == 0 or (gap == 1 and div_ok is True))) else 0
        w_b = 1 if (common and gap is not None and (gap == 0 or (gap > 0 and div_ok is True))) else 0

        if "W_A" in rec and int(rec["W_A"]) != w_a:
            b["audit_consistency_mismatches"] += 1

        if w_a == 1:
            b["w_a_count"] += 1
            st["a_ids"].add(pid)
            if gap is not None:
                st["g_a"][str(gap)] += 1
            if success_flip:
                b["w_a_success_flips"] += 1
        if w_b == 1:
            b["w_b_count"] += 1
            st["b_ids"].add(pid)
            if gap is not None:
                st["g_b"][str(gap)] += 1
            if success_flip:
                b["w_b_success_flips"] += 1
        if w_b == 1 and w_a == 0:
            if gap is not None:
                st["g_bo"][str(gap)] += 1
            if success_flip:
                b["b_only_success_flips"] += 1
            b["b_only_additions"].append({
                "pair_id": pid,
                "task_id": rec.get("task_id"),
                "skill_id": rec.get("skill_id"),
                "gap": gap,
                "div_ok": div_ok,
                "baseline_reward": rec.get("baseline_reward"),
                "branch_reward": rec.get("branch_reward"),
                "baseline_success": rec.get("baseline_success"),
                "branch_success": rec.get("branch_success"),
                "success_flip": success_flip,
            })

    for ptype, b in buckets.items():
        st = stats[ptype]
        b["unknown_reasons"] = dict(sorted(st["unk"].items()))
        b["gap_distribution_all_with_gap"] = dict(sorted(st["g_all"].items(), key=lambda kv: int(kv[0])))
        b["gap_distribution_w_a"] = dict(sorted(st["g_a"].items(), key=lambda kv: int(kv[0])))
        b["gap_distribution_w_b"] = dict(sorted(st["g_b"].items(), key=lambda kv: int(kv[0])))
        b["gap_distribution_b_only"] = dict(sorted(st["g_bo"].items(), key=lambda kv: int(kv[0])))
        b["a_subset_of_b_verified"] = st["a_ids"].issubset(st["b_ids"])
    return buckets


def _eval_legacy_v1_v2(run_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    events_path = run_dir / "events.jsonl"
    state_path = run_dir / "state.json"
    if not events_path.exists():
        raise FileNotFoundError(f"neither pair_audit.jsonl nor events.jsonl found in {run_dir}")
    events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    train_pairs = list(state.get("train_pairs", []))
    algo_version = str((state.get("config") or {}).get("algo_version", "legacy_unknown"))

    buckets: dict[str, dict[str, Any]] = {
        "source": _empty_bucket(),
        "cross_task": _empty_bucket(),
    }
    src_unk = Counter()
    x_unk = Counter()
    x_gaps = Counter()

    # 1) source 分支 (events.jsonl 中 synthesis 尝试; 旧日志无动作序列及 div_ok/baseline_matched_div)
    for ev in events:
        tid = ev.get("task_id")
        for att in ev.get("synthesis", []) or []:
            if att.get("t_trig") is None:
                continue
            b = buckets["source"]
            b["total"] += 1
            if not att.get("prefix_ok", False):
                b["invalid"] += 1
                continue
            reason = "legacy_missing_action_audit"
            b["unknown"] += 1
            src_unk[reason] += 1
            b["unknown_records"].append({
                "task_id": tid,
                "skill_id": att.get("skill_id"),
                "attempt": att.get("attempt"),
                "reason": reason,
                "legacy_tag": att.get("tag"),
                "legacy_W_h": att.get("W_h"),
                "legacy_W_out": att.get("W_out"),
            })

    # 2) cross_task 分支 (对齐 events["pair"] 与 state["train_pairs"], 不推测缺失字段)
    valid_idx = 0
    for ev in events:
        pair = ev.get("pair")
        if not pair:
            continue
        b = buckets["cross_task"]
        b["total"] += 1
        if not bool(pair.get("valid", False)):
            b["invalid"] += 1
            continue
        tp = train_pairs[valid_idx] if valid_idx < len(train_pairs) else {}
        valid_idx += 1
        t_div = tp.get("t_div")
        t_do = tp.get("t_do")
        legacy_gap = (int(t_do) - int(t_div)) if (t_div is not None and t_do is not None) else None
        if legacy_gap is not None:
            x_gaps[str(legacy_gap)] += 1
        reason = "legacy_missing_baseline_matched_div_div_ok_and_action_audit"
        b["unknown"] += 1
        x_unk[reason] += 1
        b["unknown_records"].append({
            "task_id": ev.get("task_id"),
            "skill_id": pair.get("skill_id"),
            "reason": reason,
            "t_trig": tp.get("t_trig"),
            "t_div": t_div,
            "t_do_try": tp.get("t_do_try"),
            "t_do": t_do,
            "legacy_gap_only": legacy_gap,
            "legacy_a_s": tp.get("a_s"),
            "legacy_d_s": tp.get("d_s"),
            "legacy_f_s": tp.get("f_s"),
            "legacy_w_s": tp.get("w_s"),
            "legacy_w_out": tp.get("w_out"),
            "legacy_tag": pair.get("tag"),
        })

    buckets["source"]["unknown_reasons"] = dict(sorted(src_unk.items()))
    buckets["cross_task"]["unknown_reasons"] = dict(sorted(x_unk.items()))
    buckets["cross_task"]["gap_distribution_all_with_gap"] = dict(sorted(x_gaps.items(), key=lambda kv: int(kv[0])))
    meta = {
        "algo_version": algo_version,
        "aligned_valid_cross_task_pairs": valid_idx,
        "state_train_pairs_len": len(train_pairs),
        "alignment_ok": valid_idx == len(train_pairs),
    }
    return buckets, meta


def evaluate_run_dir(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    audit_path = run_dir / "pair_audit.jsonl"
    if audit_path.exists():
        records = [
            json.loads(line)
            for line in audit_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        buckets = _eval_v3_records(records)
        source_format = "stage1_v3_pair_audit"
        meta: dict[str, Any] = {"audit_records": len(records)}
    else:
        buckets, meta = _eval_legacy_v1_v2(run_dir)
        source_format = "legacy_events_state"

    return {
        "run_dir": str(run_dir),
        "source_format": source_format,
        "meta": meta,
        "scheme_a_rule": "W_A = common AND (gap == 0 OR (gap == 1 AND div_ok))",
        "scheme_b_rule": "W_B = common AND (gap == 0 OR (gap > 0 AND div_ok))",
        "caveat": OFFLINE_CAVEAT,
        "source": buckets["source"],
        "cross_task": buckets["cross_task"],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Read-only offline Scheme A vs Scheme B comparison.")
    p.add_argument("--run-dir", required=True, help="Training run directory (read-only).")
    p.add_argument("--out", required=True, help="Output JSON path (MUST be outside --run-dir).")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    out_path = Path(args.out)
    _validate_out_path(run_dir, out_path)

    report = evaluate_run_dir(run_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "saved": str(out_path),
        "source_format": report["source_format"],
        "source": {k: v for k, v in report["source"].items() if k != "unknown_records"},
        "cross_task": {k: v for k, v in report["cross_task"].items() if k != "unknown_records"},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
