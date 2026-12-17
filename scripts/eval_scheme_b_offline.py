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


def _is_strict_bool(v: Any) -> bool:
    return isinstance(v, bool)


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_strict_pos_int(v: Any) -> bool:
    return _is_strict_int(v) and v >= 1


def _is_strict_bit(v: Any) -> bool:
    return _is_strict_int(v) and v in (0, 1)


def _empty_bucket() -> dict[str, Any]:
    return {
        "total": 0,
        "invalid": 0,
        "data_errors": 0,
        "data_error_reasons": {},
        "determinable": 0,
        "unknown": 0,
        "unknown_reasons": {},
        "w_a_count": 0,
        "w_b_count": 0,
        "a_subset_of_b_verified": True,
        "b_only_all_gap_gt_1_and_div_ok": True,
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
        "data_error_records": [],
    }


def _eval_v3_records(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    buckets: dict[str, dict[str, Any]] = {
        "source": _empty_bucket(),
        "cross_task": _empty_bucket(),
    }
    stats: dict[str, dict[str, Any]] = {}

    def _ensure_bucket(ptype: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if ptype not in buckets:
            buckets[ptype] = _empty_bucket()
        if ptype not in stats:
            stats[ptype] = {
                "unk": Counter(),
                "err": Counter(),
                "g_all": Counter(),
                "g_a": Counter(),
                "g_b": Counter(),
                "g_bo": Counter(),
                "a_ids": set(),
                "b_ids": set(),
            }
        return buckets[ptype], stats[ptype]

    for k in ("source", "cross_task"):
        _ensure_bucket(k)

    # 先检查全局 pair_id 唯一性, 重复记录全部隔离为 data_error
    id_counts: Counter[str] = Counter()
    for rec in records:
        if isinstance(rec, dict) and isinstance(rec.get("pair_id"), str) and rec["pair_id"].strip():
            id_counts[rec["pair_id"].strip()] += 1

    def _mark_error(b: dict[str, Any], st: dict[str, Any], pid: str, rec: Any, reason: str) -> None:
        b["data_errors"] += 1
        st["err"][reason] += 1
        b["data_error_records"].append({
            "pair_id": pid,
            "task_id": rec.get("task_id") if isinstance(rec, dict) else None,
            "skill_id": rec.get("skill_id") if isinstance(rec, dict) else None,
            "reason": reason,
        })

    def _mark_unknown(
        b: dict[str, Any], st: dict[str, Any], pid: str, rec: dict[str, Any], reason: str,
        t_div: Any = None, t_do: Any = None, gap: Any = None,
    ) -> None:
        b["unknown"] += 1
        st["unk"][reason] += 1
        b["unknown_records"].append({
            "pair_id": pid,
            "task_id": rec.get("task_id"),
            "skill_id": rec.get("skill_id"),
            "reason": reason,
            "t_div": t_div,
            "t_do": t_do,
            "gap": gap,
        })

    for rec in records:
        ptype = str(rec.get("pair_type", "cross_task")) if isinstance(rec, dict) else "cross_task"
        b, st = _ensure_bucket(ptype)
        b["total"] += 1

        if not isinstance(rec, dict):
            _mark_error(b, st, "", rec, "record_not_dict")
            continue
        raw_pid = rec.get("pair_id")
        if not isinstance(raw_pid, str) or not raw_pid.strip():
            _mark_error(b, st, "", rec, "missing_or_invalid_pair_id")
            continue
        pid = raw_pid.strip()
        if id_counts[pid] > 1:
            _mark_error(b, st, pid, rec, "duplicate_pair_id")
            continue

        if "valid" not in rec or not _is_strict_bool(rec["valid"]):
            _mark_error(b, st, pid, rec, "missing_or_invalid_valid")
            continue
        if rec["valid"] is False:
            b["invalid"] += 1
            continue

        # 严格校验时间点与 gap 类型及一致性
        t_trig = rec.get("t_trig")
        if "t_trig" in rec and t_trig is not None and not _is_strict_pos_int(t_trig):
            _mark_error(b, st, pid, rec, "invalid_t_trig_type")
            continue
        t_do_try = rec.get("t_do_try")
        if "t_do_try" in rec and t_do_try is not None and not _is_strict_pos_int(t_do_try):
            _mark_error(b, st, pid, rec, "invalid_t_do_try_type")
            continue

        t_div_present = "t_div" in rec
        t_do_present = "t_do" in rec
        t_div = rec.get("t_div")
        t_do = rec.get("t_do")
        if t_div_present and t_div is not None and not _is_strict_pos_int(t_div):
            _mark_error(b, st, pid, rec, "invalid_t_div_type")
            continue
        if t_do_present and t_do is not None and not _is_strict_pos_int(t_do):
            _mark_error(b, st, pid, rec, "invalid_t_do_type")
            continue

        if t_trig is not None:
            if t_div is not None and t_div < t_trig:
                _mark_error(b, st, pid, rec, "t_div_before_t_trig")
                continue
            if t_do is not None and t_do < t_trig:
                _mark_error(b, st, pid, rec, "t_do_before_t_trig")
                continue
            if t_do_try is not None and t_do_try < t_trig:
                _mark_error(b, st, pid, rec, "t_do_try_before_t_trig")
                continue
        if "t_do_try" in rec:
            if t_do is not None and t_do_try is None:
                _mark_error(b, st, pid, rec, "t_do_without_t_do_try")
                continue
            if t_do is not None and t_do_try is not None and t_do < t_do_try:
                _mark_error(b, st, pid, rec, "t_do_before_t_do_try")
                continue

        exp_gap: int | None = (t_do - t_div) if (t_div is not None and t_do is not None) else None
        if "gap" in rec:
            raw_gap = rec["gap"]
            if raw_gap is None:
                if exp_gap is not None:
                    _mark_error(b, st, pid, rec, "gap_missing_for_present_times")
                    continue
            elif not _is_strict_int(raw_gap):
                _mark_error(b, st, pid, rec, "invalid_gap_type")
                continue
            elif exp_gap is None or raw_gap != exp_gap:
                _mark_error(b, st, pid, rec, "gap_mismatch")
                continue
        gap = exp_gap
        if gap is not None:
            st["g_all"][str(gap)] += 1

        # 严格校验 evidence_complete / reward_improved / W_out / A_s / F_s / baseline_matched_div / div_ok / W_A
        if "evidence_complete" in rec and not _is_strict_bool(rec["evidence_complete"]):
            _mark_error(b, st, pid, rec, "invalid_evidence_complete_type")
            continue
        ev_complete = rec.get("evidence_complete")

        ri_present = "reward_improved" in rec
        wo_present = "W_out" in rec
        if ri_present and not _is_strict_bool(rec["reward_improved"]):
            _mark_error(b, st, pid, rec, "invalid_reward_improved_type")
            continue
        if wo_present and not _is_strict_bit(rec["W_out"]):
            _mark_error(b, st, pid, rec, "invalid_W_out_type")
            continue
        if ri_present and wo_present and int(rec["reward_improved"]) != int(rec["W_out"]):
            _mark_error(b, st, pid, rec, "reward_improved_W_out_mismatch")
            continue
        reward_improved: bool | None = (
            rec["reward_improved"] if ri_present else (bool(rec["W_out"]) if wo_present else None)
        )

        a_present = "A_s" in rec
        f_present = "F_s" in rec
        if a_present and not _is_strict_bit(rec["A_s"]):
            _mark_error(b, st, pid, rec, "invalid_A_s_type")
            continue
        if f_present and not _is_strict_bit(rec["F_s"]):
            _mark_error(b, st, pid, rec, "invalid_F_s_type")
            continue

        if "baseline_matched_div" in rec and rec["baseline_matched_div"] is not None and not _is_strict_bool(rec["baseline_matched_div"]):
            _mark_error(b, st, pid, rec, "invalid_baseline_matched_div_type")
            continue
        if "div_ok" in rec and rec["div_ok"] is not None and not _is_strict_bool(rec["div_ok"]):
            _mark_error(b, st, pid, rec, "invalid_div_ok_type")
            continue
        if "W_A" in rec and not _is_strict_bit(rec["W_A"]):
            _mark_error(b, st, pid, rec, "invalid_W_A_type")
            continue
        if "success_flip" in rec and not _is_strict_bool(rec["success_flip"]):
            _mark_error(b, st, pid, rec, "invalid_success_flip_type")
            continue

        # 缺失必要字段一律标记 unknown, 严禁给 F_s 等字段补默认值
        if "evidence_complete" not in rec:
            _mark_unknown(b, st, pid, rec, "missing_evidence_complete", t_div, t_do, gap)
            continue
        if ev_complete is not True:
            _mark_unknown(b, st, pid, rec, str(rec.get("unknown_reason") or "missing_action_evidence"), t_div, t_do, gap)
            continue
        if reward_improved is None:
            _mark_unknown(b, st, pid, rec, "missing_reward_improved", t_div, t_do, gap)
            continue
        if not t_div_present:
            _mark_unknown(b, st, pid, rec, "missing_t_div", t_div, t_do, gap)
            continue
        if not t_do_present:
            _mark_unknown(b, st, pid, rec, "missing_t_do", t_div, t_do, gap)
            continue
        if not a_present:
            _mark_unknown(b, st, pid, rec, "missing_A_s", t_div, t_do, gap)
            continue
        if not f_present:
            _mark_unknown(b, st, pid, rec, "missing_F_s", t_div, t_do, gap)
            continue

        a_s = int(rec["A_s"])
        f_s = int(rec["F_s"])
        if (a_s == 1) != (t_do is not None):
            _mark_error(b, st, pid, rec, "A_s_t_do_mismatch")
            continue
        if "t_do_try" in rec:
            if f_s == 1 and t_do_try is None:
                _mark_error(b, st, pid, rec, "F_s_without_t_do_try")
                continue
            if a_s == 1 and f_s == 0 and t_do_try is None:
                _mark_error(b, st, pid, rec, "A_s_without_t_do_try")
                continue

        baseline_matched_div = rec.get("baseline_matched_div")
        div_ok = rec.get("div_ok")
        if t_div is not None and ("baseline_matched_div" not in rec or baseline_matched_div is None):
            _mark_unknown(b, st, pid, rec, "missing_baseline_matched_div", t_div, t_do, gap)
            continue
        if gap is not None and gap > 0 and ("div_ok" not in rec or div_ok is None):
            _mark_unknown(b, st, pid, rec, "missing_div_ok", t_div, t_do, gap)
            continue

        success_flip = bool(rec.get("success_flip", False))
        b["determinable"] += 1
        common = (
            reward_improved is True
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
        b["data_error_reasons"] = dict(sorted(st["err"].items()))
        b["gap_distribution_all_with_gap"] = dict(sorted(st["g_all"].items(), key=lambda kv: int(kv[0])))
        b["gap_distribution_w_a"] = dict(sorted(st["g_a"].items(), key=lambda kv: int(kv[0])))
        b["gap_distribution_w_b"] = dict(sorted(st["g_b"].items(), key=lambda kv: int(kv[0])))
        b["gap_distribution_b_only"] = dict(sorted(st["g_bo"].items(), key=lambda kv: int(kv[0])))
        b["a_subset_of_b_verified"] = st["a_ids"].issubset(st["b_ids"])
        b["b_only_all_gap_gt_1_and_div_ok"] = all(
            item["gap"] is not None and item["gap"] > 1 and item["div_ok"] is True
            for item in b["b_only_additions"]
        )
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

    all_invariants_ok = all(
        b["data_errors"] == 0
        and b["audit_consistency_mismatches"] == 0
        and b["a_subset_of_b_verified"]
        and b["b_only_all_gap_gt_1_and_div_ok"]
        for b in (buckets["source"], buckets["cross_task"])
    )
    return {
        "run_dir": str(run_dir),
        "source_format": source_format,
        "meta": meta,
        "all_invariants_ok": all_invariants_ok,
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
