"""Stage 1 零 LLM 成本单测 + 真实 AppWorld worker prefix_replay 集成测试。"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from cegis_skill.attribution import admit_decision, attribute_pair, compute_fcr
from cegis_skill.engine import run_eval_frozen, run_stage1_train
from cegis_skill.envs.appworld_env import AppWorldClient, parse_actor_code
from cegis_skill.llm import LLMResponse
from cegis_skill.sandbox import SandboxError, eval_match, eval_trigger, first_trigger_step, validate_skill
from cegis_skill.types import Skill, StepRecord, TaskInfo, Trajectory


def _step(i: int, op: str, args: str, ok: bool = True, obs: str = "ok") -> StepRecord:
    return StepRecord(step=i, op=op, args=args, ok=ok, obs=obs, apis=(op,) if op != "python" else ())


def test_sandbox_allows_safe_and_blocks_attacks():
    hist = [_step(1, "gmail.search_messages", "a()", True, "x" * 600)]
    assert eval_trigger('history and history[-1].op == "gmail.search_messages" and len(history[-1].obs) > 500', "t", hist)
    assert eval_match('action.op == "gmail.search_messages" and "page_index" in action.args', _step(2, "gmail.search_messages", "page_index=2"))

    for bad in [
        "__import__('os').system('id')",
        "open('/etc/passwd')",
        "action.__class__.__mro__",
        "eval('1+1')",
        "[x for x in ().__class__.__bases__]",
        "getattr(action, 'op')",
        "1; 2",
        "True\nFalse",
    ]:
        with pytest.raises(SandboxError):
            eval_match(bad, hist[0])


def test_validate_skill_anti_cheat():
    base = [_step(1, "take", "take apple 1"), _step(2, "put", "put apple 1 on table 1")]
    ok, reason = validate_skill('len(history) == 1', "True", "heat apple", base, "heat the apple")
    assert not ok and "vacuous" in reason

    ok, reason = validate_skill('len(history) == 1', 'action.op == "put"', "heat apple", base, "heat the apple")
    assert not ok and "baseline_step_2" in reason

    ok, reason = validate_skill('len(history) == 1', 'action.op == "heat"', "heat apple first", base, "heat the apple")
    assert ok and reason == "ok"


def test_attribution_all_6_truth_table_rows():
    sk = Skill("p_001", "src", [1.0, 0.0], 'len(history) == 1', 'action.op == "heat"', "heat first")

    # 1. Invalid prefix / infra
    t0 = Trajectory("q", [_step(1, "a", "a"), _step(2, "b", "b")], 0.0, False)
    t1 = Trajectory("q", [_step(1, "a", "a"), _step(2, "heat", "heat")], 1.0, True)
    assert attribute_pair(t0, t1, sk, 2, prefix_ok=False).tag == "invalid_infra_or_replay"
    t0_inf = Trajectory("q", t0.steps, 0.0, False, infra_error=True)
    assert attribute_pair(t0_inf, t1, sk, 2, prefix_ok=True).tag == "invalid_infra_or_replay"

    # 2. Causal win (direct at t_div) & 1-step legal prep
    r_win = attribute_pair(t0, t1, sk, 2, prefix_ok=True)
    assert (r_win.w_s, r_win.l_s, r_win.tag) == (1, 0, "causal_win")
    t1_prep = Trajectory("q", [_step(1, "a", "a"), _step(2, "go", "go microwave", True), _step(3, "heat", "heat", True)], 1.0, True)
    r_prep = attribute_pair(t0, t1_prep, sk, 2, prefix_ok=True)
    assert (r_prep.w_s, r_prep.d_s, r_prep.tag) == (1, 1, "causal_win")

    # 3. False credit: not_A_s (like ALFWorld p_016)
    t1_fc = Trajectory("q", [_step(1, "a", "a"), _step(2, "go", "go cart 1")], 1.0, True)
    r_fc = attribute_pair(t0, t1_fc, sk, 2, prefix_ok=True)
    assert (r_fc.w_out, r_fc.w_s, r_fc.tag) == (1, 0, "false_credit_not_A_s")

    # 4. Ambiguous divergence & failed-DO fallback
    t1_amb = Trajectory("q", [_step(1, "a", "a"), _step(2, "x", "x"), _step(3, "y", "y"), _step(4, "heat", "heat")], 1.0, True)
    assert attribute_pair(t0, t1_amb, sk, 2, prefix_ok=True).tag == "false_credit_ambiguous_or_fallback"
    t1_fb = Trajectory("q", [_step(1, "a", "a"), _step(2, "heat", "heat1", False), _step(3, "heat", "heat2", True)], 1.0, True)
    r_fb = attribute_pair(t0, t1_fb, sk, 2, prefix_ok=True)
    assert (r_fb.w_out, r_fb.w_s, r_fb.f_s, r_fb.tag) == (1, 0, 1, "false_credit_ambiguous_or_fallback")

    # 5. Confirmed harm (like ALFWorld p_001)
    t0_win = Trajectory("q", [_step(1, "a", "a"), _step(2, "b", "b")], 1.0, True)
    t1_harm = Trajectory("q", [_step(1, "a", "a"), _step(2, "heat", "heat", False)], 0.0, False)
    r_harm = attribute_pair(t0_win, t1_harm, sk, 2, prefix_ok=True)
    assert (r_harm.w_s, r_harm.l_s, r_harm.tag) == (0, 1, "confirmed_harm")

    # 6. Tie (identical trace or equal reward)
    assert attribute_pair(t0, t0, sk, 2, prefix_ok=True).tag == "tie"
    t1_eq = Trajectory("q", [_step(1, "a", "a"), _step(2, "heat", "heat")], 0.0, False)
    assert attribute_pair(t0, t1_eq, sk, 2, prefix_ok=True).tag == "tie"

    # Eq. (2) FCR & Eq. (3) Admit
    assert compute_fcr([r_win, r_fc, r_fb]) == pytest.approx(2 / 3)
    assert admit_decision(wins=1, losses=0, pairs=2) == "pending"
    assert admit_decision(wins=1, losses=1, pairs=2) == "suppressed"  # 1 负早停
    assert admit_decision(wins=2, losses=0, pairs=4) == "verified"
    assert admit_decision(wins=1, losses=0, pairs=4) == "suppressed"


class _MockEnv:
    """模拟确定性环境: 必须先执行 fix 才成功; 追踪 replay_prefix 与 reset 调用。"""

    def __init__(self, harm_tasks: set[str] | None = None):
        self.harm_tasks = harm_tasks or set()
        self.task_id = ""
        self.steps: list[StepRecord] = []
        self.replayed = 0

    def reset(self, task_id: str, max_interactions: int = 30):
        self.task_id = task_id
        self.steps = []

    def step(self, code: str):
        i = len(self.steps) + 1
        done = i >= 2
        rec = _step(i, code, code, ok=True, obs=f"{self.task_id}:{i}:{code}")
        self.steps.append(rec)
        return rec, rec.obs, done

    def replay_prefix(self, task_id: str, codes, expected_hashes, max_interactions: int = 30):
        self.reset(task_id, max_interactions)
        self.replayed += len(codes)
        out_s, out_h = [], []
        ok = True
        for i, c in enumerate(codes):
            rec, h, _ = self.step(c)
            out_s.append(rec)
            out_h.append(h)
            if h != expected_hashes[i]:
                ok = False
        return ok, out_s, out_h, False

    def evaluate(self):
        ops = [s.op for s in self.steps]
        if self.task_id in self.harm_tasks:
            won = "fix" not in ops
        else:
            won = "fix" in ops
        return (1.0 if won else 0.0), won, {}


class _MockLLM:
    def __init__(self, fail_first_n_proposals: int = 0):
        self.actor_calls = 0
        self.prop_calls = 0
        self.fail_first_n_proposals = fail_first_n_proposals
        self.seen_hints: list[str | None] = []

    def chat_actor(self, messages):
        self.actor_calls += 1
        payload = json.loads(messages[-1]["content"])
        hint = payload.get("hint_for_this_step_only")
        self.seen_hints.append(hint)
        code = "fix" if hint else ("init" if payload["step"] == 1 else "wrong")
        return LLMResponse(json.dumps({"code": code}), "", "mock", 10, 2, 0, 0.01)

    def chat_proposer(self, messages):
        self.prop_calls += 1
        if self.prop_calls <= self.fail_first_n_proposals:
            obj = {"abstain": False, "trigger_py": "len(history) == 99", "match_py": 'action.op == "fix"', "guidance": "do fix"}
        else:
            obj = {"abstain": False, "trigger_py": "len(history) == 1", "match_py": 'action.op == "fix"', "guidance": "do fix"}
        return LLMResponse(json.dumps(obj), "thinking", "mock", 20, 15, 10, 0.01)


def test_engine_end_to_end_replay_retry_backpressure_and_admit():
    # q1 fails -> attempt 0 untriggered -> attempt 1 W_h=1 -> enters L_pend
    # q2..q5 trigger s_watch (blind-locked), ReplayAndBranch replays step 1 with 0 actor calls -> 4 wins -> verified!
    # q6 eval uses L_ver only at step 2 (non-persistent!)
    tasks = [TaskInfo(f"q{i}", "do task A") for i in range(1, 6)]
    env = _MockEnv()
    llm = _MockLLM(fail_first_n_proposals=1)
    emb = lambda xs: np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(xs), 1))
    bmsg = lambda task, hist, guidance=None: [{"role": "user", "content": json.dumps({"step": len(hist) + 1, "hint_for_this_step_only": guidance})}]

    verified, pending, suppressed, ledger = run_stage1_train(
        tasks, env, llm, emb, bmsg, parse_actor_code,
        tau=0.80, r_max=3, n_pair=4, k_win=2, max_steps=2,
    )
    assert llm.prop_calls == 2  # q1 retried once, q2..q5 blocked by backpressure!
    assert env.replayed == 5  # q1 source + q2..q5 blind pairs each replayed step 1 with 0 LLM calls
    assert len(verified) == 1 and len(pending) == 0 and len(suppressed) == 0
    assert verified[0].wins == 4 and verified[0].losses == 0

    # Frozen eval: step 2 injects once; step 1 has None hint
    llm_eval = _MockLLM()
    trajs, t_dep = run_eval_frozen(
        [TaskInfo("q_test", "do task A")], env, llm_eval, emb, bmsg, parse_actor_code,
        verified_skills=verified, tau=0.80, max_steps=2,
    )
    assert trajs[0].success and t_dep == 12 * 2
    assert llm_eval.seen_hints == [None, "do fix"]


def test_fifo_watch_and_verified_pending_collision():
    from cegis_skill.engine import run_episode

    emb = lambda xs: np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(xs), 1))
    bmsg = lambda task, hist, guidance=None: [{"role": "user", "content": json.dumps({"step": len(hist) + 1, "hint_for_this_step_only": guidance})}]
    s_ver = Skill("v_1", "s0", [1.0, 0.0], "len(history) == 1", 'action.op == "fix"', "v_hint", status="verified", wins=3)
    s_pend = Skill("p_1", "s0", [1.0, 0.0], "len(history) == 1", 'action.op == "fix"', "p_hint", status="pending")
    env = _MockEnv()
    llm = _MockLLM()
    _, t_trig = run_episode(
        env, TaskInfo("q", "do A"), llm, bmsg, parse_actor_code,
        verified_skills=[s_ver], e_q=[1.0, 0.0], tau=0.80, max_steps=2, s_watch=s_pend,
    )
    assert t_trig is None  # 同一步正式技能优先, 不碰撞盲锁 pending
    assert llm.seen_hints == [None, "v_hint"]


def test_parse_actor_code_variants():
    assert parse_actor_code('{"code": "print(1)"}') == "print(1)"
    assert parse_actor_code("```python\nx = 1\n```") == "x = 1"


def test_suppressed_on_failing_task_unlocks_resynthesis():
    class _PartialFailEnv(_MockEnv):
        def evaluate(self):
            ops = [s.op for s in self.steps]
            if self.task_id == "q2":
                # Baseline gets 0.5 (< theta_win=1.0), skill "fix" drops to 0.0 -> L_s=1 -> suppressed
                return (0.0 if "fix" in ops else 0.5), False, {}
            won = "fix" in ops
            return (1.0 if won else 0.0), won, {}

    tasks = [TaskInfo("q1", "do task A"), TaskInfo("q2", "do task A")]
    env = _PartialFailEnv()
    llm = _MockLLM()
    emb = lambda xs: np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(xs), 1))
    bmsg = lambda task, hist, guidance=None: [{"role": "user", "content": json.dumps({"step": len(hist) + 1, "hint_for_this_step_only": guidance})}]

    verified, pending, suppressed, ledger = run_stage1_train(
        tasks, env, llm, emb, bmsg, parse_actor_code,
        tau=0.80, r_max=1, n_pair=4, k_win=2, theta_win=1.0, max_steps=2,
    )
    assert len(verified) == 0 and len(pending) == 0 and len(suppressed) == 1
    assert ledger.events[1]["pair"]["decision"] == "suppressed"
    assert "synthesis" in ledger.events[1]
    assert llm.prop_calls == 3  # q1: 1 call (s_001); q2: unlocked after suppression, 1+r_max=2 calls


def test_sandbox_bounded_comprehensions_and_illegal_writes():
    import ast
    from cegis_skill.sandbox import _ALLOWED_NODES

    assert ast.Store not in _ALLOWED_NODES

    hist = [
        _step(1, "gmail.search_messages", "a()", True, "ok"),
        _step(2, "spotify.show_liked_songs", "b()", False, "401"),
    ]
    assert eval_trigger('any(h.op == "gmail.search_messages" for h in history)', "t", hist)
    assert not eval_trigger("all(h.ok for h in history)", "t", hist)
    assert eval_trigger('any("spotify" in a for h in history for a in h.apis)', "t", hist)
    assert eval_trigger("len([h for h in history if not h.ok]) >= 1", "t", hist)
    assert eval_trigger('len({a for h in history for a in h.apis}) == 2', "t", hist)
    assert eval_trigger('any(k == "x" for k, v in {"x": 1}.items())', "t", hist)

    for bad in [
        "(x := 1)",
        "[x for x in history if (y := x)]",
        "len([x for x in history]) > 0 and x",
        "[1 for h.op in history]",
        "[1 for history[0] in history]",
        "[task for task in history]",
        "[len for len in history]",
        "[c for h in history for a in h.apis for c in a]",
        "[[[z for z in y] for y in x] for x in [[history]]]",
        'any(a == "z" for a in "a"*40 for b in "b"*40)',
        '100 * "a"',
        "{**{}}",
        "[_x for _x in history]",
    ]:
        with pytest.raises(SandboxError):
            eval_trigger(bad, "t", hist)


def test_train_only_split_guard():
    client = object.__new__(AppWorldClient)
    client.allowed_splits = frozenset({"train"})
    for forbidden in ("dev", "test_normal", "test_challenge"):
        with pytest.raises(PermissionError):
            client.load_split(forbidden)


def test_train_checkpoint_resume_equivalence(tmp_path):
    from cegis_skill.engine import summarize_train_ledger

    tasks = [TaskInfo(f"q{i}", "do task A") for i in range(1, 6)]
    emb = lambda xs: np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(xs), 1))
    bmsg = lambda task, hist, guidance=None: [{"role": "user", "content": json.dumps({"step": len(hist) + 1, "hint_for_this_step_only": guidance})}]

    # Reference uninterrupted run
    v_ref, p_ref, s_ref, l_ref = run_stage1_train(
        tasks, _MockEnv(), _MockLLM(fail_first_n_proposals=1), emb, bmsg, parse_actor_code,
        tau=0.80, r_max=3, n_pair=4, k_win=2, max_steps=2,
    )
    sum_ref = summarize_train_ledger(v_ref, p_ref, s_ref, l_ref)

    # Split run: q1..q2 then resume q1..q5
    ckpt = tmp_path / "ckpt"
    run_stage1_train(
        tasks[:2], _MockEnv(), _MockLLM(fail_first_n_proposals=1), emb, bmsg, parse_actor_code,
        tau=0.80, r_max=3, n_pair=4, k_win=2, max_steps=2, checkpoint_dir=ckpt,
    )
    assert len((ckpt / "events.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert (ckpt / "state.json").exists() and (ckpt / "summary.json").exists()

    # Mismatched config must raise ValueError
    with pytest.raises(ValueError):
        run_stage1_train(
            tasks, _MockEnv(), _MockLLM(), emb, bmsg, parse_actor_code,
            tau=0.70, r_max=3, n_pair=4, k_win=2, max_steps=2, checkpoint_dir=ckpt,
        )

    v_res, p_res, s_res, l_res = run_stage1_train(
        tasks, _MockEnv(), _MockLLM(fail_first_n_proposals=0), emb, bmsg, parse_actor_code,
        tau=0.80, r_max=3, n_pair=4, k_win=2, max_steps=2, checkpoint_dir=ckpt,
    )
    sum_res = summarize_train_ledger(v_res, p_res, s_res, l_res)

    assert [s.to_dict() for s in v_res] == [s.to_dict() for s in v_ref]
    assert [s.to_dict() for s in p_res] == [s.to_dict() for s in p_ref]
    assert [s.to_dict() for s in s_res] == [s.to_dict() for s in s_ref]
    assert l_res.t_train == l_ref.t_train
    assert [r.to_dict() for r in l_res.train_pairs] == [r.to_dict() for r in l_ref.train_pairs]
    assert len((ckpt / "events.jsonl").read_text(encoding="utf-8").splitlines()) == 5
    assert sum_res == sum_ref


@pytest.mark.skipif(
    not Path(os.environ.get("APPWORLD_PYTHON", "/root/ww/envs/appworld_env/bin/python")).exists(),
    reason="AppWorld env not present",
)
def test_real_appworld_worker_replay_prefix():
    client = AppWorldClient()
    try:
        tasks = client.load_split("train")
        assert len(tasks) >= 6
        tid = tasks[0].task_id
        client.reset(tid, max_interactions=10)
        s1, h1, _ = client.step("print(apis.api_docs.show_app_descriptions())")
        s2, h2, _ = client.step("print(apis.api_docs.show_api_descriptions(app_name='spotify'))")
        assert s1.ok and s2.ok
        ok, replayed_steps, replayed_hashes, done = client.replay_prefix(tid, [s1.args, s2.args], [h1, h2], max_interactions=10)
        assert ok and len(replayed_steps) == 2 and replayed_hashes == [h1, h2] and not done
        assert first_trigger_step('history and history[-1].op == "api_docs.show_app_descriptions"', tasks[0].instruction, replayed_steps) == 2
    finally:
        client.close()


def test_openai_api_embedder_normalizes_batches_and_caches():
    from types import SimpleNamespace
    from cegis_skill.embedder import OpenAIAPIEmbedder

    calls = []

    class _FakeEmbeddings:
        def create(self, model, input, encoding_format):
            calls.append((model, list(input), encoding_format))
            # Return items in reverse order with non-unit norms to verify sorting & L2 norm
            data = []
            for idx, txt in reversed(list(enumerate(input))):
                base = float(len(txt) + 1)
                data.append(SimpleNamespace(index=idx, embedding=[3.0 * base, 4.0 * base, 0.0]))
            return SimpleNamespace(data=data)

    fake_client = SimpleNamespace(embeddings=_FakeEmbeddings())
    emb = OpenAIAPIEmbedder(
        "https://secret-embed.example/v1",
        "sk-secret-embed-key",
        "fake-embed-model",
        batch_size=2,
        client=fake_client,
    )
    vecs = emb.encode(["a", "bb", "ccc", "dddd", "eeeee"])
    assert len(calls) == 3  # 5 items / batch_size 2 -> 3 calls
    assert vecs.shape == (5, 3)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert np.allclose(vecs[0], np.array([0.6, 0.8, 0.0], dtype=np.float32), atol=1e-5)

    # Repeat call hits cache with 0 extra API calls
    vecs2 = emb.encode(["ccc", "a"])
    assert len(calls) == 3
    assert np.allclose(vecs2[0], vecs[2]) and np.allclose(vecs2[1], vecs[0])

    # Secret redaction on API error
    class _FailEmbeddings:
        def create(self, **kwargs):
            raise RuntimeError("bad auth sk-secret-embed-key at https://secret-embed.example/v1")

    emb_fail = OpenAIAPIEmbedder(
        "https://secret-embed.example/v1",
        "sk-secret-embed-key",
        "fake-embed-model",
        max_retries=1,
        client=SimpleNamespace(embeddings=_FailEmbeddings()),
    )
    with pytest.raises(RuntimeError) as exc_info:
        emb_fail.encode(["hello"])
    msg = str(exc_info.value)
    assert "sk-secret-embed-key" not in msg and "secret-embed.example" not in msg
    assert "<EMBED_KEY>" in msg and "<EMBED_URL>" in msg


def test_openai_api_embedder_curl_fallback_no_secret_in_argv(monkeypatch):
    import subprocess
    from types import SimpleNamespace
    from cegis_skill.embedder import OpenAIAPIEmbedder

    recorded = []

    def _fake_run(cmd, input, capture_output, text):
        recorded.append((list(cmd), input))
        body = json.dumps({
            "data": [
                {"index": 1, "embedding": [0.0, 3.0, 4.0]},
                {"index": 0, "embedding": [3.0, 4.0, 0.0]},
            ]
        })
        return SimpleNamespace(returncode=0, stdout=body + "\n__HTTP_STATUS__:200", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    emb = OpenAIAPIEmbedder(
        "https://secret-embed.example/v1",
        "sk-secret-embed-key-999",
        "Qwen/Qwen3-Embedding-4B",
        max_retries=1,
    )
    # Force fallback via connection error on first _get_client call
    def _boom():
        raise RuntimeError("Connection error.")

    monkeypatch.setattr(emb, "_get_client", _boom)
    vecs = emb.encode(["first", "second"])
    assert emb._prefer_curl is True
    assert len(recorded) == 1
    cmd, stdin_cfg = recorded[0]
    assert all("sk-secret-embed-key-999" not in arg for arg in cmd)
    assert all("secret-embed.example" not in arg for arg in cmd)
    assert "Authorization: Bearer sk-secret-embed-key-999" in stdin_cfg
    assert "https://secret-embed.example/v1/embeddings" in stdin_cfg
    assert vecs.shape == (2, 3)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert np.allclose(vecs[0], np.array([0.6, 0.8, 0.0], dtype=np.float32), atol=1e-5)

    # Subsequent uncached batch uses curl directly without calling _get_client again
    vecs2 = emb.encode(["third", "fourth"])
    assert len(recorded) == 2 and vecs2.shape == (2, 3)
