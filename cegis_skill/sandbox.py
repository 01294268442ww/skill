"""只读 AST 白名单沙盒: 安全求值大模型生成的 trigger_py 与 match_py (零 eval, 零 IO, 受限只读推导式)。"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any, Sequence

from cegis_skill.sanitize import contains_sensitive_info, sanitize_params, sanitize_target, sanitize_text
from cegis_skill.types import ActionAttempt, StepRecord

MAX_GUIDANCE_TOKENS = 50
MAX_EXPR_CHARS = 500
MAX_AST_NODES = 120
MAX_COMP_DEPTH = 2
MAX_COMP_ITERS = 256
MAX_COMP_RESULT = 256
MAX_STR_REPEAT = 64

_SAFE_BUILTINS: dict[str, Any] = {
    "len": len,
    "any": any,
    "all": all,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "min": min,
    "max": max,
    "sum": sum,
    "set": set,
    "list": list,
    "tuple": tuple,
    "sorted": sorted,
}

_SAFE_METHODS: dict[type, frozenset[str]] = {
    str: frozenset({"lower", "upper", "strip", "lstrip", "rstrip", "startswith", "endswith", "split", "count", "find"}),
    dict: frozenset({"get", "keys", "values", "items"}),
    list: frozenset({"count"}),
    tuple: frozenset({"count"}),
}

_ALLOWED_STEP_ATTRS = frozenset({"step", "op", "args", "code", "ok", "obs", "apis"})
# v3 严格视图: match_py 仅暴露 op/target/params (隔离 ok/obs/args/code/apis/status/reward/success/rejected)
_MATCH_V3_ATTRS = frozenset({"op", "target", "params"})
_TRIGGER_ACTION_V3_ATTRS = frozenset({"op", "target", "params", "ok", "rejected"})
_STEP_V3_ATTRS = frozenset({"step", "op", "ok", "obs", "actions"})
_TRIGGER_V3_ATTRS = _STEP_V3_ATTRS | _TRIGGER_ACTION_V3_ATTRS

_ALLOWED_NODES = (
    ast.Expression,
    ast.BoolOp,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.ListComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.comprehension,
    # operators
    ast.And,
    ast.Or,
    ast.Not,
    ast.UAdd,
    ast.USub,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Mod,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
)

_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s\w]")


class SandboxError(ValueError):
    """AST 违规、超长或运行期异常。"""


class ExprRuntimeError(SandboxError):
    """受限表达式求值期的预期数据异常 (如缺键、越界、类型错误、除零)。"""


_EXPECTED_EVAL_ERRORS = (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError)


@dataclass(frozen=True)
class _StepView:
    step: int
    op: str
    args: str
    code: str
    ok: bool
    obs: str
    apis: tuple[str, ...]

    @classmethod
    def from_record(cls, r: StepRecord) -> "_StepView":
        return cls(
            step=int(r.step),
            op=str(r.op),
            args=str(r.args),
            code=str(r.args),
            ok=bool(r.ok),
            obs=str(r.obs),
            apis=tuple(str(a) for a in r.apis),
        )


@dataclass(frozen=True)
class _ActionAttemptView:
    """v3 match_py 受限只读视图: 仅暴露动作身份与脱敏参数, 隔离一切执行结果。"""

    op: str
    target: str
    params: dict[str, Any]

    @classmethod
    def from_attempt(cls, a: ActionAttempt) -> "_ActionAttemptView":
        return cls(
            op=str(a.op),
            target=sanitize_target(a.target),
            params=sanitize_params(a.params),
        )


@dataclass(frozen=True)
class _TriggerActionView:
    """v3 trigger_py 内嵌动作只读视图: 可见操作与成功/拒绝状态。"""

    op: str
    target: str
    params: dict[str, Any]
    ok: bool
    rejected: bool

    @classmethod
    def from_attempt(cls, a: ActionAttempt) -> "_TriggerActionView":
        return cls(
            op=str(a.op),
            target=sanitize_target(a.target),
            params=sanitize_params(a.params),
            ok=bool(a.ok),
            rejected=bool(a.rejected),
        )


@dataclass(frozen=True)
class _StepViewV3:
    """v3 trigger_py 历史步只读视图: 不暴露原始代码 args/code 或 apis。"""

    step: int
    op: str
    ok: bool
    obs: str
    actions: tuple[_TriggerActionView, ...]

    @classmethod
    def from_record(cls, r: StepRecord) -> "_StepViewV3":
        acts = tuple(_TriggerActionView.from_attempt(a) for a in (r.actions or ()))
        return cls(
            step=int(r.step),
            op=str(r.op),
            ok=bool(r.ok),
            obs=str(r.obs),
            actions=acts,
        )


def count_guidance_tokens(text: str) -> int:
    """保守 token 估算: 英文单词/数字/标点各计 1, 中文按单字计 1。"""
    return len(_TOKEN_RE.findall(text or ""))


def _validate_comp_target(target: ast.AST, root_names: frozenset[str]) -> list[str]:
    """仅允许推导式内部绑定非下划线、非保留名的只读局部 Name 或单层 Name Tuple。"""
    if isinstance(target, ast.Name) and isinstance(target.ctx, ast.Store):
        names = [target.id]
    elif isinstance(target, ast.Tuple) and isinstance(target.ctx, ast.Store) and target.elts:
        if not all(isinstance(elt, ast.Name) and isinstance(elt.ctx, ast.Store) for elt in target.elts):
            raise SandboxError("disallowed comprehension target")
        names = [elt.id for elt in target.elts]
    else:
        raise SandboxError(f"disallowed comprehension target: {type(target).__name__}")
    for name in names:
        if name.startswith("_"):
            raise SandboxError(f"private comprehension target forbidden: {name}")
        if name in root_names or name in _SAFE_BUILTINS:
            raise SandboxError(f"comprehension target shadows reserved name: {name}")
    return names


def _validate_ast(
    node: ast.AST,
    *,
    scope: frozenset[str],
    root_names: frozenset[str],
    comp_depth: int,
    counter: list[int],
    allowed_attrs: frozenset[str] | None = None,
) -> None:
    attrs = _ALLOWED_STEP_ATTRS if allowed_attrs is None else allowed_attrs
    counter[0] += 1
    if counter[0] > MAX_AST_NODES:
        raise SandboxError("AST too complex")

    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        next_depth = comp_depth + len(node.generators)
        if next_depth > MAX_COMP_DEPTH:
            raise SandboxError("comprehension nesting too deep")
        local_scope = set(scope)
        for gen in node.generators:
            counter[0] += 1
            if counter[0] > MAX_AST_NODES:
                raise SandboxError("AST too complex")
            if gen.is_async:
                raise SandboxError("async comprehension disallowed")
            _validate_ast(
                gen.iter,
                scope=frozenset(local_scope),
                root_names=root_names,
                comp_depth=next_depth,
                counter=counter,
                allowed_attrs=attrs,
            )
            counter[0] += sum(1 for _ in ast.walk(gen.target))
            if counter[0] > MAX_AST_NODES:
                raise SandboxError("AST too complex")
            local_scope.update(_validate_comp_target(gen.target, root_names))
            for cond in gen.ifs:
                _validate_ast(
                    cond,
                    scope=frozenset(local_scope),
                    root_names=root_names,
                    comp_depth=next_depth,
                    counter=counter,
                    allowed_attrs=attrs,
                )
        _validate_ast(
            node.elt,
            scope=frozenset(local_scope),
            root_names=root_names,
            comp_depth=next_depth,
            counter=counter,
            allowed_attrs=attrs,
        )
        return

    if isinstance(node, ast.Name):
        if not isinstance(node.ctx, ast.Load):
            raise SandboxError(f"disallowed syntax: {type(node.ctx).__name__}")
        if node.id not in scope and node.id not in _SAFE_BUILTINS:
            raise SandboxError(f"unknown name: {node.id}")
        return

    if not isinstance(node, _ALLOWED_NODES):
        raise SandboxError(f"disallowed syntax: {type(node).__name__}")
    if isinstance(node, ast.Dict) and any(k is None for k in node.keys):
        raise SandboxError("dict unpacking disallowed")
    if isinstance(node, ast.Attribute):
        if node.attr.startswith("_"):
            raise SandboxError(f"dunder/private attribute forbidden: {node.attr}")
        all_methods = frozenset().union(*_SAFE_METHODS.values())
        if node.attr not in attrs and node.attr not in all_methods:
            raise SandboxError(f"disallowed attribute: {node.attr}")
    if isinstance(node, ast.Call):
        if node.keywords:
            raise SandboxError("keyword arguments disallowed")
        if isinstance(node.func, ast.Name):
            if node.func.id not in _SAFE_BUILTINS:
                raise SandboxError(f"disallowed builtin: {node.func.id}")
        elif isinstance(node.func, ast.Attribute):
            all_methods = frozenset().union(*_SAFE_METHODS.values())
            if node.func.attr not in all_methods:
                raise SandboxError(f"disallowed method call: {node.func.attr}")
        else:
            raise SandboxError("dynamic call target forbidden")

    for child in ast.iter_child_nodes(node):
        _validate_ast(
            child,
            scope=scope,
            root_names=root_names,
            comp_depth=comp_depth,
            counter=counter,
            allowed_attrs=attrs,
        )


def parse_safe_expr(
    expr: str,
    *,
    allowed_names: frozenset[str],
    allowed_attrs: frozenset[str] | None = None,
) -> ast.Expression:
    """解析并静态校验单行只读布尔表达式 (ast.Store 仅限受限推导式局部绑定)。"""
    src = (expr or "").strip()
    if not src:
        raise SandboxError("empty expression")
    if len(src) > MAX_EXPR_CHARS:
        raise SandboxError(f"expression too long ({len(src)} > {MAX_EXPR_CHARS})")
    if "\n" in src or ";" in src:
        raise SandboxError("multi-line or statement separators forbidden")
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as exc:
        raise SandboxError(f"syntax error: {exc.msg}") from exc

    _validate_ast(
        tree,
        scope=allowed_names,
        root_names=allowed_names,
        comp_depth=0,
        counter=[0],
        allowed_attrs=allowed_attrs,
    )
    return tree


@dataclass
class _EvalBudget:
    iters: int = 0
    max_iters: int = MAX_COMP_ITERS


def _eval_node(node: ast.AST, env: dict[str, Any], budget: _EvalBudget | None = None) -> Any:
    if budget is None:
        budget = _EvalBudget()
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env, budget)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in _SAFE_BUILTINS:
            return _SAFE_BUILTINS[node.id]
        raise SandboxError(f"unbound name: {node.id}")
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            val = True
            for v in node.values:
                val = _eval_node(v, env, budget)
                if not val:
                    return val
            return val
        if isinstance(node.op, ast.Or):
            val = False
            for v in node.values:
                val = _eval_node(v, env, budget)
                if val:
                    return val
            return val
        raise SandboxError(f"unsupported boolop: {type(node.op).__name__}")
    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand, env, budget)
        if isinstance(node.op, ast.Not):
            return not operand
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise SandboxError(f"unsupported unaryop: {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, env, budget)
        right = _eval_node(node.right, env, budget)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            if (isinstance(left, (str, list, tuple)) and isinstance(right, int) and right > MAX_STR_REPEAT) or (
                isinstance(right, (str, list, tuple)) and isinstance(left, int) and left > MAX_STR_REPEAT
            ):
                raise SandboxError("sequence repetition too large")
            return left * right
        if isinstance(node.op, ast.Mod):
            return left % right
        raise SandboxError(f"unsupported binop: {type(node.op).__name__}")
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, env, budget)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_node(comp, env, budget)
            if isinstance(op, ast.Eq):
                ok = left == right
            elif isinstance(op, ast.NotEq):
                ok = left != right
            elif isinstance(op, ast.Lt):
                ok = left < right
            elif isinstance(op, ast.LtE):
                ok = left <= right
            elif isinstance(op, ast.Gt):
                ok = left > right
            elif isinstance(op, ast.GtE):
                ok = left >= right
            elif isinstance(op, ast.In):
                ok = left in right
            elif isinstance(op, ast.NotIn):
                ok = left not in right
            elif isinstance(op, ast.Is):
                ok = left is right
            elif isinstance(op, ast.IsNot):
                ok = left is not right
            else:
                raise SandboxError(f"unsupported compare: {type(op).__name__}")
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        return _eval_node(node.body, env, budget) if _eval_node(node.test, env, budget) else _eval_node(node.orelse, env, budget)
    if isinstance(node, ast.List):
        return [_eval_node(e, env, budget) for e in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_node(e, env, budget) for e in node.elts)
    if isinstance(node, ast.Set):
        return {_eval_node(e, env, budget) for e in node.elts}
    if isinstance(node, ast.Dict):
        if any(k is None for k in node.keys):
            raise SandboxError("dict unpacking disallowed")
        return {_eval_node(k, env, budget): _eval_node(v, env, budget) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.Slice):
        return slice(
            _eval_node(node.lower, env, budget) if node.lower is not None else None,
            _eval_node(node.upper, env, budget) if node.upper is not None else None,
            _eval_node(node.step, env, budget) if node.step is not None else None,
        )
    if isinstance(node, ast.Subscript):
        obj = _eval_node(node.value, env, budget)
        idx = _eval_node(node.slice, env, budget)
        return obj[idx]
    if isinstance(node, ast.Attribute):
        obj = _eval_node(node.value, env, budget)
        if isinstance(obj, _StepView) and node.attr in _ALLOWED_STEP_ATTRS:
            return getattr(obj, node.attr)
        if isinstance(obj, _ActionAttemptView) and node.attr in _MATCH_V3_ATTRS:
            return getattr(obj, node.attr)
        if isinstance(obj, _TriggerActionView) and node.attr in _TRIGGER_ACTION_V3_ATTRS:
            return getattr(obj, node.attr)
        if isinstance(obj, _StepViewV3) and node.attr in _STEP_V3_ATTRS:
            return getattr(obj, node.attr)
        raise SandboxError(f"attribute access denied on {type(obj).__name__}.{node.attr}")
    if isinstance(node, ast.Call):
        args = [_eval_node(a, env, budget) for a in node.args]
        if isinstance(node.func, ast.Name):
            fn = _SAFE_BUILTINS.get(node.func.id)
            if fn is None:
                raise SandboxError(f"disallowed builtin: {node.func.id}")
            return fn(*args)
        if isinstance(node.func, ast.Attribute):
            obj = _eval_node(node.func.value, env, budget)
            allowed = _SAFE_METHODS.get(type(obj))
            if not allowed or node.func.attr not in allowed:
                raise SandboxError(f"method denied: {type(obj).__name__}.{node.func.attr}")
            return getattr(obj, node.func.attr)(*args)
        raise SandboxError("dynamic call target forbidden")
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        results = _eval_comp(node.generators, node.elt, env, budget)
        if isinstance(node, ast.SetComp):
            return set(results)
        return results
    raise SandboxError(f"unsupported node: {type(node).__name__}")


def _eval_comp(
    generators: list[ast.comprehension],
    elt: ast.AST,
    env: dict[str, Any],
    budget: _EvalBudget,
) -> list[Any]:
    if not generators:
        return [_eval_node(elt, env, budget)]
    gen = generators[0]
    rest = generators[1:]
    iterable = _eval_node(gen.iter, env, budget)
    out: list[Any] = []
    for item in iterable:
        budget.iters += 1
        if budget.iters > budget.max_iters:
            raise SandboxError("comprehension iteration limit exceeded")
        local = dict(env)
        if isinstance(gen.target, ast.Name):
            local[gen.target.id] = item
        elif isinstance(gen.target, ast.Tuple):
            if not isinstance(item, (tuple, list)) or len(item) != len(gen.target.elts):
                raise SandboxError("comprehension unpack mismatch")
            for name_node, val in zip(gen.target.elts, item):
                if not isinstance(name_node, ast.Name):
                    raise SandboxError("unsupported comprehension target")
                local[name_node.id] = val
        else:
            raise SandboxError("unsupported comprehension target")
        if all(_eval_node(cond, local, budget) for cond in gen.ifs):
            out.extend(_eval_comp(rest, elt, local, budget))
        if len(out) > MAX_COMP_RESULT:
            raise SandboxError("comprehension result too large")
    return out


def eval_trigger(trigger_src: str, task_instruction: str, history: Sequence[StepRecord]) -> bool:
    tree = parse_safe_expr(trigger_src, allowed_names=frozenset({"task", "history"}))
    views = [_StepView.from_record(s) for s in history]
    return bool(_eval_node(tree, {"task": str(task_instruction), "history": views}))


def eval_match(match_src: str, step: StepRecord) -> bool:
    tree = parse_safe_expr(match_src, allowed_names=frozenset({"action"}))
    return bool(_eval_node(tree, {"action": _StepView.from_record(step)}))


def first_trigger_step(trigger_src: str, task_instruction: str, steps: Sequence[StepRecord]) -> int | None:
    """0 ms 在已有轨迹上查找首次满足 trigger(task, history[:t-1]) 的步号 (1-indexed)。"""
    tree = parse_safe_expr(trigger_src, allowed_names=frozenset({"task", "history"}))
    views = [_StepView.from_record(s) for s in steps]
    task_s = str(task_instruction)
    for t in range(1, len(views) + 1):
        if bool(_eval_node(tree, {"task": task_s, "history": views[: t - 1]})):
            return t
    return None


def validate_skill(
    trigger_src: str,
    match_src: str,
    guidance: str,
    baseline_steps: Sequence[StepRecord],
    task_instruction: str = "",
) -> tuple[bool, str]:
    """2 条极简安全守门 (docs/spec.md §2.1): AST 只读白名单 + match 防作弊非空泛检查。"""
    g = (guidance or "").strip()
    if not g:
        return False, "empty_guidance"
    toks = count_guidance_tokens(g)
    if toks > MAX_GUIDANCE_TOKENS:
        return False, f"guidance_too_long({toks}>{MAX_GUIDANCE_TOKENS})"

    try:
        trig_tree = parse_safe_expr(trigger_src, allowed_names=frozenset({"task", "history"}))
        match_tree = parse_safe_expr(match_src, allowed_names=frozenset({"action"}))
    except SandboxError as exc:
        return False, f"sandbox_error:{exc}"

    views = [_StepView.from_record(s) for s in baseline_steps]
    task_s = str(task_instruction)
    t_trig: int | None = None
    try:
        for t in range(1, len(views) + 1):
            res = bool(_eval_node(trig_tree, {"task": task_s, "history": views[: t - 1]}))
            if res and t_trig is None:
                t_trig = t
        match_results = [bool(_eval_node(match_tree, {"action": v})) for v in views]
    except Exception as exc:
        return False, f"eval_error:{type(exc).__name__}:{exc}"

    # 防作弊: match 不能是恒真 (例如 "True" / "bool(action.op)")
    if views and all(match_results):
        return False, "vacuous_match_all_true"
    # 防作弊: 若 trigger 命中基线第 t_trig 步, match 必须对基线该步动作返回 False
    if t_trig is not None and match_results[t_trig - 1]:
        return False, f"match_true_on_baseline_step_{t_trig}"
    # 静态测试: 即使是空轨迹, 也禁止字面常量恒真 match (如 "True" / "1")
    if isinstance(match_tree.body, ast.Constant) and bool(match_tree.body.value):
        return False, "vacuous_match_constant_true"
    return True, "ok"


# ==================== Stage 1 v3 受限视图与校验 ====================


def parse_safe_match_v3(match_src: str) -> ast.Expression:
    return parse_safe_expr(
        match_src,
        allowed_names=frozenset({"action"}),
        allowed_attrs=_MATCH_V3_ATTRS,
    )


def parse_safe_trigger_v3(trigger_src: str) -> ast.Expression:
    return parse_safe_expr(
        trigger_src,
        allowed_names=frozenset({"task", "history"}),
        allowed_attrs=_TRIGGER_V3_ATTRS,
    )


def eval_match_v3_safe(match_src: str, attempt: ActionAttempt) -> tuple[bool | None, str]:
    """受限求值 v3 match_py: 静态违规抛 SandboxError, 预期数据异常返回 (None, 脱敏原因)。"""
    tree = parse_safe_match_v3(match_src)
    view = _ActionAttemptView.from_attempt(attempt)
    try:
        return bool(_eval_node(tree, {"action": view})), ""
    except _EXPECTED_EVAL_ERRORS as exc:
        if isinstance(exc, SandboxError):
            raise
        return None, f"match_eval_error:{type(exc).__name__}:{sanitize_text(exc, 120)}"


def eval_match_v3(match_src: str, attempt: ActionAttempt) -> bool:
    res, err = eval_match_v3_safe(match_src, attempt)
    if res is None:
        raise ExprRuntimeError(err)
    return res


def eval_trigger_v3(trigger_src: str, task_instruction: str, history: Sequence[StepRecord]) -> bool:
    tree = parse_safe_trigger_v3(trigger_src)
    views = [_StepViewV3.from_record(s) for s in history]
    return bool(_eval_node(tree, {"task": str(task_instruction), "history": views}))


def first_trigger_step_v3(trigger_src: str, task_instruction: str, steps: Sequence[StepRecord]) -> int | None:
    """0 ms 在已有轨迹上查找首次满足 v3 trigger(task, history[:t-1]) 的步号 (1-indexed)。"""
    tree = parse_safe_trigger_v3(trigger_src)
    views = [_StepViewV3.from_record(s) for s in steps]
    task_s = str(task_instruction)
    for t in range(1, len(views) + 1):
        if bool(_eval_node(tree, {"task": task_s, "history": views[: t - 1]})):
            return t
    return None


def validate_skill_v3(
    trigger_src: str,
    match_src: str,
    guidance: str,
    baseline_steps: Sequence[StepRecord],
    task_instruction: str = "",
) -> tuple[bool, str]:
    """v3 安全守门: 脱敏字面量检查 + 受限 match_py 视图 + 逐动作非空泛与基线反匹配校验。"""
    g = (guidance or "").strip()
    if not g:
        return False, "empty_guidance"
    toks = count_guidance_tokens(g)
    if toks > MAX_GUIDANCE_TOKENS:
        return False, f"guidance_too_long({toks}>{MAX_GUIDANCE_TOKENS})"
    if contains_sensitive_info(g):
        return False, "sensitive_info_in_guidance"
    if contains_sensitive_info(trigger_src):
        return False, "sensitive_info_in_trigger"
    if contains_sensitive_info(match_src):
        return False, "sensitive_info_in_match"

    try:
        trig_tree = parse_safe_trigger_v3(trigger_src)
        match_tree = parse_safe_match_v3(match_src)
    except SandboxError as exc:
        return False, f"sandbox_error:{exc}"

    if isinstance(match_tree.body, ast.Constant) and bool(match_tree.body.value):
        return False, "vacuous_match_constant_true"
    if not any(isinstance(n, ast.Name) and n.id == "action" for n in ast.walk(match_tree)):
        return False, "vacuous_match_no_action_ref"

    if any(s.actions is None for s in baseline_steps):
        return False, "missing_action_evidence"

    views = [_StepViewV3.from_record(s) for s in baseline_steps]
    task_s = str(task_instruction)
    t_trig: int | None = None
    all_match_results: list[bool] = []
    per_step_match: list[list[bool]] = []
    try:
        for t in range(1, len(views) + 1):
            res = bool(_eval_node(trig_tree, {"task": task_s, "history": views[: t - 1]}))
            if res and t_trig is None:
                t_trig = t
        for step in baseline_steps:
            step_res: list[bool] = []
            ordered = sorted(step.actions or (), key=lambda a: a.event_index)
            for attempt in ordered:
                mr = bool(_eval_node(match_tree, {"action": _ActionAttemptView.from_attempt(attempt)}))
                step_res.append(mr)
                all_match_results.append(mr)
            per_step_match.append(step_res)
    except Exception as exc:
        return False, f"eval_error:{type(exc).__name__}:{exc}"

    if all_match_results and all(all_match_results):
        return False, "vacuous_match_all_true"
    if t_trig is not None and t_trig <= len(per_step_match) and any(per_step_match[t_trig - 1]):
        return False, f"match_true_on_baseline_step_{t_trig}"
    return True, "ok"
