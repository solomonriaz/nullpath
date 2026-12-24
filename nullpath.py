"""Finds Python code that can crash on None, by following every path.

    match = re.match(pattern, line)
    if match is None and strict:
        raise ValueError(line)
    return match.group(1)

Each line here is fine, and still this crashes when `strict` is off. To see that, you have to follow
one path from top to bottom and remember what is known on it. This program does that for all paths
through a function, and into the functions it calls. It only reports a line if it can tell the whole
story of how None gets there.
"""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Iterable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

MOST_PATHS = 48  # per place in a function. More are dropped, which can only hide problems.


class Value(NamedTuple):
    kind: str = "unknown"  # or "none" or "some"
    why: str = ""  # for none: how it got there
    line: int = 0
    is_a: str = ""  # "dict" or "pattern", if that is known
    param: int | None = None  # it is what the caller passed for this parameter
    truth: bool | None = None  # what `if` makes of it, if that is known


UNKNOWN, SOME = Value(), Value("some")


class State:
    """What is known at one place on one path."""

    __slots__ = ("assumed", "facts", "given", "steps", "truth", "values")

    def __init__(
        self, values=None, facts=None, given=None, truth=None, assumed=frozenset(), steps=()
    ):
        self.values: dict[str, Value] = values or {}  # "x" or "self.x" -> what it is
        self.facts: dict[str, bool] = facts or {}  # condition -> did it hold
        self.given: dict[int, str] = given or {}  # parameter -> "none" or "some"
        self.truth: dict[int, bool] = truth or {}  # parameter -> was it true
        self.assumed: frozenset[int] = assumed  # parameters that only the caller could make None
        self.steps: tuple[tuple[int, str], ...] = steps  # the story so far

    def copy(self) -> State:
        return State(dict(self.values), dict(self.facts), dict(self.given), dict(self.truth), self.assumed, self.steps)  # fmt: skip

    def key(self) -> tuple:
        parts = (self.values, self.facts, self.given, self.truth)
        return (*(frozenset(p.items()) for p in parts), self.assumed)

    def look(self, path: str | None) -> Value:
        """What a variable is. If it still is a parameter, everything that was found out about that
        parameter counts too."""
        value = self.values.get(path or "", UNKNOWN)
        i = value.param
        if i is None:
            return value
        if self.given.get(i) == "none":
            return Value("none", f"`{path}` is None on this path")
        sure = value.kind == "some" or i in self.given or self.truth.get(i)
        return value._replace(kind="some" if sure else "unknown", truth=self.truth.get(i))

    def learn(self, node: ast.AST | None, value: Value) -> None:
        """From here on, this is not None."""
        if path := path_of(node):
            self.values[path] = value._replace(kind="some", why="")
        if value.param is not None:
            self.given[value.param] = "some"


class Outcome(NamedTuple):
    """One way in which a function can end, seen from outside."""

    given: tuple[tuple[int, str], ...]
    truth: tuple[tuple[int, bool], ...]
    value: Value
    crash: tuple[int, int] | None = None  # parameter that is None, line


class Report(NamedTuple):
    file: str
    line: int
    column: int
    text: str
    steps: tuple[tuple[int, str], ...]

    def __str__(self) -> str:
        story = "".join(f"\n    line {line}: {text}" for line, text in self.steps)
        return f"{self.file}:{self.line}:{self.column}: {self.text}{story}"


class Flow:
    """Where the paths go after some lines."""

    def __init__(self, states: Iterable[State] = ()) -> None:
        self.next, self.breaks, self.again = list(states), [], []
        self.returns: list[tuple[State, Value]] = []

    def take(self, other: Flow) -> None:
        """Everything but the normal end."""
        self.breaks += other.breaks
        self.again += other.again
        self.returns += other.returns


# Functions of the standard library that say "nothing found" with None.
MAY_BE_NONE = {"re.match", "re.search", "re.fullmatch", "shutil.which", "os.environ.get", "os.getenv", "importlib.util.find_spec", "inspect.getmodule", "inspect.getdoc", "ast.get_docstring", "inspect.currentframe", "ctypes.util.find_library"}  # fmt: skip
NEVER_RETURN = {"sys.exit", "os._exit", "os.abort", "exit", "quit"}
FINE_ON_NONE = set(dir(None))
CATCHES = {"AttributeError", "TypeError", "Exception", "BaseException"}
TRANSPARENT = {"staticmethod", "classmethod", "functools.cache", "functools.lru_cache", "cache", "lru_cache", "typing.override", "override"}  # fmt: skip
SURE = {"str", "int", "float", "list", "set", "tuple", "bool", "repr", "sorted", "open", "range", "type"}  # fmt: skip


def path_of(node: ast.AST | None) -> str | None:
    """A name for things that can be followed: x, x.y, x.y.z"""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and (base := path_of(node.value)):
        return f"{base}.{node.attr}"
    return None


@lru_cache(100_000)
def text_of(node: ast.AST) -> str:
    return ast.unparse(node)


@lru_cache(100_000)
def names_in(text: str) -> frozenset[str]:
    """All names in a condition. Attributes count too, texts do not."""
    found = re.findall(r"'[^']*'|\"[^\"]*\"|([^\W\d]\w*)", text)
    return frozenset(found) - {"", "is", "not", "in", "and", "or", "None", "True", "False"}


def few(states: list[State]) -> list[State]:
    """Without the ones that know the same, and not too many."""
    return list({s.key(): s for s in reversed(states)}.values())[::-1][:MOST_PATHS]


def own_nodes(function: ast.AST) -> Iterator[ast.AST]:
    """Everything in a function that is not in another function inside it."""
    stack = list(ast.iter_child_nodes(function))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef):
            stack += ast.iter_child_nodes(node)


class Function:
    def __init__(self, node: ast.FunctionDef, module: Module, owner: str) -> None:
        self.node, self.module, self.owner = node, module, owner  # owner: its class, or ""
        spec = node.args
        plain = [*spec.posonlyargs, *spec.args]
        self.positional = len(plain)
        self.params = [a.arg for a in (*plain, *spec.kwonlyargs)]
        self.defaults = dict(enumerate(spec.defaults, len(plain) - len(spec.defaults)))
        self.defaults |= {len(plain) + i: d for i, d in enumerate(spec.kw_defaults) if d}
        self.marks = {
            path_of(d.func if isinstance(d, ast.Call) else d) for d in node.decorator_list
        }


class Module:
    def __init__(self, name: str, source: str) -> None:
        self.name, self.tree = name, ast.parse(source)
        self.bases: dict[str, list[str]] = {}
        # local name -> is it relative, path of the file, name there
        self.imports: dict[str, tuple[bool, tuple[str, ...], str]] = {}
        self.all: list[Function] = []
        self._collect(self.tree.body, "")
        names = [f"{f.owner}.{f.node.name}".lstrip(".") for f in self.all]
        # With two functions of the same name, nobody knows which one is meant.
        self.functions = {n: f for n, f in zip(names, self.all) if names.count(n) == 1}

    def _collect(self, body: Iterable[ast.AST], owner: str) -> None:
        for node in body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                self.all.append(Function(node, self, owner))
                self._collect(node.body, f"{owner}.{node.name}<locals>".lstrip("."))
            elif isinstance(node, ast.ClassDef):
                self.bases[node.name] = [b for b in map(path_of, node.bases) if b]
                self._collect(node.body, node.name)
            elif isinstance(node, ast.ImportFrom):
                where = tuple(node.module.split(".")) if node.module else ()
                if node.level:  # starts at the folder of this file
                    where = Path(self.name).parts[: -node.level] + where
                for name in node.names:
                    self.imports[name.asname or name.name] = (bool(node.level), where, name.name)
            elif not isinstance(node, ast.expr):
                self._collect(ast.iter_child_nodes(node), owner)


class Checker:
    def __init__(self, sources: dict[str, str]) -> None:
        self.modules = {name: Module(name, text) for name, text in sources.items()}
        self.by_path = {Path(name).with_suffix("").parts: m for name, m in self.modules.items()}
        self.by_stem: dict[str, list[tuple[str, ...]]] = {}
        for path in self.by_path:
            self.by_stem.setdefault(path[-1], []).append(path)
        self.outcomes: dict[Function, list[Outcome] | None] = {}
        self.reports: dict[tuple[str, int, int], Report] = {}

    def run(self) -> list[Report]:
        for module in self.modules.values():
            for function in module.all:
                self.look_at(function)
        return sorted(self.reports.values())

    def look_at(self, function: Function) -> list[Outcome] | None:
        """All ways in which the function can end, or None if it is being looked at right now."""
        if function not in self.outcomes:
            self.outcomes[function] = None
            self.outcomes[function] = Walk(self, function).outcomes()
        return self.outcomes[function]

    def imported(self, relative: bool, where: tuple[str, ...]) -> Module | None:
        """The file behind an import. We may see only a part of its path, or a longer one."""
        if relative:
            return self.by_path.get(where)
        fits = [p for p in self.by_stem.get(where[-1], []) if all(a == b for a, b in zip(p[::-1], where[::-1]))]  # fmt: skip
        return self.by_path[fits[0]] if len(fits) == 1 else None  # with two, nobody knows

    def find(self, module: Module, owner: str, name: str) -> tuple[Function, int] | None:
        """The function behind a call, if it is one of ours, and how many arguments come before the
        written ones (1 for self)."""
        function, extra = None, 0
        if "." in name and name in module.functions:  # Class.method(self, ...)
            function = module.functions[name]
        elif "." not in name:
            function = module.functions.get(name)
            if not function and name in module.imports:
                *where, there = module.imports[name]
                file = self.imported(*where)
                function = file.functions.get(there) if file else None
        elif name.startswith("self.") and name.count(".") == 1 and owner:
            method, seen, queue = name[5:], set(), [owner]
            if any(
                owner in b and f"{c}.{method}" in module.functions for c, b in module.bases.items()
            ):
                return None  # a subclass does something else
            while queue and not function:
                at = queue.pop(0)
                function = module.functions.get(f"{at}.{method}")
                seen.add(at)
                queue += [b for b in module.bases.get(at, []) if b not in seen]
            extra = 1
        if not function or not function.marks <= TRANSPARENT:
            return None
        return function, 0 if "staticmethod" in function.marks else extra


class Walk:
    """Follows all paths through one function."""

    def __init__(self, checker: Checker, function: Function) -> None:
        self.checker, self.function, self.node = checker, function, function.node
        self.module, self.owner = function.module, function.owner.split(".")[0]
        self.caught: list[bool] = []  # for each `try` around this place: does it catch the crash?
        self.crashes: list[tuple[State, int]] = []  # paths that end if the caller passes None
        self.inside = list(own_nodes(self.node))
        shared = {n for x in ast.walk(self.node) if isinstance(x, ast.Global | ast.Nonlocal) for n in x.names}  # fmt: skip
        bound = {
            x.id for x in self.inside if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)
        }
        for x in self.inside:  # names that are bound by `except`, `match`, `def` and `import`
            bound |= {
                n
                for n in (getattr(x, "name", None), getattr(x, "rest", None))
                if isinstance(n, str)
            }
            if isinstance(x, ast.alias):
                bound.add((x.asname or x.name).split(".")[0])
        self.local = (bound | set(function.params)) - shared  # nobody else can change these

    def outcomes(self) -> list[Outcome]:
        params, owner = self.function.params, self.function.owner
        start = State({name: Value(param=i) for i, name in enumerate(params)})
        if params and owner and "<locals>" not in owner:
            start.values[params[0]] = SOME  # self
        flow = self.block(self.node.body, [start])
        if isinstance(self.node, ast.AsyncFunctionDef) or any(isinstance(x, ast.Yield | ast.YieldFrom) for x in self.inside):  # fmt: skip
            return [Outcome((), (), SOME)]
        body = [x for x in self.node.body if not (isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant))]  # fmt: skip
        if all(isinstance(x, ast.Pass) for x in body):  # only a sketch for subclasses
            return [Outcome((), (), UNKNOWN)]
        name, normal, crashes = self.node.name, {}, {}
        last = Value("none", f"{name}() ends without a return and gives back None", 1)
        for state, value in [*flow.returns, *((s, last) for s in flow.next)]:
            if value.kind == "none" and value is not last:
                value = Value("none", f"{name}() returns None in line {value.line}", 1)
            key = (tuple(sorted(state.given.items())), tuple(sorted(state.truth.items())))
            normal.setdefault((key, value[-1:], value.kind, value.param), Outcome(*key, value))
        for state, line in self.crashes:
            key = (tuple(sorted(state.given.items())), tuple(sorted(state.truth.items())))
            crashes.setdefault(key, Outcome(*key, UNKNOWN, (min(state.assumed), line)))
        return [*normal.values()][:MOST_PATHS] + [*crashes.values()][:MOST_PATHS]

    # ---- problems

    def crash(self, state: State, node: ast.AST, value: Value, what: str) -> None:
        if any(self.caught):
            return
        if state.assumed:  # it is up to the caller, and will be reported there
            self.crashes.append((state, node.lineno))
            return
        key = (self.module.name, node.lineno, node.col_offset)
        steps = tuple(dict.fromkeys(s for s in (*state.steps, (value.line, value.why)) if s[0]))
        name = text_of(node) if len(text_of(node)) < 80 else "this"
        report = Report(self.module.name, node.lineno, node.col_offset + 1, f"`{name}` can be None here, and {what}", steps)  # fmt: skip
        old = self.checker.reports.get(key)
        if not old or len(report.steps) < len(old.steps):
            self.checker.reports[key] = report

    def use(self, node: ast.AST, found: list[tuple[State, Value]], what: str) -> list[tuple[State, Value]]:  # fmt: skip
        """The paths that survive something that None cannot do."""
        alive = []
        for state, value in found:
            if value.kind == "none":
                self.crash(state, node, value, what)
                continue
            if value.kind == "unknown":
                if value.param is not None:  # what if the caller passes None?
                    other = state.copy()
                    other.given[value.param], other.assumed = "none", other.assumed | {value.param}
                    self.crash(other, node, value, what)
                state = state.copy()
                state.learn(node, value)  # it worked, so it is not None
            alive.append((state, value))
        return alive

    # ---- values

    def value(self, node: ast.AST | None, state: State) -> list[tuple[State, Value]]:
        """What an expression can be, with one path for each possibility."""
        if node is None:
            return [(state, SOME)]
        special = getattr(self, f"_{type(node).__name__.lower()}", None)
        if special:
            return special(node, state)
        states = [state]
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                states = [s for old in states for s, _ in self.value(child, old)]
        known = (
            SOME if isinstance(node, ast.List | ast.Tuple | ast.Set | ast.JoinedStr) else UNKNOWN
        )
        if isinstance(node, ast.Dict):
            known = Value("some", is_a="dict")
        return [(s, known) for s in few(states)]

    def settled(self, node: ast.expr, state: State) -> list[tuple[State, Value]]:
        """Like `value`, but conditions take one path for true and one for false. So the program can
        be followed when it stores a condition in a variable and asks for it later."""
        asks = isinstance(node, ast.Call) and path_of(node.func) in ("isinstance", "hasattr")
        if asks or isinstance(node, ast.Compare) or isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):  # fmt: skip
            return [(s, Value("some", truth=holds)) for s, holds in self.decide(node, state)]
        return self.value(node, state)

    def _constant(self, node: ast.Constant, state: State) -> list[tuple[State, Value]]:
        if node.value is None:
            return [(state, Value("none", "None", node.lineno))]
        return [(state, Value("some", truth=bool(node.value)))]

    def _name(self, node: ast.Name, state: State) -> list[tuple[State, Value]]:
        return [(state, state.look(node.id))]

    def _attribute(self, node: ast.Attribute, state: State) -> list[tuple[State, Value]]:
        base = self.value(node.value, state)
        if node.attr not in FINE_ON_NONE:
            base = self.use(node.value, base, f"None has no `{node.attr}`")
        return [(s, s.look(path_of(node))) for s, _ in base]

    def _subscript(self, node: ast.Subscript, state: State) -> list[tuple[State, Value]]:
        base = self.use(node.value, self.value(node.value, state), "None cannot be indexed")
        return [(s, UNKNOWN) for old, _ in base for s, _ in self.value(node.slice, old)]

    def _starred(self, node: ast.Starred, state: State) -> list[tuple[State, Value]]:
        return self.use(node.value, self.value(node.value, state), "None cannot be unpacked")

    def _namedexpr(self, node: ast.NamedExpr, state: State) -> list[tuple[State, Value]]:
        return [(self.assign(node.target, v, s), v) for s, v in self.settled(node.value, state)]

    def _lambda(self, node: ast.Lambda, state: State) -> list[tuple[State, Value]]:
        return [(state, SOME)]  # runs later, when everything may be different

    def _await(self, node: ast.Await, state: State) -> list[tuple[State, Value]]:
        return [(self.forget(s), UNKNOWN) for s, _ in self.value(node.value, state)]

    _yield = _yieldfrom = _await

    def _binop(self, node: ast.BinOp, state: State) -> list[tuple[State, Value]]:
        done, what = [], "None cannot be used in a calculation"
        for s, left in self.value(node.left, state):
            for t, right in self.value(node.right, s):
                pair = [(t, left)]
                if not isinstance(node.op, ast.BitOr):  # `int | None` is fine
                    pair = self.use(node.left, pair, what)
                    if not isinstance(node.op, ast.Mod):  # "%s" % None is fine
                        pair = self.use(node.right, [(u, right) for u, _ in pair], what)
                done += [(u, SOME) for u, _ in pair]
        return done

    def _compare(self, node: ast.Compare, state: State) -> list[tuple[State, Value]]:
        done = [(s, v, node.left) for s, v in self.value(node.left, state)]
        for op, right in zip(node.ops, node.comparators):
            following = []
            for s, left, before in done:
                pair = self.value(right, s)
                if isinstance(op, ast.Lt | ast.LtE | ast.Gt | ast.GtE):
                    what = "None is neither smaller nor larger than something"
                    pair = [(u, v) for t, v in pair for u, _ in self.use(before, [(t, left)], what)]
                    pair = self.use(right, pair, what)
                elif isinstance(op, ast.In | ast.NotIn):
                    pair = self.use(right, pair, "nothing can be `in` None")
                following += [(t, v, right) for t, v in pair]
            done = following
        return [(s, SOME) for s, _, _ in done]

    def _unaryop(self, node: ast.UnaryOp, state: State) -> list[tuple[State, Value]]:
        found = self.value(node.operand, state)
        if not isinstance(node.op, ast.Not):
            found = self.use(node.operand, found, "None cannot be used in a calculation")
        return [(s, SOME) for s, _ in found]

    def _boolop(self, node: ast.BoolOp, state: State) -> list[tuple[State, Value]]:
        first, rest = node.values[0], node.values[1:]
        if not rest:
            return self.settled(first, state)
        done, others = [], ast.copy_location(ast.BoolOp(node.op, rest), rest[0])
        for s, value, holds in self.judge(first, state):
            if holds == isinstance(node.op, ast.And):
                done += self.value(others, s)
            else:  # `x and y` is x if x is false, and that may be None
                done.append((s, value))
        return done

    def _ifexp(self, node: ast.IfExp, state: State) -> list[tuple[State, Value]]:
        return [x for s, holds in self.decide(node.test, state) for x in self.settled(node.body if holds else node.orelse, s)]  # fmt: skip

    def _listcomp(self, node, state: State) -> list[tuple[State, Value]]:
        states = [state]
        for part in node.generators:
            found = [x for s in states for x in self.value(part.iter, s)]
            found = self.use(part.iter, found, "None cannot be looped over")
            states = few([self.assign(part.target, UNKNOWN, s) for s, _ in found])
            for test in part.ifs:
                states = few([s for old in states for s, holds in self.decide(test, old) if holds])
        for part in (node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,):
            states = [s for old in states for s, _ in self.value(part, old)]
        return [(state, SOME)]  # names inside do not leave it, and it may not even run once

    _setcomp = _generatorexp = _dictcomp = _listcomp

    def _call(self, node: ast.Call, state: State) -> list[tuple[State, Value]]:
        name = path_of(node.func) or ""
        found = self.value(node.func, state)
        if isinstance(node.func, ast.Name):
            found = self.use(node.func, found, "None cannot be called")
        owner = path_of(node.func.value) if isinstance(node.func, ast.Attribute) else None
        paths = [(s, (), s.look(owner).is_a) for s, _ in found]
        written = [*node.args, *(k.value for k in node.keywords)]
        for argument in written:
            paths = [(s, (*before, v), a) for old, before, a in paths for s, v in self.settled(argument, old)][:MOST_PATHS]  # fmt: skip
        if name in NEVER_RETURN:
            return []
        if name == "len" and len(node.args) == 1:
            alive = self.use(node.args[0], [(s, v[0]) for s, v, _ in paths], "None has no length")
            return [(s, SOME) for s, _ in alive]
        ours = name and name not in self.local and self.checker.find(self.module, self.owner, name)
        done, method = [], name.rsplit(".", 1)[-1]
        for s, values, is_a in paths:
            if ours:
                done += self.enter(node, *ours, s, values)
                continue
            s = self.forget(s)
            if owner:  # x.append(1) changes whether x is empty
                s.facts.pop(owner, None)
            looks_up = is_a == "dict" and method == "get" and len(written) == 1
            matches = is_a == "pattern" and method in ("match", "search", "fullmatch")
            known = name in MAY_BE_NONE and not (method in ("get", "getenv") and len(written) > 1)
            if known or looks_up or matches:
                nothing = Value("none", f"`{text_of(node)[:60]}` can give back None", node.lineno)
                done += [(s, nothing), (s.copy(), SOME)]
            else:
                kind = {"dict": "dict", "re.compile": "pattern"}.get(name)
                done.append(
                    (s, Value("some", is_a=kind) if kind else SOME if name in SURE else UNKNOWN)
                )
        return done

    def enter(self, node: ast.Call, function: Function, extra: int, state: State, values: tuple[Value, ...]) -> list[tuple[State, Value]]:  # fmt: skip
        """Continues with every way in which one of our own functions can end."""
        outcomes = self.checker.look_at(function)
        plain = not any(isinstance(a, ast.Starred) for a in node.args) and all(
            k.arg for k in node.keywords
        )
        if outcomes is None or not plain:
            return [(self.forget(state), UNKNOWN)]
        name, params, passed = function.node.name, function.params, {}
        for i, (argument, value) in enumerate(zip(node.args, values), extra):
            if i < function.positional:
                passed[i] = (argument, value)
        for word, value in zip(node.keywords, values[len(node.args) :]):
            if word.arg in params:
                passed[params.index(word.arg)] = (word.value, value)
        for i, default in function.defaults.items():
            if i not in passed and isinstance(default, ast.Constant):
                value = Value("some", truth=bool(default.value))
                if default.value is None:
                    value = Value("none", f"{name}() is called without `{params[i]}`, which is then None", node.lineno)  # fmt: skip
                passed[i] = (None, value)
        done = []
        for outcome in outcomes:
            s = self._fits(outcome, passed, state)
            if not s:
                continue
            if outcome.crash:
                i, line = outcome.crash
                argument, value = passed[i]
                self.crash(
                    s, argument or node, value, f"{name}() needs `{params[i]}` in line {line}"
                )
                continue
            value = outcome.value
            if value.kind == "none":
                value = value._replace(line=node.lineno)
            elif value.param is not None:  # it gives back what it got
                same = passed.get(value.param, (None, UNKNOWN))[1]
                value = value._replace(param=same.param) if same.kind == "unknown" else same
            done.append((self.forget(s), value))
        return done

    @staticmethod
    def _fits(outcome: Outcome, passed: dict, state: State) -> State | None:
        """Can the function end like this, with what it gets? If so, this may tell something new about
        the things that were passed."""
        s = state.copy()
        for i, kind in outcome.given:
            argument, value = passed.get(i, (None, UNKNOWN))
            if value.kind != "unknown":
                if value.kind != kind:
                    return None
            elif value.param is not None:
                if s.given.setdefault(value.param, kind) != kind:
                    return None
                if kind == "none":  # only our own caller can make this happen
                    s.assumed |= {value.param}
            elif kind == "none":
                return None  # without a sign that this is None, do not suspect it
            else:
                s.learn(argument, value)
        for i, truth in outcome.truth:
            argument, value = passed.get(i, (None, UNKNOWN))
            known = False if value.kind == "none" else value.truth
            if known is None and value.param is not None:
                known = s.truth.setdefault(value.param, truth)
            elif known is None and (path := path_of(argument)):
                known = s.facts.setdefault(path, truth)
            if known is not None and known != truth:
                return None
        if any(s.truth.get(i) for i, kind in s.given.items() if kind == "none"):
            return None
        return s

    def forget(self, state: State) -> State:
        """After a call into the unknown, attributes and names from outside may have changed."""
        state = state.copy()
        state.values = {k: v for k, v in state.values.items() if k in self.local}
        state.facts = {
            k: v
            for k, v in state.facts.items()
            if not set(k) & set(".([") and all(n in self.local or n.isupper() for n in names_in(k))
        }  # names in capitals are constants  # fmt: skip
        return state

    # ---- conditions

    def decide(self, node: ast.expr, state: State) -> list[tuple[State, bool]]:
        """The paths on which a condition holds, and those on which it does not."""
        return [(s, holds) for s, _, holds in self.judge(node, state)]

    def judge(self, node: ast.expr, state: State) -> list[tuple[State, Value, bool]]:
        """The same, together with the value."""
        yes_no = {h: Value("some", truth=h) for h in (True, False)}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return [(s, yes_no[not h], not h) for s, _, h in self.judge(node.operand, state)]
        if isinstance(node, ast.BoolOp):
            stops, done, states = isinstance(node.op, ast.Or), [], [state]
            for part in node.values:
                found = [x for s in states for x in self.judge(part, s)]
                done += [x for x in found if x[2] == stops]
                states = few([s for s, _, holds in found if holds != stops])
                rest = [x for x in found if x[2] != stops]
            return done + rest
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Is | ast.IsNot | ast.Eq | ast.NotEq):  # fmt: skip
            sides = [node.left, node.comparators[0]]
            nothing = [isinstance(x, ast.Constant) and x.value is None for x in sides]
            if any(nothing):
                asks = isinstance(node.ops[0], ast.Is | ast.Eq)
                return [(s, yes_no[h], h) for s, h in self._is_none(sides[nothing[0]], asks, state)]
        if isinstance(node, ast.Call) and path_of(node.func) in ("isinstance", "hasattr") and len(node.args) == 2:  # fmt: skip
            done, subject, about = [], node.args[0], text_of(node.args[1])
            for s, value in self.value(subject, state):
                if value.kind == "none":
                    holds = "None" in about if path_of(node.func) == "isinstance" else about.strip("'") in FINE_ON_NONE  # fmt: skip
                    done.append((s, yes_no[holds], holds))
                    continue
                yes = s.copy()
                yes.learn(subject, value)
                done += [(yes, yes_no[True], True), (s, yes_no[False], False)]
            return done
        done, text = [], text_of(node)
        stable = not any(
            isinstance(x, ast.Call | ast.NamedExpr | ast.Await) for x in ast.walk(node)
        )
        target = node.target if isinstance(node, ast.NamedExpr) else node
        about, when = self._asks_about(node)
        positive = (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], ast.Gt)
            and text_of(node.comparators[0]) == "0"
        )
        for s, value in self.value(node, state):
            if positive:  # x > 0 cannot be true if x is not even true
                about, when, value = (
                    [node.left],
                    True,
                    value._replace(param=self.quick(node.left, s).param),
                )
                if self.quick(node.left, s).truth is False:
                    done.append((s, yes_no[False], False))
                    continue
            if value.kind == "none" or value.truth is not None:
                done.append((s, value, bool(value.truth)))
                continue
            for holds in (True, False):
                if stable and s.facts.get(text, holds) != holds:
                    continue
                known = [self.quick(a, s) for a in about] if holds == when else []
                if any(v.kind == "none" for v in known):
                    continue
                t = s.copy()
                if stable and text not in t.facts:
                    t.facts[text] = holds
                    t.steps = (*t.steps, (node.lineno, f"`{text[:60]}` is {'true' if holds else 'false'}"))  # fmt: skip
                if value.param is not None and (holds or not positive):
                    t.truth[value.param] = holds
                if holds:
                    t.learn(target, value)
                for argument, v in zip(about, known):
                    t.learn(argument, v)
                done.append((t, value._replace(truth=holds), holds))
        return done

    @staticmethod
    def quick(node: ast.AST, state: State) -> Value:
        if isinstance(node, ast.Constant) and node.value is None:
            return Value("none", "None")
        return state.look(path_of(node))

    @staticmethod
    def _asks_about(node: ast.expr) -> tuple[list[ast.expr], bool]:
        """What cannot be None if this condition is true (or false, says the second value). None is
        never equal to "a". And nobody knows what `ready(x)` checks, but it is hardly true for None."""
        if isinstance(node, ast.Call):
            return [a for a in node.args if path_of(a)], True
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op, right = node.ops[0], node.comparators[0]
            if isinstance(right, ast.Constant) and isinstance(
                op, ast.Eq | ast.NotEq | ast.Is | ast.IsNot
            ):
                return [node.left], isinstance(op, ast.Eq | ast.Is)
            if isinstance(right, ast.Tuple | ast.List | ast.Set) and isinstance(op, ast.In | ast.NotIn) and "None" not in text_of(right):  # fmt: skip
                return [node.left], isinstance(op, ast.In)
        return [], True

    def _is_none(self, node: ast.expr, is_none: bool, state: State) -> list[tuple[State, bool]]:
        done = []
        target = node.target if isinstance(node, ast.NamedExpr) else node
        for s, value in self.value(node, state):
            if value.kind != "unknown":
                done.append((s, (value.kind == "none") == is_none))
                continue
            name, yes, no = text_of(target)[:60], s.copy(), s.copy()
            if path := path_of(target):
                yes.values[path] = Value("none", f"`{name}` is None on this path", node.lineno)
            if value.param is not None:
                yes.given[value.param] = "none"
            no.learn(target, value)
            done += [(yes, is_none)] * (not value.truth) + [(no, not is_none)]
        return done

    # ---- statements

    def assign(self, target: ast.AST, value: Value, state: State) -> State:
        if isinstance(target, ast.Tuple | ast.List):
            for part in target.elts:
                state = self.assign(part, UNKNOWN, state)
            return state
        if isinstance(target, ast.Starred):
            return self.assign(target.value, SOME, state)
        path = path_of(target)
        if not path:
            return state
        state = state.copy()
        state.values = {k: v for k, v in state.values.items() if not k.startswith(path + ".")}
        if value.why == "None":
            value = value._replace(why=f"`{path}` is set to None")
        state.values[path] = value
        root = path.split(".")[0]
        state.facts = {k: v for k, v in state.facts.items() if root not in names_in(k)}
        return state

    def block(self, body: Iterable[ast.stmt], states: list[State]) -> Flow:
        flow = Flow(states)
        for node in body:
            if not flow.next:
                break
            step = getattr(self, f"do_{type(node).__name__.lower()}", self.do_other)
            result = step(node, few(flow.next))
            flow.take(result)
            flow.next = few(result.next)
        return flow

    def do_other(self, node: ast.stmt, states: list[State]) -> Flow:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                states = [s for old in states for s, _ in self.value(child, old)]
        return Flow(states)

    def do_functiondef(self, node, states: list[State]) -> Flow:
        return Flow([self.assign(ast.Name(node.name), SOME, s) for s in states])

    do_asyncfunctiondef = do_classdef = do_functiondef

    def do_import(self, node, states: list[State]) -> Flow:
        for name in node.names:
            local = (name.asname or name.name).split(".")[0]
            states = [self.assign(ast.Name(local), SOME, s) for s in states]
        return Flow(states)

    do_importfrom = do_import

    def do_assign(self, node: ast.Assign, states: list[State]) -> Flow:
        done = []
        for target in node.targets:
            if isinstance(target, ast.Attribute | ast.Subscript):  # a.b = c and a[b] = c use a
                what = "None has no attributes" if isinstance(target, ast.Attribute) else "None cannot be changed"  # fmt: skip
                states = [s for old in states for s, _ in self.use(target.value, self.value(target.value, old), what)]  # fmt: skip
        for state in states:
            for s, value in self.settled(node.value, state):
                for target in node.targets:
                    s = self._store(target, node.value, value, s) if s else None
                if s:
                    done.append(s)
        return Flow(done)

    def _store(self, target: ast.AST, source: ast.expr, value: Value, state: State) -> State | None:
        if not isinstance(target, ast.Tuple | ast.List):
            return self.assign(target, value, state)
        if isinstance(source, ast.Tuple) and len(source.elts) == len(target.elts):
            for part, known in zip(target.elts, [self.quick(x, state) for x in source.elts]):
                state = self.assign(part, known, state)
            return state
        alive = self.use(source, [(state, value)], "None cannot be unpacked")
        return self.assign(target, UNKNOWN, alive[0][0]) if alive else None

    def do_annassign(self, node: ast.AnnAssign, states: list[State]) -> Flow:
        if node.value is None:
            return Flow(states)
        return self.do_assign(
            ast.copy_location(ast.Assign([node.target], node.value), node), states
        )

    def do_augassign(self, node: ast.AugAssign, states: list[State]) -> Flow:
        both = ast.copy_location(ast.BinOp(node.target, node.op, node.value), node)
        return Flow(
            [self.assign(node.target, SOME, s) for old in states for s, _ in self.value(both, old)]
        )

    def do_delete(self, node: ast.Delete, states: list[State]) -> Flow:
        for target in node.targets:
            states = [self.assign(target, UNKNOWN, s) for s in states]
        return Flow(states)

    def do_return(self, node: ast.Return, states: list[State]) -> Flow:
        flow = Flow()
        for state in states:
            if node.value is None:
                flow.returns.append((state, Value("none", "None", node.lineno)))
                continue
            for s, value in self.settled(node.value, state):
                flow.returns.append((s, value._replace(line=node.lineno)))
        return flow

    def do_raise(self, node: ast.Raise, states: list[State]) -> Flow:
        self.do_other(node, states)
        return Flow()

    def do_break(self, node: ast.Break, states: list[State]) -> Flow:
        flow = Flow()
        flow.breaks = states
        return flow

    def do_continue(self, node: ast.Continue, states: list[State]) -> Flow:
        flow = Flow()
        flow.again = states
        return flow

    def do_assert(self, node: ast.Assert, states: list[State]) -> Flow:
        return Flow([s for old in states for s, holds in self.decide(node.test, old) if holds])

    def do_if(self, node: ast.If, states: list[State]) -> Flow:
        found = [x for s in states for x in self.decide(node.test, s)]
        flow = Flow()
        for wanted, body in ((True, node.body), (False, node.orelse)):
            part = self.block(body, few([s for s, holds in found if holds == wanted]))
            flow.take(part)
            flow.next += part.next
        return flow

    def _loop(self, node, states: list[State], begin) -> Flow:
        """Goes through the loop not at all, once, and twice."""
        flow, left, done = Flow(), states, []
        for turn in range(3):
            inside, outside = begin(left, turn)
            done += outside
            if turn == 2 or not inside:
                break
            part = self.block(node.body, few(inside))
            flow.returns += part.returns
            flow.next += part.breaks
            left = few(part.next + part.again)
        after = self.block(node.orelse, few(done))
        flow.take(after)
        flow.next += after.next
        return flow

    def do_while(self, node: ast.While, states: list[State]) -> Flow:
        about = text_of(node.test)

        def begin(states: list[State], turn: int) -> tuple[list[State], list[State]]:
            for s in states if turn else []:  # the loop may have changed what it asks for
                s.facts = {k: v for k, v in s.facts.items() if k not in about}
            found = [x for s in states for x in self.decide(node.test, s)]
            return [s for s, holds in found if holds], [s for s, holds in found if not holds]

        return self._loop(node, states, begin)

    def do_for(self, node: ast.For, states: list[State]) -> Flow:
        found = [x for s in states for x in self.value(node.iter, s)]
        states = [s for s, _ in self.use(node.iter, found, "None cannot be looped over")]
        text = text_of(node.iter)
        written = isinstance(node.iter, ast.Tuple | ast.List)

        def filled(s: State) -> bool | None:
            return bool(node.iter.elts) if written else s.facts.get(text, s.look(text).truth)

        def begin(states: list[State], turn: int) -> tuple[list[State], list[State]]:
            enter = [self.assign(node.target, UNKNOWN, s) for s in states if filled(s) is not False]
            if turn:
                return enter, states
            outside = [s.copy() for s in states if not filled(s)]
            for s in outside:
                s.steps = (*s.steps, (node.lineno, "the loop has nothing to go through"))
            return enter, outside

        return self._loop(node, states, begin)

    do_asyncfor = do_for

    def do_with(self, node: ast.With, states: list[State]) -> Flow:
        quiet = False
        for item in node.items:
            found = [x for s in states for x in self.value(item.context_expr, s)]
            found = self.use(item.context_expr, found, "None cannot be used with `with`")
            states = [self.assign(item.optional_vars, UNKNOWN, s) if item.optional_vars else s for s, _ in found]  # fmt: skip
            quiet |= bool(re.search("suppress|raises", text_of(item.context_expr), re.IGNORECASE))
        if not quiet:
            return self.block(node.body, states)
        self.caught.append(True)
        flow, stops = self._watched(node.body, states)
        self.caught.pop()
        flow.next += stops
        return flow

    do_asyncwith = do_with

    def _watched(self, body: list[ast.stmt], states: list[State]) -> tuple[Flow, list[State]]:
        """Runs some lines, and also returns what is known if one of them fails."""
        flow, stops = Flow(states), list(states)
        for node in body:
            part = self.block([node], flow.next)
            flow.take(part)
            flow.next = part.next
            stops += part.next
        return flow, few(stops)

    def do_try(self, node: ast.Try, states: list[State]) -> Flow:
        names = [text_of(h.type) if h.type else "BaseException" for h in node.handlers]
        self.caught.append(any(c in name for name in names for c in CATCHES))
        flow, stops = self._watched(node.body, states)
        self.caught.pop()
        after = self.block(node.orelse, flow.next)
        flow.take(after)
        flow.next = after.next
        for handler in node.handlers:
            begin = [self.assign(ast.Name(handler.name), SOME, s) if handler.name else s.copy() for s in stops]  # fmt: skip
            for s in begin:
                s.steps = (
                    *s.steps,
                    (handler.lineno, "something failed, and the program goes on here"),
                )
            part = self.block(handler.body, few(begin))
            flow.take(part)
            flow.next += part.next
        if node.finalbody:
            last = Flow()
            for kind in ("next", "breaks", "again"):
                part = self.block(node.finalbody, few(getattr(flow, kind)))
                last.take(part)
                getattr(last, kind).extend(part.next)
            last.returns += flow.returns
            flow = last
        return flow

    do_trystar = do_try

    def do_match(self, node: ast.Match, states: list[State]) -> Flow:
        flow, states = Flow(), [s for old in states for s, _ in self.value(node.subject, old)]
        for case in node.cases:
            begin = states
            if isinstance(case.pattern, ast.MatchSingleton) and case.pattern.value is None:
                found = [x for s in states for x in self._is_none(node.subject, True, s)]
                begin, states = [s for s, h in found if h], [s for s, h in found if not h]
            for part in ast.walk(case.pattern):
                if name := getattr(part, "name", None) or getattr(part, "rest", None):
                    begin = [self.assign(ast.Name(name), UNKNOWN, s) for s in begin]
            if case.guard:
                begin = [s for old in begin for s, holds in self.decide(case.guard, old) if holds]
            part = self.block(case.body, few(begin))
            flow.take(part)
            flow.next += part.next
        flow.next += states
        return flow


def check(sources: dict[str, str]) -> list[Report]:
    """`sources` maps file names to code."""
    return Checker(sources).run()


def main() -> int:
    files = [f for a in sys.argv[1:] for f in (sorted(Path(a).rglob("*.py")) if Path(a).is_dir() else [Path(a)])]  # fmt: skip
    if not files:
        print("usage: nullpath.py file_or_folder ...")
        return 2
    sources = {}
    for file in files:
        try:
            text = file.read_text()
            ast.parse(text)
        except (SyntaxError, ValueError) as problem:
            print(f"{file}: skipped, {problem}", file=sys.stderr)
        else:
            sources[str(file)] = text
    reports = check(sources)
    for report in reports:
        print(report)
    return int(bool(reports))


if __name__ == "__main__":
    sys.exit(main())
