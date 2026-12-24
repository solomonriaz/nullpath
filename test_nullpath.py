import itertools
import random
import textwrap
import traceback

import pytest

from nullpath import check


def lines(code: str) -> list[int]:
    return [r.line for r in check({"code.py": textwrap.dedent(code).lstrip()})]


CASES = {
    "a check that does not always stop": (
        """
        import re
        def first(pattern, line, strict):
            match = re.match(pattern, line)
            if match is None and strict:
                raise ValueError(line)
            return match.group(1)
        """,
        [6],
    ),
    "a check that stops": (
        """
        import re
        def first(pattern, line):
            match = re.match(pattern, line)
            if not match:
                return ""
            return match.group(1)
        """,
        [],
    ),
    "None from another function": (
        """
        def find(users, name):
            for user in users:
                if user.name == name:
                    return user
        def greet(users, name):
            return find(users, name).title()
        """,
        [6],
    ),
    "None into another function": (
        """
        def shout(text):
            return text.upper()
        def calls(flag):
            x = None
            if flag:
                x = "a"
            shout("b")
            if flag:
                return shout(x)
            return shout(x)
        """,
        [10],
    ),
    "the same flag twice": (
        """
        def f(flag):
            x = None
            if flag:
                x = "a"
            if flag:
                return x.upper()
        """,
        [],
    ),
    "a flag that is changed": (
        """
        def f(flag, other):
            x = None
            if flag:
                x = "a"
            flag = other
            if flag:
                return x.upper()
        """,
        [7],
    ),
    "a condition in a variable": (
        """
        def f(x):
            known = x is not None
            y = x if known else None
            if known:
                return y.upper()
            return y.lower()
        """,
        [6],
    ),
    "a default": (
        """
        def cut(text, end=None):
            return text.rstrip(end) + end.upper()
        def f():
            return cut("a", "b") + cut("a")
        """,
        [4],
    ),
    "a method": (
        """
        class A:
            def find(self, x):
                if x:
                    return "a"
                return None
            def use(self, x):
                return self.find(x).upper()
        class B:
            def find(self, x):
                return None
            def use(self):
                return self.find(1).upper()
        class C(B):
            def find(self, x):
                return "c"
        """,
        [7],
    ),
    "caught": (
        """
        def f():
            x = None
            try:
                return x.upper()
            except AttributeError:
                return x.lower()
        """,
        [6],
    ),
    "an attribute that a call may have set": (
        """
        class A:
            def f(self):
                self.x = None
                self.prepare()
                self.x.go()
            def g(self):
                self.x = None
                self.x.go()
        """,
        [8],
    ),
    "a global that a call may have set": (
        """
        db = None
        def init():
            global db
            db = {}
        def get(x):
            if db is None:
                init()
            return db.get(x)
        def wrong(x):
            if db is None:
                return db.get(x)
        """,
        [11],
    ),
    "loops": (
        """
        def last(items):
            x = None
            for item in items:
                x = item
            return x.upper()
        def sure(items):
            x = None
            if not items:
                return ""
            for item in items:
                x = "a"
            return x.upper()
        def always():
            x = None
            for item in (1, 2):
                x = "a"
            return x.upper()
        """,
        [5],
    ),
    "short circuits": (
        """
        def f(a, b):
            x = "a" if a else None
            y = x and x.upper()
            z = x or "b"
            z.upper()
            if x is None or x.upper() == b:
                return 1
            assert (n := x) is not None
            return n.lower() + y.lower()
        def g(a):
            x = "a" if a else None
            return x or x.upper()
        """,
        [12],
    ),
    "types and texts": (
        """
        def f() -> int | None:
            kinds = int | None
            return "%s" % None, None == 1, None is kinds
        def g(k=None):
            v = None
            if k == "a":
                v = "a"
            if k == "a" and hasattr(v, "upper"):
                return v.upper()
            return None in ("a", "b") and v.upper()
        """,
        [],
    ),
    "a dict": (
        """
        def f(key):
            prices = {"a": "1"}
            return prices.get(key).strip() + prices.get(key, "0").strip()
        """,
        [3],
    ),
    "with": (
        """
        from contextlib import suppress
        def f():
            x = None
            with suppress(AttributeError):
                x.upper()
            with x:
                pass
        """,
        [6],
    ),
    "match": (
        """
        def f(a):
            x = "a" if a else None
            match x:
                case None:
                    return x.upper()
                case y:
                    return x.upper()
        """,
        [5],
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_by_hand(name):
    code, expected = CASES[name]
    assert lines(code) == expected


def test_the_story():
    code = CASES["None from another function"][0]
    text = str(check({"code.py": textwrap.dedent(code).lstrip()})[0])
    assert text.startswith(
        "code.py:6:12: `find(users, name)` can be None here, and None has no `title`"
    )
    assert "line 6: find() ends without a return and gives back None" in text


def test_functions_from_other_files():
    files = {"a.py": "def find(x):\n    if x:\n        return x\n", "b.py": "from a import find\ndef f(x):\n    return find(x).go\n"}  # fmt: skip
    assert [(r.file, r.line) for r in check(files)] == [("b.py", 3)]


def test_files_with_the_same_name():
    maybe, never = "def find(x):\n    if x:\n        return x\n", "def find(x):\n    return 'a'\n"
    util = [("p/a/util.py", maybe), ("p/b/util.py", never)]
    for files in (util, util[::-1]):
        for place, where, reports in (("a", "p.a.util", 1), ("b", "p.b.util", 0), ("a", ".util", 1), ("b", ".util", 0), ("a", "..b.util", 0), ("a", "util", 0), ("a", "other.util", 0)):  # fmt: skip
            main = f"from {where} import find\ndef f(x):\n    return find(x).go\n"
            assert len(check({**dict(files), f"p/{place}/main.py": main})) == reports, where


def test_recursion_ends():
    assert lines("def f(n):\n    if n:\n        return f(n - 1)\n    return None\n\ndef g(n):\n    return f(n).x\n") == [7]  # fmt: skip


class Program:
    """A random program. Its functions have two flags and two texts as parameters."""

    def __init__(self, seed: int) -> None:
        self.rng, self.out = random.Random(seed), []
        for n in range(3):
            self.out.append(f"def f{n}(a, b, x, y):")
            self.block(n, 1, self.rng.randint(4, 8))
        self.code = "\n".join(self.out) + "\n"

    def text(self, n: int) -> str:
        options = ["None", "'s'", "x", "y", "z", "x or y", "x and 's'", "x if a else y", "y if x is None else x"]  # fmt: skip
        calls = [f"f{self.rng.randrange(n)}({self.rng.choice(['a', 'b', 'True', 'not a'])}, b, {self.rng.choice('xyz')}, {self.rng.choice(['x', 'y', 'None'])})"] if n else []  # fmt: skip
        return self.rng.choice(options + 4 * calls)

    def test(self) -> str:
        return self.rng.choice(["a", "b", "not a", "a and b", "x is None", "y is not None", "z", "not x", "a or y is None", "x is None and b", "a and not (x or b)"])  # fmt: skip

    def block(self, n: int, depth: int, size: int) -> None:
        pad = "    " * depth
        if depth == 1:
            self.out.append(pad + "z = 's'")
        for _ in range(size):
            kind = self.rng.random()
            if kind < 0.3:
                self.out.append(f"{pad}{self.rng.choice('xyz')} = {self.text(n)}")
            elif kind < 0.5:
                self.out.append(f"{pad}{self.rng.choice('xyz')}.upper()")
            elif kind < 0.6:
                self.out.append(f"{pad}b = {self.rng.choice(['a', 'x is None', 'not b', 'True'])}")
            elif kind < 0.9 and depth < 3:
                self.out.append(f"{pad}if {self.test()}:")
                self.block(n, depth + 1, self.rng.randint(1, 2))
                if self.rng.random() < 0.5:
                    self.out.append(f"{pad}else:")
                    self.block(n, depth + 1, self.rng.randint(1, 2))
            else:
                self.out.append(f"{pad}return {self.text(n)}" if depth > 1 else f"{pad}pass")

    def crashes(self, texts: tuple) -> list[set[int]]:
        """Runs every function with all flags and the given texts. For every crash, the lines that
        were being executed."""
        space, found = {}, []
        exec(compile(self.code, "code.py", "exec"), space)  # noqa: S102
        for n, a, b in itertools.product(range(3), (False, True), (False, True)):
            for x, y in itertools.product(texts, repeat=2):
                try:
                    space[f"f{n}"](a, b, x, y)
                except AttributeError as problem:
                    frames = traceback.extract_tb(problem.__traceback__)
                    found.append({f.lineno for f in frames if f.filename == "code.py"})
        return found


@pytest.mark.parametrize("part", range(8))
def test_random_programs(part):
    """Every crash must have been predicted, and every prediction must come true for some input.
    A None that comes from outside, for a parameter that the function never checks, does not count."""
    for seed in range(part * 100, part * 100 + 100):
        program = Program(seed)
        reported = {r.line for r in check({"code.py": program.code})}
        for crash in program.crashes(("s", "")):
            assert crash & reported, f"missed {crash} in\n{program.code}"
        possible = set().union(*program.crashes(("s", "", None)))
        assert reported <= possible, f"wrong {reported - possible} in\n{program.code}"
