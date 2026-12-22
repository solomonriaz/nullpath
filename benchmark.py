"""Random programs that are also run for real, and the standard library of the Python that runs this.
Writes results.json."""

import json
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nullpath
from test_nullpath import Program

SKIP = {"site-packages", "test", "tests", "idlelib", "turtledemo", "lib2to3", "ensurepip"}

# What I found when I read every place that is reported for Python 3.13.7. The key is a file and a
# piece of the line.
READ = {
    ("_collections_abc.py", "i < stop"): "crashes",
    ("_collections_abc.py", "i += 1"): "crashes",
    ("_osx_support.py", "contents.splitlines"): "crashes",
    ("_pyio.py", "len(data)"): "crashes",
    ("email/charset.py", "encoder_module.header_encode"): "crashes",
    ("importlib/_bootstrap_external.py", "sys.path_hooks"): "crashes",
    ("re/_parser.py", "len(name)"): "crashes",
    ("shlex.py", "self.read_token()"): "crashes",
    ("turtle.py", "t11 * t22"): "crashes",
    ("_aix_support.py", "out.decode"): "depends on the system",
    ("ctypes/_aix.py", "ld_header.rstrip"): "depends on the system",
    ("posixpath.py", "userhome.rstrip"): "depends on the system",
    ("tkinter/__init__.py", "m.groups"): "depends on the system",
    ("tkinter/__init__.py", "len(res)"): "depends on the system",
    ("unittest/mock.py", "_get_signature_object"): "depends on the system",
    ("_pydatetime.py", "_check_date_fields"): "wanted, date(2020) has to fail",
    ("email/message.py", ""): "cannot happen",
    ("modulefinder.py", "parent.__name__"): "cannot happen",
    ("uuid.py", "int &="): "cannot happen",
}

# Small programs that crash at the reported places.
SHOWN = {
    "shlex": "import shlex\ns = shlex.shlex('source', posix=True)\ns.source = 'source'\ns.get_token()",
    "collections.abc, with an end": "from collections.abc import Sequence\nclass Row(Sequence):\n    def __len__(self): return 3\n    def __getitem__(self, i): return 'abc'[i or 0]\nRow().index('b', None, 2)",
    "collections.abc, without": "from collections.abc import Sequence\nclass Row(Sequence):\n    def __len__(self): return 3\n    def __getitem__(self, i): return 'abc'[i or 0]\nRow().index('b', None)",
    "turtle": "import turtle\nfrom types import SimpleNamespace\nturtle.RawTurtle.shapetransform(SimpleNamespace(_shapetrafo=(1, 0, 0, 1)), t11=2)",
    "_pyio": "import _pyio, os\nr, w = os.pipe()\nos.set_blocking(r, False)\n_pyio.FileIO(r).readinto(bytearray(4))",
    "email.charset": "from email.charset import Charset\nCharset('us-ascii').header_encode_lines('hello', iter([60]))",
    "importlib": "import sys\nsys.path_importer_cache.clear()\nsys.path_hooks = None\nimport colorsys",
    "_osx_support": "import _osx_support\n_osx_support._default_sysroot('no-such-compiler')",
    "re, with a lower limit for groups": "import re\nre._parser.MAXGROUPS = 1\nre.compile('(a)(b)(c)')",
}  # fmt: skip


def programs(job):
    name, start = job
    if name == "without looking into calls":
        nullpath.Checker.find = lambda *_: None
    if name == "without remembering conditions":
        look = nullpath.State.look
        nullpath.State.look = lambda self, path: look(self, path)._replace(truth=None)
    if name == "without cases for parameters":
        nullpath.Walk._fits = staticmethod(lambda outcome, passed, state: state.copy())
    count = Counter()
    for seed in range(start, start + 500):
        program = Program(seed)
        reported = {r.line for r in nullpath.check({"code.py": program.code})}
        crashes = program.crashes(("s", ""))
        possible = set().union(*program.crashes(("s", "", None)))
        count.update(programs=1, reports=len(reported), missed=any(not c & reported for c in crashes), wrong=bool(reported - possible))  # fmt: skip
    return name, count


def library():
    root = Path(json.__file__).parents[1]
    paths = [p for p in sorted(root.rglob("*.py")) if not SKIP & set(p.relative_to(root).parts)]
    files = {str(p.relative_to(root)): p.read_text() for p in paths}
    begin = time.perf_counter()
    reports = nullpath.check(files)
    seconds = time.perf_counter() - begin
    rows, verdicts = [], Counter()
    for r in reports:
        line = files[r.file].splitlines()[r.line - 1].strip()
        verdict = next((v for (file, part), v in READ.items() if file == r.file and part in line + r.text), "not read")  # fmt: skip
        verdicts[verdict] += 1
        rows.append(
            {"place": f"{r.file}:{r.line}", "line": line, "report": r.text, "verdict": verdict}
        )
    lines = sum(len(t.splitlines()) for t in files.values())
    return {"files": len(files), "lines": lines, "seconds": round(seconds, 1), "reports": len(rows), "verdicts": verdicts, "list": rows}  # fmt: skip


def shown(item):
    """The error, and all lines that were being executed at that time."""
    name, code = item
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    lines = re.findall(r"([\w.]+?)(?:\.py)?[>\"]+, line (\d+)", run.stderr)
    error = run.stderr.strip().splitlines()[-1] if run.returncode else "no crash"
    return name, {
        "error": error,
        "lines": [f"{file.split('.')[-1]}:{line}" for file, line in lines],
    }


if __name__ == "__main__":
    names = [
        "complete",
        "without looking into calls",
        "without remembering conditions",
        "without cases for parameters",
    ]
    jobs = [("complete", s) for s in range(100_000, 110_000, 500)] + [
        (n, s) for n in names[1:] for s in (0, 500)
    ]
    totals = {n: Counter() for n in names}
    with ProcessPoolExecutor(max_tasks_per_child=1) as pool:
        lib = pool.submit(library)
        for name, count in pool.map(programs, jobs):
            totals[name].update(count)
        results = {
            "python": sys.version.split()[0],
            "random programs": totals,
            "library": lib.result(),
        }
        results["shown"] = dict(pool.map(shown, SHOWN.items()))
    hit = {line for s in results["shown"].values() for line in s["lines"]}
    for row in results["library"]["list"]:
        if row["verdict"] == "crashes":  # only if one of the programs really crashed there
            row["seen"] = row["place"].split("/")[-1].replace(".py", "") in hit
    unseen = [r["place"] for r in results["library"]["list"] if not r.get("seen", True)]
    print("said to crash, but not seen:", unseen)
    for name, count in totals.items():
        print(name, dict(count))
    print({k: v for k, v in results["library"].items() if k != "list"})
    print(*results["shown"].items(), sep="\n")
    with open("results.json", "w") as file:
        json.dump(results, file, indent=2)
