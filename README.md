# nullpath

[![tests](https://github.com/solomonriaz/nullpath/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/nullpath/actions/workflows/tests.yml)

Finds Python code that can crash on `None`, by following every path. It looks into the functions that are called, remembers what is known at every point, and only reports a line if it can tell the whole story of how `None` gets there. In Python's own library it reports 26 places, and I could make 12 of them crash.

```python
import re


def domain(address):
    match = re.search("@(.+)", address)
    if match:
        return match[1]


def is_ours(user):
    where = domain(user.address)
    if user.admin and where is None:
        return True
    return where.endswith("example.com")
```

```
$ python nullpath.py mail.py
mail.py:14:12: `where` can be None here, and None has no `endswith`
    line 12: `user.admin` is false
    line 11: domain() ends without a return and gives back None
```

Someone did think of `None` here, but only for admins.

## Inspired by Meta

[Infer](https://fbinfer.com/docs/about-Infer) is a program from Meta that reads code and finds bugs such as null pointers, also when they pass through several functions and files. I like that it does not run anything and still knows what can go wrong. I wanted to find out how much of that is possible for Python in one file.

This is an independent project. It is not affiliated with Meta and contains no code of Infer.

## How it works

The program walks through a function as Python would, except that it does not know the values. At every `if` it goes both ways and writes down what it has learned: on this side `where` is `None`, on that side it is not. Later conditions have to agree with that, so impossible paths are dropped.

Every function gets a summary with its cases: what comes back, and under which conditions on the parameters. A call then only has to look at the summary, and the cases that do not fit are left out.

It stays silent when it is not sure. A value that comes from somewhere unknown is not suspected. So it needs a reason for every `None`: a `return` without a value, a variable that starts with `None`, a call that leaves a parameter at its default `None`, or a function of the library that is known to give back `None`, such as `re.search`.

## Results

From `results.json`, written by `python benchmark.py`.

**Random programs.** The benchmark writes programs with random conditions, calls and `None` values, and also runs each of them with every input. That shows which lines really crash. It is not meant to warn about a `None` from outside that the function never checks for, so such crashes do not count as missed.

| Version | Programs | Reports | Programs with a missed crash | Programs with a false report |
| --- | --- | --- | --- | --- |
| complete | 10,000 | 14,292 | 0 | 0 |
| without looking into other functions | 1,000 | 893 | 377 | 65 |
| without remembering conditions | 1,000 | 1,700 | 1 | 187 |
| without separate cases for parameters | 1,000 | 2,581 | 0 | 411 |

The other rows show what each idea is worth. The perfect first row does not mean that the program is perfect. The random programs only contain things that it knows about.

**The library of Python 3.13.7.** Without its tests and a few programs such as IDLE, these are 548 files with 282,579 lines. They take 14 seconds. I read all 26 reports by hand.

| What I found | Reports |
| --- | --- |
| It crashes. The benchmark runs a small program for each one that proves it. | 12 |
| It depends on the system, and I could not try it. | 6 |
| It cannot happen, for a reason that the program does not see. | 7 |
| It is meant to fail. | 1 |

One of the twelve: `collections.abc.Sequence` has a method `index(value, start, stop)`. It checks for `start=None`, and a few lines later it computes with it and crashes. Most of the others need an unusual call too. I have not checked which of them are already known to the people who make Python.

## Run it

```
git clone https://github.com/solomonriaz/nullpath
cd nullpath
pip install -e ".[dev]"
pytest
python benchmark.py
```

The benchmark needs Python 3.11 or newer. To check your own code, give the program files or folders:

```
python nullpath.py my_project
```

## Limitations

- If an object is changed through a second name, it does not notice. Then it can miss a crash or report one that cannot happen.
- It follows loops at most twice, and at most 48 paths at any place. That can only hide problems.
- It does not know what generators, decorated functions and most functions of other libraries give back, and says nothing about it.

## License

MIT, for the code in this repository.
