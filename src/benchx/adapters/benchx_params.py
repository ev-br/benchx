"""Parametrized benchmarks as asv defines them (harness-adapter.md §4.3, §6.7).

Standalone: the standard library only, so the adapters copy this file beside the
scripts that run in the benchmark's interpreter, which load it by its path under the
module name `benchx_params`. It is named for benchx because those scripts' directory is
on `sys.path`, where a benchmark's own `import params` must not find it.

A benchmark declares `params` (one list of values per parameter, or a single flat list)
and `param_names`. One combination of values is one case, in `itertools.product` order,
and a value is recorded as the string `stable_repr` gives, as asv does.

It also holds `timed_loop`, the loop the adapters time calls with, and the meters' contract (its docstring).
"""

import functools
import gc
import hashlib
import inspect
import itertools
import math
import re
import textwrap
import time
from collections import Counter


def stable_repr(obj) -> str:
    """repr() without a default `at 0x…` address, so the string is stable across runs."""
    text = repr(obj)
    match = re.match(r"^(<.*) at (0x[\da-fA-F]*)(>)$", text)
    if match:
        default = re.match(r"^(<.*) at (0x[\da-fA-F]*)(>)$", object.__repr__(obj))
        if default and default[2] == match[2]:
            text = match[1] + match[3]
    return text


HOOKS = ("begin", "stop", "wait", "read")
DIRECTIONS = ("lower-is-better", "higher-is-better")
AGGREGATES = ("sum", "max", "last")
HOST_TIME_NAME = "host-time"
RESERVED = ("wall-time", HOST_TIME_NAME)  # the loop's own quantity names
RUNNER_NAMES = ("load-average",)  # the runner's own condition measurement (runner.LOAD; a test keeps the two equal)
MAX_NAME = 64  # the name is part of a result's file name
HOST_TIME = {"unit": "s", "direction": "lower-is-better", "aggregate": "sum"}


def timed_loop(
    func,
    args=(),
    timer=time.perf_counter,
    keep_gc=False,
    kwargs=None,
    meters=(),
    host=None,
    per_call=False,
    before=None,
):
    """pyperf's `time_func(loops)` for `func(*args, **kwargs)`: one clock reading before and one after a
    batch of calls, as pyperf's `bench_func` does, with the collector off while they run unless `keep_gc`.
    What the last call returned is `run.last`, set once the clock has stopped: the loop stores nothing
    at the other calls, so a very fast function reads no slower for it. The arguments are bound once with
    `functools.partial`; a call without any is a plain call, which a `partial` would make slower.

    With no `meters` and no `host`, that is all, and the loop is the one pyperf's `bench_func` has. A meter is an
    instance with up to four methods and a `quantities` dict ({name: {"unit": ..., "direction": ..., "aggregate":
    ...}}); the loop calls them at fixed points around the batch:

        begin()                 before the clock starts; returns a state
        stop(state, value)      right after the last call, inside the clock: queue a device clock's end marker
        wait(state, value)      after every `stop`, inside the clock: block until the work is done
        read(state, value)      after the clock stopped: {quantity: number}; `value` is what the last call returned

    `begin` and `read` run in list order, `stop` and `wait` in reverse order, every `stop` before any `wait`. A
    meter may also have `bind(call)`, called once, here, with the function the loop calls. What the meters
    reported is `run.parts`, a {quantity: number} for the batch; an error in a `read` is in `run.errors` for that
    meter's quantities only, and the clock's value stands. `host` is the name for the time from the first call to
    the end of the last, read before any `stop` or `wait`; asked for, it is reported whether or not a meter waits
    (with none it is the wall time). `per_call` runs `loops` batches of one, combining each quantity by its
    `aggregate` ("sum", "max" or "last"); `before`, if given, is called before each of them, outside the clock (asv's
    `setup` before every call). `run.units` is the declarations, `run.meters` the meters."""
    if before is not None and not per_call:
        raise TypeError("`before` runs before each call: it needs per_call")
    if args or kwargs:
        func = functools.partial(func, *args, **(kwargs or {}))
    meters = list(meters)
    if not meters and not host:  # under per_call a case with no meters runs as batches of one too
        run = _plain(func, timer, keep_gc)
    else:
        _check_meters(meters, func, host)
        run = _metered(func, timer, keep_gc, meters, host)
    return _per_call(run, before) if per_call else run


def carry(run, timed):
    """Make `run`, a function that calls the loop `timed` (to run a setup around it), report what `timed` does:
    its quantities' declarations and meters now, its parts and errors after each call. A loop with no meters has no
    parts. Not its last result: a copy kept here would live through the next batch, and `peak-rss` would count it."""
    run.units, run.meters = getattr(timed, "units", {}), getattr(timed, "meters", [])
    run.parts, run.errors = getattr(timed, "parts", {}), getattr(timed, "errors", {})


def _plain(func, timer, keep_gc):
    # The loop as it was before meters: `tests/test_timed_loop_plain.py` compares its code with the original's.
    def run(loops):
        local_func, local_timer = func, timer  # fast locals, as in pyperf's loop
        enabled = gc.isenabled()
        if not keep_gc:
            gc.disable()
        try:
            if loops != 1:
                calls = range(loops - 1)  # made before the clock starts
                start = local_timer()
                for _ in calls:
                    local_func()
                value = local_func()
            else:
                start = local_timer()
                value = local_func()
            elapsed = local_timer() - start
            run.last = value
            return elapsed
        finally:
            if enabled:
                gc.enable()

    run.last = None  # until a batch has run
    return run


def _declared(meter) -> dict:
    """The meter's quantities with their defaults filled in, checked: a unit is required (a result needs one, as a
    string), a direction is lower-is-better, an aggregate is the last call's."""
    out = {}
    for name, declaration in getattr(meter, "quantities", {}).items():
        if not isinstance(name, str) or not name or any(c.isspace() or c == "," for c in name) or len(name) > MAX_NAME:
            raise TypeError(
                f"{name!r}: a quantity name is a word of at most {MAX_NAME} characters, without spaces or commas "
                f"(`--quantity` splits on them)"
            )
        if not isinstance(declaration.get("unit"), str) or not declaration["unit"]:
            raise TypeError(f"{name!r}: a quantity needs a unit, a string")
        # only what a result carries: another key of the declaration (a note, a numpy scalar) could not be written as JSON
        out[name] = {
            "unit": declaration["unit"],
            "direction": declaration.get("direction", "lower-is-better"),
            "aggregate": declaration.get("aggregate", "last"),
        }
        if out[name]["direction"] not in DIRECTIONS:
            raise TypeError(f"{name!r}: direction must be one of {DIRECTIONS}")
        if out[name]["aggregate"] not in AGGREGATES:
            raise TypeError(f"{name!r}: aggregate must be one of {AGGREGATES}")
    return out


def declarations(meters, host=None) -> dict:
    """{quantity: declaration} of what the meters report, and of the host time when `host` names it: what a loop
    built with them has as `run.units`, known without building one."""
    units = {name: dict(decl) for meter in meters for name, decl in _declared(meter).items()}
    if host:
        units[host] = dict(HOST_TIME)
    return units


def check_meter(meter) -> None:
    """Refuse what is not a meter, or one that would time the launches only, or fail at the first batch inside the
    worker. Called when a benchmark's declaration is listed, and again when the loop is built."""
    if isinstance(meter, type):
        raise TypeError(f"give an instance of {meter.__name__}, not the class")
    if not any(callable(getattr(meter, hook, None)) for hook in HOOKS):
        # a bare function (`device.synchronize`), a number, or a misspelled method would otherwise time the launches only
        raise TypeError(
            f"a meter needs a begin(), stop(state, value), wait(state, value) or read(state, value) "
            f"method, got {meter!r}"
        )
    declared = _declared(meter)
    reads = callable(getattr(meter, "read", None))
    if reads and not declared:
        raise TypeError(f"{meter!r} has a read() and no quantities: say what it reports")
    if declared and not reads:
        raise TypeError(f"{meter!r} declares {sorted(declared)} and has no read(): nothing would report them")


def _check_meters(meters, func, host):
    """Refuse what would time the launches only, or fail at the first batch inside the worker; call `bind`."""
    names = set(RESERVED) | set(RUNNER_NAMES) | ({host} if host else set())
    for meter in meters:
        check_meter(meter)
        bind = getattr(meter, "bind", None)
        if callable(bind):
            bind(func)
        for name in _declared(meter):
            if name in names:
                raise TypeError(f"{name!r} is reported twice or is the loop's own name")
            names.add(name)


def _number(name, value):
    if hasattr(value, "item"):  # a numpy scalar: json cannot write one
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise TypeError(f"{name}: {value!r} is not a finite number")
    return value


def _metered(func, timer, keep_gc, meters, host):
    indexed = list(enumerate(meters))
    begins = [(i, m.begin) for i, m in indexed if callable(getattr(m, "begin", None))]
    stops = [(i, m.stop) for i, m in reversed(indexed) if callable(getattr(m, "stop", None))]
    waits = [(i, m.wait) for i, m in reversed(indexed) if callable(getattr(m, "wait", None))]
    reads = [(i, m.read) for i, m in indexed if callable(getattr(m, "read", None))]
    declared = [_declared(m) for m in meters]
    units = declarations(meters, host)

    def run(loops):
        local_func, local_timer = func, timer
        enabled = gc.isenabled()
        if not keep_gc:
            gc.disable()
        try:
            run.last = None  # what the previous batch returned is not held while this one is measured
            states = [None] * len(meters)
            for i, begin in begins:  # not timed
                states[i] = begin()
            calls = range(loops - 1)
            start = local_timer()
            for _ in calls:
                local_func()
            value = local_func()
            elapsed = local_timer() - start  # when nothing stops or waits, this is the wall time
            issued = elapsed  # the host's time to issue the calls, before any stop or wait
            if stops or waits:
                for i, stop in stops:  # every stop before any wait: an end marker must queue before anything blocks
                    stop(states[i], value)
                for i, wait in waits:
                    wait(states[i], value)
                elapsed = local_timer() - start
            run.last = value
            parts, errors = ({host: issued} if host else {}), {}
            for i, read in reads:  # after the clock stopped
                try:
                    got = read(states[i], value) or {}
                    if set(got) - set(declared[i]):
                        raise TypeError(f"reported {sorted(set(got) - set(declared[i]))}, which it did not declare")
                    if set(declared[i]) - set(got):
                        raise TypeError(f"did not report {sorted(set(declared[i]) - set(got))}")
                    parts.update({name: _number(name, number) for name, number in got.items()})
                except Exception as ex:  # this meter's quantities fail; the batch, and its wall time, stand
                    errors.update({name: f"{type(ex).__name__}: {ex}" for name in declared[i]})
            run.parts, run.errors = parts, errors
            return elapsed
        finally:
            if enabled:
                gc.enable()

    run.last, run.parts, run.errors, run.units, run.meters = None, {}, {}, units, meters
    return run


def combine(parts, errors, batch) -> None:
    """Fold a loop that has just run into `parts` and `errors`, each quantity by its `aggregate`: "sum", "max" or
    "last". The first error of a quantity is kept. Afterwards a quantity with an error is not in `parts` (`kept`)."""
    for name, error in getattr(batch, "errors", {}).items():
        errors.setdefault(name, error)
    for name, number in getattr(batch, "parts", {}).items():
        how = batch.units[name]["aggregate"]
        if name not in parts or how == "last":
            parts[name] = number
        elif how == "sum":
            parts[name] += number
        else:
            parts[name] = max(parts[name], number)


def kept(parts, errors) -> dict:
    """`parts` without the quantities that failed in some batch: such a quantity has no number for the whole."""
    return {name: number for name, number in parts.items() if name not in errors}


def _per_call(batch, before=None):
    """`loops` batches of one, combined by each quantity's `aggregate`: "sum", "max" or "last"."""

    def run(loops):
        run.last = None  # what the previous batch returned is not held while this one is measured
        total, parts, errors = 0.0, {}, {}
        for _ in range(loops):
            if before is not None:
                before()
            total += batch(1)
            combine(parts, errors, batch)
        run.last, run.parts, run.errors = batch.last, kept(parts, errors), errors
        return total

    run.last, run.parts, run.errors = None, {}, {}
    run.units, run.meters = getattr(batch, "units", {}), getattr(batch, "meters", [])
    return run


def source_version(func, decorators=True):
    """The version of a benchmark function, as asv has it: an explicit `version` attribute (any value,
    kept as a string), else a SHA-256 of its source text, which is what asv_runner hashes for a plain
    function: the lines stripped of trailing whitespace, dedented. Comments and docstrings count. What the
    function calls, its `params` and the library under test do not, nor, without `decorators`, the lines
    before `def` (pytest's marks, such as a `parametrize` list). None when the source cannot be read
    (a built-in, code made by `exec`) and no version is declared."""
    declared = getattr(func, "version", None)
    if declared is not None:
        return str(declared)
    try:
        lines, _ = inspect.getsourcelines(func)
    except (OSError, TypeError):
        return None
    if not decorators:
        defined = itertools.dropwhile(lambda line: not line.lstrip().startswith(("def ", "async def ")), lines)
        lines = list(defined) or lines  # a lambda has no `def`
    source = textwrap.dedent("\n".join(line.rstrip() for line in lines)).rstrip()
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def normalize(params, param_names):
    """(values per parameter, parameter names, value strings per parameter).

    The value strings are what is recorded and matched; the same string twice in one
    parameter is suffixed ` (0)`, ` (1)`, so every combination has its own name.
    """
    params = list(params)
    if params and not isinstance(params[0], (tuple, list)):
        params = [params]
    else:
        params = [list(entry) for entry in params]
    param_names = [str(n) for n in param_names][: len(params)]
    param_names += [f"param{k + 1}" for k in range(len(param_names), len(params))]
    ids = []
    for entry in params:
        entry = [stable_repr(item) for item in entry]
        dupes = {n: 0 for n, count in Counter(entry).items() if count > 1}
        for j, n in enumerate(entry):
            if n in dupes:
                entry[j] = f"{n} ({dupes[n]})"
                dupes[n] += 1
        ids.append(entry)
    return params, param_names, ids


def combination(values, index):
    """The `index`-th combination of `values` (one list per parameter), as a tuple."""
    return next(itertools.islice(itertools.product(*values), index, index + 1))


def _search_text(name, combo) -> str:
    """The text a case filter is searched in for one combination: `name(p0, p1)`."""
    return f"{name}({', '.join(combo)})"


def search_name(name, ids, index) -> str:
    """The text a case filter is searched in: `name(p0, p1)` for the `index`-th combination of a
    parametrized benchmark (`ids` are its value strings, one list per parameter), else the name.
    Selecting a case by this text, exactly, is how a caller picks that one case (see `expand`)."""
    return name if index is None else _search_text(name, combination(ids, index))


def expand(name, ids, case_filter):
    """The cases of one benchmark that `case_filter` (a regex, or None for all) selects, as
    (case id, combination index) pairs; the index is None for a benchmark without parameters.

    As in `asv run --bench`, the filter is searched in `name(p0, p1)` once per combination
    of a parametrized benchmark (`ids` are its value strings, one list per parameter), so
    the name alone, with nothing after it, selects every combination, and `name$` none.
    The case id of a combination is `name-INDEX`.
    """
    if not ids:
        return [(name, None)] if not case_filter or re.search(case_filter, name) else []
    return [
        (f"{name}-{i}", i)
        for i, combo in enumerate(itertools.product(*ids))
        if not case_filter or re.search(case_filter, _search_text(name, combo))
    ]


def matches_name_only(name, ids, case_filter) -> bool:
    """Whether a filter that selected none of a benchmark's cases is about this benchmark, though
    not about any of its combinations: it matches the name alone (`name$` is a likely slip), or the
    part of it before its first `\\(` does, so what it gives after the name, the arguments, is
    what fails (in the wrong order, or a value the benchmark does not have)."""
    if not (ids and case_filter):
        return False
    named = case_filter.split(r"\(")[0]
    if not named.strip("^"):  # it starts with its arguments: no name to go by
        return False
    try:
        return bool(re.search(named, name))
    except re.error:
        return False


def installed(project) -> dict:
    """The project as the benchmark's interpreter would import it, for `bx compare` to tell
    whether two sides measured one build (#185): `name`, and `version` and `path` when found.
    The path is the imported module's file, else the one an import would load (a suite may
    import the project only inside its benchmarks), found without importing it. `project` is a
    distribution name, so `-` and `.` become `_` for the module name, as packaging normalizes them."""
    import importlib.metadata
    import importlib.util
    import sys

    found = {"name": project}
    try:
        found["version"] = importlib.metadata.version(project)
    except importlib.metadata.PackageNotFoundError:
        pass
    name = re.sub(r"[-.]+", "_", project)
    module = sys.modules.get(project) or sys.modules.get(name)
    if module is not None:
        found["path"] = getattr(module, "__file__", None)
        for attr in ("__version__", "__git_version__"):
            if isinstance(getattr(module, attr, None), str):
                found[attr.strip("_")] = getattr(module, attr)
    else:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            spec = None
        if spec is not None and spec.origin:
            found["path"] = spec.origin
    return found
