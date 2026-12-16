"""ASV's benchmark language, read and run without asv (harness-adapter.md §6.7).

Standalone: the standard library only, so the adapter copies this file beside
each case's driver and the benchmark's interpreter imports it from there. The
parameter conventions are in `benchx_params.py`, which it loads from its own
directory, so that file is copied with it.

This is the part of asv that gives a benchmark file its meaning: which
functions and methods are benchmarks, how attributes resolve (the function,
then the class instance, then the module), `params` and `param_names`, the
`setup`/`teardown`/`setup_cache` hooks, skipping by `NotImplementedError` or
`skip_params`, and the `version` hash of the benchmark's code. It follows
asv_runner 0.3 (discovery.py, benchmarks/_base.py, benchmarks/time.py) so that
names, parameter strings and versions agree with what asv itself reports.
The timing loop is `benchx_params.timed_loop`; the driver hands `time_func` to pyperf. A benchmark declares the
meters of the quantities beyond wall-time as a `meters` attribute (`benchx_meters.py`, which is copied with this file).
"""

import hashlib
import importlib
import importlib.machinery
import importlib.util
import inspect
import itertools
import json
import os
import pkgutil
import re
import sys
import textwrap
import time
import traceback


def _load_params():
    """benchx_params.py, beside this file: by its path and under its own module name, so that
    nothing on sys.path (a benchmark's own `params` module, say) can stand in for it."""
    if "benchx_params" in sys.modules:
        return sys.modules["benchx_params"]
    spec = importlib.util.spec_from_file_location(
        "benchx_params", os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchx_params.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["benchx_params"] = module
    spec.loader.exec_module(module)
    return module


params_ = _load_params()


def _load_meters():
    """benchx_meters.py, beside this file, as `_load_params` loads its sibling (which it needs loaded first)."""
    if "benchx_meters" in sys.modules:
        return sys.modules["benchx_meters"]
    spec = importlib.util.spec_from_file_location(
        "benchx_meters", os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchx_meters.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["benchx_meters"] = module
    spec.loader.exec_module(module)
    return module


meters_ = _load_meters()

# asv's benchmark types and their `type` labels; the first whose regex matches wins.
TYPES = (
    ("memory", re.compile("^(Mem[A-Z_].+)|(mem_.+)$")),
    ("peakmemory", re.compile("^(PeakMem[A-Z_].+)|(peakmem_.+)$")),
    ("time", re.compile("^(Time[A-Z_].+)|(time_.+)$")),
    ("timeraw", re.compile("^(Timeraw[A-Z_].+)|(timeraw_.+)$")),
    ("track", re.compile("^(Track[A-Z_].+)|(track_.+)$")),
)
# Clocks that do not run while a thread waits: with a meter that blocks, the wall time would leave the wait out.
NON_WALL_TIMERS = tuple(
    getattr(time, name)
    for name in ("process_time", "process_time_ns", "thread_time", "thread_time_ns")
    if hasattr(time, name)
)
# Declared attributes that bear on how a case is timed.
DECLARED = (
    "number",
    "repeat",
    "rounds",
    "processes",
    "sample_time",
    "warmup_time",
    "min_run_count",
    "timeout",
    "setup_scope",
)


class Skipped(Exception):
    """The case does not apply: `setup` raised NotImplementedError, or the combination is in `skip_params`."""


class _PackageImporter:
    """Finds the benchmark package only in its parent directory, as asv does,
    so a same-named package elsewhere on sys.path never shadows it."""

    def __init__(self, name, parent):
        self.name, self.parent = name, parent

    def find_spec(self, fullname, path, target=None):
        if fullname == self.name:
            return importlib.machinery.PathFinder().find_spec(fullname, [self.parent], target)
        return None


def use_package(benchmark_dir: str) -> str:
    """Make the benchmark directory importable as a package; its name."""
    benchmark_dir = os.path.abspath(benchmark_dir)
    name = os.path.basename(benchmark_dir)
    sys.meta_path.insert(0, _PackageImporter(name, os.path.dirname(benchmark_dir)))
    return name


def _first(sources, name, default=None):
    for source in sources:
        value = getattr(source, name, None)
        if value is not None:
            return value
    return default


def _all_ci(sources, name):
    """Every source's attribute named `name`, ignoring case, as asv finds setup and teardown."""
    found = []
    for source in sources:
        matches = [getattr(source, key) for key in dir(source) if key.lower() == name]
        if len(matches) > 1:
            raise ValueError(f"{getattr(source, '__name__', source)!r} has more than one {name}")
        if matches and matches[0] is not None:
            found.append(matches[0])
    return found


def _source(items) -> str:
    """asv's `code`: the benchmark's source, its setups' and its setup_cache's."""
    sources, previous = [], None
    for func in items:
        if hasattr(func, "pretty_source"):
            src = textwrap.dedent(func.pretty_source).lstrip()
        else:
            try:
                lines, _ = inspect.getsourcelines(func)
            except TypeError:
                continue
            if not lines:
                continue
            src = textwrap.dedent("\n".join(line.rstrip() for line in lines))
        class_name = None
        if inspect.ismethod(func) and "." in getattr(func, "__qualname__", ""):
            class_name = func.__qualname__.split(".")[-2]
        if class_name and previous != class_name:
            src = "class {}:\n    {}".format(class_name, src.replace("\n", "\n    "))
        elif class_name:
            src = "    " + src.replace("\n", "\n    ")
        sources.append(src)
        previous = class_name
    return "\n\n".join(sources).rstrip()


def _setup_cache_key(func):
    if func is None:
        return None
    module = inspect.getmodule(func)
    name = ".".join(module.__name__.split(".", 1)[1:]) or inspect.getsourcefile(func)
    return f"{name}:{inspect.getsourcelines(func)[1]}"


class Benchmark:
    """One benchmark as asv defines it: a function or a method of a fresh class instance."""

    def __init__(self, name, kind, func, sources, module, attr):
        self.name, self.type, self.func, self.module, self.attr = name, kind, func, module, attr
        self.sources = sources
        self.setups = _all_ci(sources, "setup")[::-1]
        self.teardowns = _all_ci(sources, "teardown")
        self.setup_cache = _first(sources, "setup_cache")
        self.setup_cache_key = _setup_cache_key(self.setup_cache)
        explicit = _first(sources, "version")
        code = _source([func] + self.setups + [self.setup_cache])
        self.version = str(explicit) if explicit is not None else hashlib.sha256(code.encode()).hexdigest()
        self.raw_params, self.param_names, self.params = params_.normalize(
            _first(sources, "params", []), _first(sources, "param_names", [])
        )
        self.skip_params = _first(sources, "skip_params", [])
        self.declared = {k: _first(sources, k) for k in DECLARED if _first(sources, k) is not None}
        self.timer = _first(sources, "timer", time.perf_counter)
        self.current, self.cache, self._has_cache = (), None, False

    def offered_meters(self):
        """What the benchmark declares as its meters (a method's, then its class's, then its module's `meters`), or
        None. A function of the parameters on a class must be a `staticmethod`: a plain one is bound to the instance."""
        return _first(self.sources, "meters")

    def _quantities(self):
        """What the meters can report, for the listing: {name: declaration}, or, for meters that are a function of
        the parameters, one such dict per combination of them. Read from the meters' classes, building none."""
        offer = self.offered_meters()
        if callable(offer) and not any(hasattr(offer, hook) for hook in params_.HOOKS):
            found = []
            for combination in itertools.product(*self.raw_params):  # one entry each: a text is the error of that one
                try:
                    found.append(meters_.offered_quantities(offer, combination))
                except Exception as error:  # only a case that is selected is refused for it
                    found.append(f"{type(error).__name__}: {error}")
            return found
        return meters_.offered_quantities(offer)

    def describe(self) -> dict:
        """What the adapter needs to plan and record a case, as JSON."""
        declared = {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in self.declared.items()
            if isinstance(v, (int, float, str, tuple, list))
        }
        try:
            offered = {"quantities": self._quantities()}
        except Exception as error:  # the lister refuses the benchmark if it is selected, and says why
            offered = {"meters_error": f"{type(error).__name__}: {error}"}
        return {
            **offered,
            "name": self.name,
            "type": self.type,
            "module": self.module,
            "attr": self.attr,
            "params": self.params,
            "param_names": self.param_names,
            "version": self.version,
            "setup_cache_key": self.setup_cache_key,
            "has_setup": bool(self.setups),
            "has_teardown": bool(self.teardowns),
            "declared": declared,
        }

    def select(self, index):
        if index is not None:
            self.current = params_.combination(self.raw_params, index)

    def set_cache(self, cache):
        self.cache, self._has_cache = cache, True

    def _args(self):
        return ((self.cache,) if self._has_cache else ()) + tuple(self.current)

    def setup(self):
        """Run the setups; Skipped when the case does not apply."""
        if tuple(self.current) in self.skip_params:
            raise Skipped("in skip_params")
        try:
            for setup in self.setups:
                setup(*self._args())
        except NotImplementedError as e:
            raise Skipped(repr(e)) from None

    def teardown(self):
        for teardown in self.teardowns:
            teardown(*self._args())

    def prepare_cache(self):
        """asv's setup_cache step: parameter-free setups, then setup_cache's value."""
        for setup in self.setups:
            if not inspect.ismethod(setup):
                try:
                    inspect.signature(setup).bind()
                except TypeError:
                    continue
                setup()
        return self.setup_cache()

    def time_func(self, keep_gc=False, per_call=False, meters=(), host=None):
        """pyperf's time_func(loops): seconds for `loops` calls, the collector off as
        under asv unless `keep_gc`. With setup hooks, `setup_scope` says how often they run, outside
        the timed region: "call" (the default, as asv_runner >= 0.3.0: asv#966,
        asv_runner#53) before every call, so every call sees freshly set-up state;
        "sample" (proposed in asv#1613) once per value, the calls of a value sharing it.
        `meters` and `host` are the loop's (`benchx_params.timed_loop`); what it reports is carried on the function
        returned, after every call, because pyperf's recorder reads it there."""
        if self.timer in NON_WALL_TIMERS and any(meters_._waits(m) for m in meters):
            raise TypeError(
                f"the timer {self.timer.__name__} does not run while the process waits, and a meter that waits "
                f"({', '.join(type(m).__name__ for m in meters if meters_._waits(m))}) needs a wall clock"
            )
        fresh = [True]  # the first value (or call) uses the setup the driver ran

        def refresh():
            if not fresh[0]:
                self.teardown()
                self.setup()
            fresh[0] = False

        if not self.setups or self.declared.get("setup_scope", "call") == "sample":
            timed = params_.timed_loop(
                self.func, self._args(), self.timer, keep_gc, meters=meters, host=host, per_call=per_call
            )

            def run(loops):
                if self.setups:
                    refresh()
                total = timed(loops)
                params_.carry(run, timed)
                return total

            params_.carry(run, timed)
            return run

        # Setup before every call: every call is a batch of one, whatever the order's `meter_granularity`.
        return params_.timed_loop(
            self.func, self._args(), self.timer, keep_gc, meters=meters, host=host, per_call=True, before=refresh
        )


def _benchmark(attr_name, module, klass, func, left_out=None):
    if getattr(func, "skip_benchmark", False):
        if left_out is not None:  # a benchmark the suite switched off: the parent can say so
            left_out.append(f"{module.__name__}.{klass.__name__ + '.' if klass else ''}{attr_name}")
        return None
    name = getattr(func, "benchmark_name", None)
    search = name.split(".")[-1] if name else attr_name
    kind = next((k for k, regex in TYPES if regex.match(search)), None)
    if kind is None:
        return None
    parts = module.__name__.split(".", 1)[1:]
    if klass is None:
        return Benchmark(
            name or ".".join(parts + [func.__name__]), kind, func, [func, module], module.__name__, [attr_name]
        )
    instance = klass()
    bound = getattr(instance, attr_name)
    return Benchmark(
        name or ".".join(parts + [klass.__name__, attr_name]),
        kind,
        bound,
        [bound, instance, module],
        module.__name__,
        [klass.__name__, attr_name],
    )


def _modules(name, failed):
    try:
        module = importlib.import_module(name)
    except BaseException as e:
        failed.append({"module": name, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
        return
    yield module
    for _, sub, _ in pkgutil.iter_modules(getattr(module, "__path__", None) or [], name + "."):
        yield from _modules(sub, failed)


def discover(benchmark_dir: str):
    """(benchmarks, failed imports, names left out by `skip_benchmark`), in asv's order."""
    package = use_package(benchmark_dir)
    failed, found, left_out = [], [], []
    for module in _modules(package, failed):
        for attr_name, value in list(module.__dict__.items()):
            if attr_name.startswith("_"):
                continue
            if inspect.isclass(value) and not inspect.isabstract(value):
                for name, member in inspect.getmembers(value):
                    if inspect.isfunction(member) or inspect.ismethod(member):
                        benchmark = _benchmark(name, module, value, member, left_out)
                        if benchmark is not None:
                            found.append(benchmark)
            elif inspect.isfunction(value):
                benchmark = _benchmark(attr_name, module, None, value, left_out)
                if benchmark is not None:
                    found.append(benchmark)
    return found, failed, left_out


def load(benchmark_dir: str, module: str, attr: list, index=None) -> Benchmark:
    """One benchmark by where discovery found it, without importing the rest of the suite."""
    use_package(benchmark_dir)
    mod = importlib.import_module(module)
    if len(attr) == 1:
        benchmark = _benchmark(attr[0], mod, None, getattr(mod, attr[0]))
    else:
        klass = getattr(mod, attr[0])
        benchmark = _benchmark(attr[1], mod, klass, getattr(klass, attr[1]))
    benchmark.select(index)
    return benchmark


def main(argv):
    """`list BENCHMARK_DIR`: the suite as JSON on the last line of stdout."""
    command, benchmark_dir = argv[:2]
    if command != "list":
        raise SystemExit(f"unknown command {command!r}")
    found, failed, left_out = discover(benchmark_dir)
    print(json.dumps({"benchmarks": [b.describe() for b in found], "failed": failed, "left_out": left_out}))


if __name__ == "__main__":
    main(sys.argv[1:])
