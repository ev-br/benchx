"""How a benchmark callable is timed: one rule for the pyperf and asv adapters (harness-adapter.md §6.7, §6.8).

Standalone: the standard library only, so the adapters copy this file beside each case's driver, with
`benchx_params.py`, which it loads from its own directory. The benchmark's interpreter loads it by its
path under the module name `benchx_timing`, so a benchmark's own `timing` module cannot stand in for it.

A benchmark is a callable and the objects its attributes are looked up on, most specific first: the
function (or bound method), then its class instance, then its module, as asv looks them up. From them
come its hooks, `setup` and `teardown` (in any case, as asv finds them), `setup_cache` and
`skip_params`, its `version`, and how it is timed:

- `timer`: the clock, `time.perf_counter` unless the benchmark names another;
- `setup_scope`: how often the setup hooks run, always outside the timed region. "call" (the asv
  adapter's default; asv_runner >= 0.3.0: asv#966, asv_runner#53): before every call, so every call
  sees freshly set-up state, but each call is timed alone and pyperf cannot batch calls. "sample" (the
  pyperf adapter's default; proposed in asv#1613): once per value, the calls of a value sharing it, so
  the benchmark must leave the state as it found it;
- `gc_enabled`: whether the collector may run while calls are timed. Undeclared, the order's
  `precision.gc` applies ("disabled" unless set, as asv and `timeit` time); enabled leaves it as found.

`Timed.time_func` is what the driver hands to pyperf's `Runner.bench_time_func`. pyperf calls it with
a loop count and records the seconds it returns, so this is the one place the clock is read.
"""

import gc
import hashlib
import importlib.util
import inspect
import os
import sys
import textwrap
import time

SETUP_SCOPES = ("call", "sample")
HOOKS = ("setup", "teardown", "setup_cache")  # attributes that are hooks, never benchmarks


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


class Skipped(Exception):
    """The case does not apply: `setup` raised NotImplementedError, or the combination is in `skip_params`."""


def first(sources, name, default=None):
    """The first source's attribute `name` that is not None."""
    for source in sources:
        value = getattr(source, name, None)
        if value is not None:
            return value
    return default


def all_ci(sources, name):
    """Every source's attribute named `name`, ignoring case, as asv finds setup and teardown."""
    found = []
    for source in sources:
        matches = [getattr(source, key) for key in dir(source) if key.lower() == name]
        if len(matches) > 1:
            raise ValueError(f"{getattr(source, '__name__', source)!r} has more than one {name}")
        if matches and matches[0] is not None:
            found.append(matches[0])
    return found


def source_code(items) -> str:
    """asv's `code`: the benchmark's source, its setups' and its setup_cache's. Items whose source
    cannot be read (None, a built-in, code made by `exec`) are left out."""
    sources, previous = [], None
    for func in items:
        if hasattr(func, "pretty_source"):
            src = textwrap.dedent(func.pretty_source).lstrip()
        else:
            try:
                lines, _ = inspect.getsourcelines(func)
            except (OSError, TypeError):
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


def _readable(func) -> bool:
    if hasattr(func, "pretty_source"):
        return True
    try:
        return bool(inspect.getsourcelines(func)[0])
    except (OSError, TypeError):
        return False


def setup_cache_key(func):
    """asv's key for a setup_cache: where it is defined, so benchmarks that share one share its value."""
    if func is None:
        return None
    module = inspect.getmodule(func)
    name = ".".join(module.__name__.split(".", 1)[1:]) or inspect.getsourcefile(func)
    return f"{name}:{inspect.getsourcelines(func)[1]}"


class Timed:
    """A benchmark callable with its hooks, timed as this module's docstring says. `sources` are the
    objects its attributes are looked up on, most specific first; `current` is the combination of
    parameter values it is called with (set by `select` in the adapters' loaders)."""

    def __init__(self, func, sources, version_sources=None, default_scope="call"):
        self.func, self.sources = func, sources
        self.setups = all_ci(sources, "setup")[::-1]
        self.teardowns = all_ci(sources, "teardown")
        self.setup_cache = first(sources, "setup_cache")
        self.setup_cache_key = setup_cache_key(self.setup_cache)
        self.skip_params = first(sources, "skip_params", [])
        self.timer = first(sources, "timer", time.perf_counter)
        self.setup_scope = first(sources, "setup_scope", default_scope)
        self.gc_declared = first(sources, "gc_enabled")  # None: the order's default applies (`default_gc`)
        self.gc_enabled = self.gc_declared if self.gc_declared is not None else False
        explicit = first(version_sources or sources, "version")
        if explicit is not None:
            self.version = str(explicit)
        elif _readable(func):
            self.version = hashlib.sha256(source_code([func] + self.setups + [self.setup_cache]).encode()).hexdigest()
        else:
            self.version = None
        self.current, self.cache, self._has_cache = (), None, False

    def problem(self):
        """Why this benchmark cannot be timed as declared, or None."""
        if self.setup_scope not in SETUP_SCOPES:
            return f"setup_scope must be one of {', '.join(map(repr, SETUP_SCOPES))}, not {self.setup_scope!r}"
        if self.gc_declared is not None and not isinstance(self.gc_declared, bool):
            return f"gc_enabled must be True or False, not {self.gc_declared!r}"
        if not callable(self.timer):
            return f"timer must be a clock to call, not {self.timer!r}"
        return None

    def default_gc(self, enabled: bool):
        """The order's collector policy, for a benchmark that declares none."""
        if self.gc_declared is None:
            self.gc_enabled = bool(enabled)

    def timing(self) -> dict:
        """How it is timed, as JSON: what the adapters plan with and record in each case's protocol.
        `gc` is the benchmark's own policy, None when it declares none and the order's applies."""
        return {
            "timer": getattr(self.timer, "__name__", None) or repr(self.timer),
            "gc": None if self.gc_declared is None else ("enabled" if self.gc_declared is True else "disabled"),
            "setup_scope": self.setup_scope if self.setups else None,
            "has_setup": bool(self.setups),
            "has_teardown": bool(self.teardowns),
            "setup_cache_key": self.setup_cache_key,
            "problem": self.problem(),
        }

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

    def time_func(self):
        """pyperf's time_func(loops): seconds for `loops` calls. The collector is off while they are
        timed unless `gc_enabled`; with setup hooks, `setup_scope` says how often they run, outside the
        timed region."""
        func, args, timer, keep_gc = self.func, self._args(), self.timer, self.gc_enabled is True
        fresh = [True]  # the first value (or call) uses the setup the driver ran

        def collector_off():
            enabled = gc.isenabled()
            if not keep_gc:
                gc.disable()
            return enabled

        if not self.setups or self.setup_scope == "sample":

            def run(loops):
                if self.setups and not fresh[0]:
                    self.teardown()
                    self.setup()
                fresh[0] = False
                enabled = collector_off()
                try:
                    start = timer()
                    for _ in range(loops):
                        func(*args)
                    return timer() - start
                finally:
                    if enabled:
                        gc.enable()

            return run

        def run_isolated(loops):
            enabled = collector_off()
            total = 0.0
            try:
                for _ in range(loops):
                    if not fresh[0]:
                        self.teardown()
                        self.setup()
                    fresh[0] = False
                    start = timer()
                    func(*args)
                    total += timer() - start
            finally:
                if enabled:
                    gc.enable()
            return total

        return run_isolated


def load_suite(module_path, paths=()):
    """A pyperf adapter suite: one module, loaded by its path as `benchx_suite`, with `paths` put first on
    `sys.path` (the module's directory and the target, so it imports what the target holds)."""
    sys.path[:0] = [p for p in paths if p]
    if "benchx_suite" in sys.modules:
        return sys.modules["benchx_suite"]
    spec = importlib.util.spec_from_file_location("benchx_suite", module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["benchx_suite"] = module
    spec.loader.exec_module(module)
    return module


def function(module, name, index=None) -> Timed:
    """One benchmark function of a suite module, as the pyperf adapter has it. Its parameters are its own
    `params` and its `version` (never the module's: a `version` imported into the suite is not one); its
    hooks and timing attributes are looked up on it, then on the module. Its `setup_scope` is "sample"
    unless it declares one."""
    func = getattr(module, name)
    bench = Timed(func, [func, module], version_sources=[func], default_scope="sample")
    if index is not None:
        values, _, _ = params_.normalize(getattr(func, "params", []), getattr(func, "param_names", []))
        bench.current = params_.combination(values, index)
    return bench


def load_function(module_path, paths, name, index=None, gc_enabled=False) -> Timed:
    """The driver's entry point for the pyperf adapter: `function` of the suite at `module_path`, with the
    order's collector policy for a function that declares none."""
    bench = function(load_suite(module_path, paths), name, index)
    bench.default_gc(gc_enabled)
    return bench
