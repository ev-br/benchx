"""ASV's benchmark language, read and run without asv (harness-adapter.md §6.7).

Standalone: the standard library only, so the adapter copies this file beside
each case's driver and the benchmark's interpreter imports it from there. It
loads `benchx_timing.py` and, through it, `benchx_params.py` from its own
directory, so those files are copied with it.

This is the part of asv that finds the benchmarks in a benchmark directory and
names them: which functions and methods are benchmarks and of which type, how
attributes resolve (the function, then the class instance, then the module),
`params` and `param_names`, and the benchmark's name as asv reports it. It
follows asv_runner 0.3 (discovery.py, benchmarks/_base.py, benchmarks/time.py)
so that names, parameter strings and versions agree with what asv itself
reports. The hooks (`setup`, `teardown`, `setup_cache`, `skip_params`), the
`version` hash and the timing itself are `benchx_timing`'s, which the pyperf
adapter's functions are timed by too; the driver hands `time_func` to pyperf.
"""

import importlib
import importlib.machinery
import importlib.util
import inspect
import json
import os
import pkgutil
import re
import sys
import traceback


def _load_timing():
    """benchx_timing.py, beside this file: by its path and under its own module name, as it loads
    benchx_params.py, so that nothing on sys.path can stand in for either."""
    if "benchx_timing" in sys.modules:
        return sys.modules["benchx_timing"]
    spec = importlib.util.spec_from_file_location(
        "benchx_timing", os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchx_timing.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["benchx_timing"] = module
    spec.loader.exec_module(module)
    return module


timing = _load_timing()
params_ = timing.params_
Skipped = timing.Skipped  # the driver catches it as `rt.Skipped`

# asv's benchmark types and their `type` labels; the first whose regex matches wins.
TYPES = (
    ("memory", re.compile("^(Mem[A-Z_].+)|(mem_.+)$")),
    ("peakmemory", re.compile("^(PeakMem[A-Z_].+)|(peakmem_.+)$")),
    ("time", re.compile("^(Time[A-Z_].+)|(time_.+)$")),
    ("timeraw", re.compile("^(Timeraw[A-Z_].+)|(timeraw_.+)$")),
    ("track", re.compile("^(Track[A-Z_].+)|(track_.+)$")),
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
    "gc_enabled",
)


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


class Benchmark(timing.Timed):
    """One benchmark as asv defines it: a function or a method of a fresh class instance."""

    def __init__(self, name, kind, func, sources, module, attr):
        super().__init__(func, sources)
        self.name, self.type, self.module, self.attr = name, kind, module, attr
        self.raw_params, self.param_names, self.params = params_.normalize(
            timing.first(sources, "params", []), timing.first(sources, "param_names", [])
        )
        self.declared = {k: timing.first(sources, k) for k in DECLARED if timing.first(sources, k) is not None}

    def describe(self) -> dict:
        """What the adapter needs to plan and record a case, as JSON."""
        declared = {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in self.declared.items()
            if isinstance(v, (int, float, str, tuple, list))
        }
        return {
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
            "timing": self.timing(),
        }

    def select(self, index):
        if index is not None:
            self.current = params_.combination(self.raw_params, index)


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


def load(benchmark_dir: str, module: str, attr: list, index=None, gc_enabled=False) -> Benchmark:
    """One benchmark by where discovery found it, without importing the rest of the suite, with the
    order's collector policy for a benchmark that declares none."""
    use_package(benchmark_dir)
    mod = importlib.import_module(module)
    if len(attr) == 1:
        benchmark = _benchmark(attr[0], mod, None, getattr(mod, attr[0]))
    else:
        klass = getattr(mod, attr[0])
        benchmark = _benchmark(attr[1], mod, klass, getattr(klass, attr[1]))
    benchmark.select(index)
    benchmark.default_gc(gc_enabled)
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
