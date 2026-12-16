"""Meters: where the quantities beyond wall-time come from (GPU_SYNC_DESIGN.md).

Standalone, like `benchx_params.py`, which it loads (the standard library only; torch, cupy and jax are imported
inside the meters' methods, never here): the adapters copy it beside the scripts that run in the benchmark's
interpreter, which load it by its path under the module name `benchx_meters`.

A meter is an object with up to four methods the timing loop calls (`benchx_params.timed_loop`) and a `quantities`
dict that says what it reports. `select` picks the meters a request needs from what a benchmark declares; the
`benchx:` names of the meters benchx defines are `REGISTRY`; `record` keeps what a worker's batches reported."""

import atexit
import json
import os
from pathlib import Path

try:
    import benchx_params as params  # loaded by path beside this file, under this name
except ImportError:
    from . import benchx_params as params  # in-process, as the package

PREFIX = "benchx:"
GPU_TIME = {"gpu-time": {"unit": "s", "direction": "lower-is-better", "aggregate": "sum"}}
# The names whose unit and aggregate a result may rely on: a meter declaring one with another unit or aggregate is
# refused (`select`). `wall-time` is the loop's own and no meter may declare it.
BUILT_IN = {
    "cpu-time": {"unit": "s", "direction": "lower-is-better", "aggregate": "sum"},
    **GPU_TIME,
    "peak-rss": {"unit": "By", "direction": "lower-is-better", "aggregate": "max"},
    "gpu-peak-memory": {"unit": "By", "direction": "lower-is-better", "aggregate": "max"},
}


def _always(meter) -> bool:
    """Whether the meter is kept whatever is asked: it waits (wall-time needs that), or it reports nothing."""
    return callable(getattr(meter, "wait", None)) or not getattr(meter, "quantities", {})


def _check_order(meters):
    """A device clock (`clock = True`: events, whose `stop` records where the work ends) needs a meter that waits
    somewhere in the list, itself if it has a `wait` (else wall-time is the launches only), and goes after every meter
    that has a `begin` or a `stop`: one after it starts inside its bracket, or stops inside it (the `stop`s run in
    reverse order). A meter that only reads or waits may follow: where a `wait` stands does not matter, every `stop`
    runs before any `wait`."""
    clocks = [i for i, m in enumerate(meters) if getattr(m, "clock", False)]
    if not clocks:
        return
    if not any(callable(getattr(m, "wait", None)) for m in meters):
        raise TypeError("a device clock needs a meter that waits in the list, else wall-time is the launches only")
    after = [m for m in meters[clocks[0] + 1 :] if not getattr(m, "clock", False)]
    if any(callable(getattr(m, "begin", None)) or callable(getattr(m, "stop", None)) for m in after):
        raise TypeError(
            "list the device clock after every meter that has a begin or a stop: one after it starts or "
            "stops inside its bracket"
        )


def _make(cls):
    """An instance of a registry class: its `make()` when it has one (None where its device or library is absent),
    else the class called with no arguments."""
    make = getattr(cls, "make", None)
    return make() if make else cls()


def _items(declared, registry, args):
    """What a benchmark declares, as a list of (meter or registry class, whether it is a registry class)."""
    if declared is None:
        declared = []
    elif callable(declared) and not any(hasattr(declared, hook) for hook in params.HOOKS):
        declared = declared(*args)
        if declared is None:  # a function of the parameters that has nothing for this variant
            declared = []
    if not isinstance(declared, (list, tuple)):
        declared = [declared]
    items = []
    for item in declared:
        if isinstance(item, str):
            if item not in registry:
                raise TypeError(
                    f"unknown meter {item!r}: benchx's are {sorted(registry)}; any other meter is an object"
                )
            items.append((registry[item], True))
        elif isinstance(item, dict):
            items += [(meter, False) for meter in from_results(item)]
        else:
            params.check_meter(item)  # a number or a misspelt meter is refused at listing, not in every worker
            items.append((item, False))
    return items


def _check_known(name, declaration, known):
    """A built-in name with another unit, direction or aggregate than the adapter's is refused."""
    for key in ("unit", "direction", "aggregate"):
        if known and name in known and declaration[key] != {"aggregate": "last", **known[name]}[key]:
            raise TypeError(f"{name!r}: {key} {declaration[key]!r}, the adapter's is {known[name][key]!r}")


def offered_quantities(declared, args=(), registry=None, known=BUILT_IN):
    """What the meters a benchmark declares can report, {name: declaration}, read from their `quantities` without
    building any: the listing runs the benchmark's declaration and nothing else of it. A quantity is reported by one meter
    of a benchmark, and a built-in one (`known`) has the unit, direction and aggregate the adapter gives it, as
    `select` checks."""
    found = {}
    for meter, _ in _items(declared, REGISTRY if registry is None else registry, args):
        for name, declaration in params._declared(meter).items():
            if name in params.RESERVED or name in params.RUNNER_NAMES:
                raise TypeError(f"{name!r} is a name benchx uses itself: no meter reports it")
            _check_known(name, declaration, known)
            if name in found:  # what is offered is what runs: two meters for one quantity would fail every worker
                raise TypeError(f"{name!r} is reported by two meters of one benchmark")
            found[name] = declaration
    return found


def select(declared, want, registry=None, args=(), host="cpu-time", known=None):
    """The meters to run for the quantities asked for besides wall-time (`want`, a set of names).

    `declared` is what the benchmark names: a list of items, or a function of the case's arguments (`args`) that
    returns the list. An item is the name of one specific meter that benchx defines (`"benchx:torch-gpu"`: a key of
    `registry`, {name: class}, `REGISTRY` by default; the class carries `quantities` as a class attribute, so a meter
    that is not kept is never built), a dict of functions of the result ({name: function}), or a meter instance. Any
    other string is refused. A meter that reports something nobody asked for is dropped; one that waits or reports
    nothing stays, because wall-time needs it. A wanted quantity nobody declared is looked up among the registry's
    classes that say `auto = True` (`peak-rss`); those go first, outside the device clocks, which go last (a meter
    inside the events' bracket would add its `begin` to the device time). A registry class whose `make()` gives None
    (the device is not here) is dropped, and its quantity is then provided by nobody. `host` is the loop's own
    quantity name. `known` is the adapter's table of built-in names ({name: declaration}): a meter that declares one
    of them with another unit or aggregate is refused, so that a number in milliseconds is never labelled seconds."""
    if registry is None:
        registry = REGISTRY
    items = _items(declared, registry, args)
    kept = [(m, reg) for m, reg in items if _always(m) or set(m.quantities) & want]
    provided = {name for m, _ in kept for name in getattr(m, "quantities", {})}
    auto = []
    for name in sorted(want - provided - {host}):
        for cls in registry.values():
            if getattr(cls, "auto", False) and name in cls.quantities and all(cls is not c for c, _ in kept + auto):
                auto.append((cls, True))
    _check_order([m for m, _ in auto + kept])
    chosen = []
    for meter, from_registry in auto + kept:
        for name, declaration in params._declared(meter).items():
            _check_known(name, declaration, known)
        instance = _make(meter) if from_registry else meter
        if instance is not None:
            chosen.append(instance)
    return chosen


class FromResult:
    """One quantity taken from what the last call returned, e.g. `FromResult("nfev", lambda res: res.nfev)`.
    Reported as it is: the last call's number, not divided by the number of calls."""

    benchx_name = PREFIX + "result-function"

    def __init__(self, name, func, unit="1", direction="lower-is-better"):
        if not callable(func):
            raise TypeError(f"{name!r}: give a function of the result, or (function, unit); got {func!r}")
        self.name, self.func = name, func
        self.quantities = {name: {"unit": unit, "direction": direction, "aggregate": "last"}}
        self.version = params.source_version(func)  # a change to the function is visible in the result

    def read(self, state, value):
        return {self.name: self.func(value)}


def from_results(measures) -> list:
    """`measures` as a benchmark declares it, {name: function of the result} or {name: (function, unit)}: one meter per
    name, so one nobody asked for is dropped, not computed."""
    return [FromResult(name, *(spec if isinstance(spec, tuple) else (spec,))) for name, spec in measures.items()]


# --- the meters benchx defines


class PeakRss:
    """Peak resident memory of the process during a batch, in bytes, from the kernel's high-water mark: reset before
    the batch (outside the clock), read after it (outside the clock). Linux; `make()` is None where the mark cannot
    be reset."""

    benchx_name = PREFIX + "peak-rss"
    quantities = {"peak-rss": {"unit": "By", "direction": "lower-is-better", "aggregate": "max"}}
    protocol = {"probe": "VmHWM, reset by /proc/self/clear_refs"}
    auto = True  # added when peak-rss is asked for and nobody declared a meter for it

    @classmethod
    def make(cls):
        try:
            cls().begin()
            cls().read(None, None)
        except OSError:
            return None
        return cls()

    def begin(self):
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")

    def read(self, state, value):
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM"):
                    return {"peak-rss": int(line.split()[1]) * 1024}
        raise OSError("no VmHWM")


class _DeviceWait:
    """Blocks until the device is done: `begin` finishes earlier work so that it is not counted, `wait` finishes this
    batch's. A library's meter says how in `_available`, `_sync`, and for the events `_new_event`, `_elapsed_s`."""

    quantities = {}
    protocol = {"synchronization": "device"}

    @classmethod
    def make(cls):
        return cls() if cls._available() else None

    def begin(self):
        self._sync()

    def wait(self, state, value):
        self._sync()


class _DeviceGpu(_DeviceWait):
    """One meter for the device's time: `begin` drains earlier work and queues the start event, `stop` queues the end
    event behind the batch's work without blocking, `wait` blocks, `read` reads the stamps."""

    quantities = GPU_TIME
    clock = True

    def begin(self):
        self._sync()
        start = self._new_event()
        start.record()
        return [start]

    def stop(self, state, value):
        end = self._new_event()
        end.record()
        state.append(end)

    def read(self, state, value):
        start, end = state
        return {"gpu-time": self._elapsed_s(start, end)}


def _torch_available():
    try:
        import torch
    except ImportError:
        return False
    accelerator = getattr(torch, "accelerator", None)
    try:
        if accelerator is not None and accelerator.is_available():
            return True
    except Exception:
        pass
    return torch.cuda.is_available()


def _torch_sync():
    import torch

    accelerator = getattr(torch, "accelerator", None)
    if accelerator is not None and accelerator.is_available():
        accelerator.synchronize()
    else:
        torch.cuda.synchronize()


def _torch_event():
    import torch

    if hasattr(torch, "Event"):
        try:
            return torch.Event(enable_timing=True)
        except Exception:
            pass
    return torch.cuda.Event(enable_timing=True)


class TorchWait(_DeviceWait):
    benchx_name = PREFIX + "torch-wait"
    _available = staticmethod(_torch_available)
    _sync = staticmethod(_torch_sync)


class TorchGpu(_DeviceGpu):
    benchx_name = PREFIX + "torch-gpu"
    protocol = {"synchronization": "device", "timer": "torch-events"}
    _available = staticmethod(_torch_available)
    _sync = staticmethod(_torch_sync)
    _new_event = staticmethod(_torch_event)
    _elapsed_s = staticmethod(lambda start, end: start.elapsed_time(end) * 1e-3)  # ms to s


class TorchPeakMemory:
    """The allocator's peak, in bytes, over the batch: reset in `begin`, read after the clock. CUDA only."""

    benchx_name = PREFIX + "torch-peak-memory"
    quantities = {"gpu-peak-memory": {"unit": "By", "direction": "lower-is-better", "aggregate": "max"}}

    @classmethod
    def make(cls):
        try:
            import torch
        except ImportError:
            return None
        return cls() if torch.cuda.is_available() else None

    def begin(self):
        import torch

        torch.cuda.reset_peak_memory_stats()

    def read(self, state, value):
        import torch

        return {"gpu-peak-memory": torch.cuda.max_memory_allocated()}


def _cupy_available():
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _cupy_sync():
    import cupy

    cupy.cuda.get_current_stream().synchronize()


def _cupy_event():
    import cupy

    return cupy.cuda.Event()


def _cupy_elapsed_s(start, end):
    import cupy

    return cupy.cuda.get_elapsed_time(start, end) * 1e-3  # ms to s


class CupyWait(_DeviceWait):
    benchx_name = PREFIX + "cupy-wait"
    _available = staticmethod(_cupy_available)
    _sync = staticmethod(_cupy_sync)


class CupyGpu(_DeviceGpu):
    benchx_name = PREFIX + "cupy-gpu"
    protocol = {"synchronization": "device", "timer": "cupy-events"}
    _available = staticmethod(_cupy_available)
    _sync = staticmethod(_cupy_sync)
    _new_event = staticmethod(_cupy_event)
    _elapsed_s = staticmethod(_cupy_elapsed_s)


class JaxWait:
    """Blocks on the value the last call returned (JAX has no device clock, so no events). A function that returns
    nothing is refused: the meter would block on nothing and the wall time would be the dispatch only."""

    benchx_name = PREFIX + "jax-wait"
    quantities = {}
    protocol = {"synchronization": "device"}

    @classmethod
    def make(cls):
        try:
            import jax  # noqa: F401
        except ImportError:
            return None
        return cls()

    def wait(self, state, value):
        if value is None:
            raise RuntimeError(
                f"{self.benchx_name}: the function returned None; return the result so it can be waited on"
            )
        import jax

        jax.block_until_ready(value)


REGISTRY = {cls.benchx_name: cls for cls in (TorchGpu, TorchWait, TorchPeakMemory, CupyGpu, CupyWait, JaxWait, PeakRss)}


# --- the worker's side


def worker_meters(offered, want, args=()):
    """What a worker measures: (meters, host, extra). `offered` is what the benchmark declares as its meters, `want`
    the quantities the order asks for, `args` the case's parameter values. `extra` is what is asked beyond `wall-time`,
    `host` is "cpu-time" when that is asked, and the meters are those `select` keeps for them."""
    extra = set(want) - {"wall-time"}
    host = "cpu-time" if "cpu-time" in extra else None
    return select(offered, extra, args=args, host=host, known=BUILT_IN), host, extra


def instrumented(runner, run, extra, host, directory):
    """`run`, the loop a worker gives pyperf's `bench_time_func`, made to say what it measures: with meters, or the host
    time, `runner.metadata["benchx_meters"]` describes them before any batch runs (pyperf keeps it with the run
    whatever happens at exit). With a quantity beyond `wall-time` asked as well, each batch's numbers are kept and
    written to `directory/<pid>.json` when the process ends, and `runner.metadata["benchx_worker"]` is that pid. With
    nothing to measure no file is written, and the quantity is one nobody provides."""
    if getattr(run, "meters", None) or host:
        runner.metadata["benchx_meters"] = json.dumps(description(run), sort_keys=True)
        if extra:
            runner.metadata["benchx_worker"] = str(os.getpid())
            run = record(run, directory)
    return run


def worker_loop(runner, func, args=(), *, offered=None, want=(), keep_gc=False, per_call=False, directory=None):
    """The timing function a driver gives pyperf's `bench_time_func` for `func(*args)`. The manager process only starts
    workers and never calls the function, so there, and when nothing beyond `wall-time` is asked and nothing is
    declared, the loop is `timed_loop` with no meters: the plain one."""
    if not runner.args.worker:
        return params.timed_loop(func, args, keep_gc=keep_gc, per_call=per_call)
    chosen, host, extra = worker_meters(offered, want, args)
    run = params.timed_loop(func, args, keep_gc=keep_gc, per_call=per_call, meters=chosen, host=host)
    return instrumented(runner, run, extra, host, directory)


# --- what a result and a worker say about the meters


def describe(meter) -> dict:
    """What a result must say about a meter, so that a series measured with one is not the series without: the meter's
    `benchx:` name for the ones benchx defines (the same wherever the module was loaded from), else its class, its
    `protocol` dict, and its `version`: the one it declares, else, for a meter that is not benchx's, a hash of its
    class's source, so that a change to it is visible."""
    kind = type(meter)
    name = getattr(meter, "benchx_name", None)
    version = getattr(meter, "version", None)
    if version is None and name is None:
        version = params.source_version(kind)
    return {
        "class": name or f"{kind.__module__}.{kind.__qualname__}",
        **getattr(meter, "protocol", {}),
        **({} if version is None else {"version": str(version)}),
    }


def _waits(meter) -> bool:
    """Whether a meter changes what wall-time means: it blocks until the work is done (a `wait`), or it reports
    nothing, which is what a meter that only waits is."""
    return callable(getattr(meter, "wait", None)) or not getattr(meter, "quantities", {})


def description(run) -> dict:
    """The meters, which of them wait (by position: they are what a series of wall times depends on), which meter
    reports each quantity, and the declaration of each quantity: what the driver puts in the worker's metadata,
    before any batch runs, so that pyperf keeps it with the run whatever happens at exit. `cpu-time`, the loop's own,
    has no meter."""
    return {
        "meters": [describe(m) for m in run.meters],
        "waiting": [i for i, m in enumerate(run.meters) if _waits(m)],
        "reported_by": {name: i for i, m in enumerate(run.meters) for name in getattr(m, "quantities", {})},
        "quantities": run.units,
    }


class _Recorded:
    """`run`, the timing function, that also keeps each batch's parts. What the last call returned is read from `run` when
    asked (`last`), not copied at every batch: a copy would keep a large result alive through the next batch, which
    `peak-rss` would count."""

    def __init__(self, run, directory):
        self.run, self.directory, self.rows = run, directory, []

    def __call__(self, loops):
        wall = self.run(loops)
        self.rows.append({"loops": loops, "wall": wall, "parts": self.run.parts, "errors": self.run.errors})
        return wall

    @property
    def last(self):
        return getattr(self.run, "last", None)

    def flush(self):
        Path(self.directory, f"{os.getpid()}.json").write_text(json.dumps({"rows": self.rows}))


def record(run, directory):
    """Keep what each batch returned and its parts, and write them when the process ends, so that no file is touched
    while a value is measured. One file per process, named by its pid: one row per call of `run`. The writer is
    `recorded.flush`, which `atexit` calls."""
    recorded = _Recorded(run, directory)
    atexit.register(recorded.flush)
    return recorded
