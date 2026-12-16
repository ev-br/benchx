"""benchx_meters: which meters run for what is asked, the meters benchx defines, what a worker keeps.

The device is the fake one of fake_device.py; the real meters (torch's, cupy's, JAX's) run against stand-ins for
those libraries, so what they call, in which order, and the unit of what they return are tested without a GPU."""

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from benchx.adapters import benchx_meters as meters
from benchx.adapters import benchx_params as params
from fake_device import FakeDevice, registry

UNIT = {"unit": "1"}


@pytest.fixture
def dev():
    device = FakeDevice()
    yield device
    device.close()


def names(chosen):
    return [type(m).__name__ for m in chosen]


# --- select: what is built and what runs, for what is asked


@pytest.fixture
def declared():
    called = []
    return called, ["benchx:fake-wait", "benchx:fake-events", {
        "nfev": lambda r: called.append("nfev") or r["nfev"],
        "residual": lambda r: called.append("residual") or 0.0,
    }]  # fmt: skip


@pytest.mark.parametrize(
    "want, kept",
    [
        (set(), ["Wait"]),  # nothing asked: only what wall-time needs, a waiter
        ({"nfev"}, ["Wait", "FromResult"]),
        ({"gpu-time"}, ["Wait", "EventsOnly"]),
        ({"host-time"}, ["Wait"]),  # the loop's own quantity needs no meter
        ({"gpu-time", "nfev", "residual"}, ["Wait", "EventsOnly", "FromResult", "FromResult"]),
    ],
)
def test_select_keeps_a_waiter_and_the_meters_of_the_quantities_asked_for_and_builds_nothing_else(
    dev, declared, want, kept
):
    called, items = declared
    built = []
    chosen = meters.select(items, want, registry(dev, built))
    assert names(chosen) == kept
    expected = ["benchx:fake-wait"] + (["benchx:fake-events"] if "gpu-time" in want else [])
    assert built == expected  # a meter that was not kept was not built
    run = params.timed_loop(lambda: {"nfev": 1}, meters=chosen, host="host-time" if "host-time" in want else None)
    run(2)
    assert sorted(called) == sorted(want & {"nfev", "residual"})  # a function nobody asked for is never called


def test_a_benchmark_can_report_cpu_time_separately_from_the_loops_host_time():
    cpu = meters.FromResult("cpu-time", lambda result: result, unit="s")
    assert set(meters.offered_quantities([cpu])) == {"cpu-time"}
    chosen, host, _ = meters.worker_meters([cpu], {"host-time", "cpu-time"})
    ticks = iter([1.0, 4.0])
    run = params.timed_loop(lambda: 0.5, meters=chosen, host=host, timer=lambda: next(ticks))
    run(1)
    assert run.parts == {"host-time": 3.0, "cpu-time": 0.5}


def test_a_meter_with_a_wait_is_kept_whatever_is_asked_and_one_without_goes_with_its_quantities():
    class Combined:  # waits and reports
        quantities = {"gpu-time": {"unit": "s", "aggregate": "sum"}}

        def wait(self, state, value):
            pass

        def read(self, state, value):
            return {"gpu-time": 1.0}

    class Reads:  # reports only
        quantities = {"gpu-time": {"unit": "s", "aggregate": "sum"}}

        def stop(self, state, value):
            pass

        def read(self, state, value):
            return {"gpu-time": 1.0}

    a, b = Combined(), Reads()
    assert meters.select([a], set(), {}) == [a]
    assert meters.select([b], set(), {}) == []
    assert meters.select([b], {"gpu-time"}, {}) == [b]


@pytest.mark.parametrize("bad", ["torch", "benchx-torch-gpu", "benchx:torhc-gpu", "benchx:torch"])
def test_a_name_that_is_not_one_specific_benchx_meter_is_refused_with_the_known_names(dev, bad):
    with pytest.raises(TypeError, match="benchx:fake-events") as info:
        meters.select([bad], set(), registry(dev))
    assert "unknown meter" in str(info.value)


def test_the_meters_may_be_a_function_of_the_cases_arguments(dev):
    def declared(backend, n):
        return [] if backend == "numpy" else ["benchx:fake-wait"]

    assert meters.select(declared, set(), registry(dev), args=("numpy", 1)) == []
    assert names(meters.select(declared, set(), registry(dev), args=("torch", 1))) == ["Wait"]


def test_nothing_declared_and_nothing_asked_selects_nothing_so_the_loop_is_the_plain_one():
    assert meters.select(None, set(), {}) == []
    assert not hasattr(params.timed_loop(lambda: None, meters=meters.select(None, set(), {})), "parts")


def test_the_dict_form_expands_in_place_so_the_list_is_the_order(dev):
    items = lambda: [{"nfev": lambda r: 1}, "benchx:fake-wait"]  # noqa: E731
    after = lambda: ["benchx:fake-wait", {"nfev": lambda r: 1}]  # noqa: E731
    assert names(meters.select(items(), {"nfev"}, registry(dev))) == ["FromResult", "Wait"]
    assert names(meters.select(after(), {"nfev"}, registry(dev))) == ["Wait", "FromResult"]


def test_a_meter_whose_device_is_absent_builds_to_nothing_and_its_quantity_is_provided_by_nobody(dev):
    class Absent:
        quantities = {"gpu-time": {"unit": "s", "aggregate": "sum"}}

        @classmethod
        def make(cls):
            return None

    chosen = meters.select(
        ["benchx:fake-wait", "benchx:absent"], {"gpu-time"}, {**registry(dev), "benchx:absent": Absent}
    )
    assert names(chosen) == ["Wait"]


def test_a_quantity_nobody_declared_is_found_among_the_automatic_meters_and_goes_first(dev):
    class Auto:
        quantities = {"peak-rss": {"unit": "By", "aggregate": "max"}}
        auto = True

        def begin(self):
            pass

        def read(self, state, value):
            return {"peak-rss": 1}

    reg = {**registry(dev), "benchx:peak-rss": Auto}
    assert names(meters.select(["benchx:fake-wait"], {"peak-rss"}, reg)) == ["Auto", "Wait"]
    assert names(meters.select(["benchx:fake-wait"], set(), reg)) == ["Wait"]  # not asked for: not added
    assert names(meters.select(["benchx:peak-rss", "benchx:fake-wait"], {"peak-rss"}, reg)) == ["Auto", "Wait"]


@pytest.mark.parametrize("declaration", [{"unit": "ms", "aggregate": "sum"}, {"unit": "s", "aggregate": "max"}])
def test_a_built_in_name_with_another_unit_or_aggregate_than_the_adapters_is_refused(declaration):
    class Mine:
        quantities = {"gpu-time": declaration}

        def read(self, state, value):
            return {"gpu-time": 1}

    known = {"gpu-time": {"unit": "s", "direction": "lower-is-better", "aggregate": "sum"}}
    with pytest.raises(TypeError, match="the adapter's is"):
        meters.select([Mine()], {"gpu-time"}, {}, known=known)
    ok = Mine()
    ok.quantities = {"gpu-time": {"unit": "s", "aggregate": "sum"}}
    assert meters.select([ok], {"gpu-time"}, {}, known=known) == [ok]


class Counter:
    quantities = {"n": {"unit": "1", "aggregate": "sum"}}

    def begin(self):
        pass

    def read(self, state, value):
        return {"n": 1}


@pytest.mark.parametrize(
    "order, accepted",
    [
        ("[Gpu]", True),
        ("[Counter, Gpu]", True),
        ("[Gpu, Counter]", False),  # a begin after the device clock starts inside its bracket
        ("[Events]", False),  # events with no meter that waits: wall-time would be the launches only
        ("[Events, Block]", True),  # a wait with no begin may follow
        ("[Events, Wait]", False),  # the waiter's begin would start inside the bracket
    ],
)
def test_the_device_clock_needs_a_waiter_and_goes_after_every_meter_with_a_begin_or_a_stop(dev, order, accepted):
    from fake_device import Block, EventsOnly, Gpu, Wait

    made = {
        "Gpu": Gpu(dev), "Counter": Counter(), "Events": EventsOnly(dev), "Block": Block(), "Wait": Wait(dev),
    }  # fmt: skip
    items = [made[name.strip()] for name in order.strip("[]").split(",")]
    if accepted:
        assert meters.select(items, {"gpu-time", "n"}, {}) == items
    else:
        with pytest.raises(TypeError):
            meters.select(items, {"gpu-time", "n"}, {})


# --- a result function


def test_a_result_function_reports_the_last_calls_number_and_may_declare_its_unit():
    returned = iter([5, 4, 3, 2, 1])
    run = params.timed_loop(
        lambda: next(returned), meters=meters.from_results({"x": lambda v: v, "t": (lambda v: v / 10, "s")})
    )
    run(5)
    assert run.parts == {"x": 1, "t": 0.1}
    assert run.units["x"] == {"unit": "1", "direction": "lower-is-better", "aggregate": "last"}
    assert run.units["t"]["unit"] == "s"


# --- the minimizer example: nfev, host-time and gpu-time asked for at once


def minimizers(dev):
    class Result:
        def __init__(self, nfev):
            self.nfev = nfev

    def host_driven():  # reads each objective value on the host, so it blocks on every evaluation itself
        for _ in range(4):
            import time

            time.sleep(0.001)
            dev.launch(0.002).block()
        return Result(4)

    def device_side():  # queues its evaluations and reads nothing back
        for _ in range(10):
            dev.launch(0.002)
        return Result(10)

    return host_driven, device_side


def test_nfev_host_time_and_gpu_time_are_asked_for_together_and_mean_what_the_function_does(dev):
    host_driven, device_side = minimizers(dev)
    items = ["benchx:fake-gpu", {"nfev": lambda res: res.nfev}]
    want = {"host-time", "gpu-time", "nfev"}
    for func, nfev in ((host_driven, 4), (device_side, 10)):
        dev.synchronize()
        run = params.timed_loop(func, meters=meters.select(items, want, registry(dev)), host="host-time")
        wall = run(1)
        assert set(run.parts) == want and run.errors == {}
        assert run.parts["nfev"] == nfev
        assert run.parts["gpu-time"] >= 0.9 * wall  # the events bracket the call
        if func is host_driven:
            assert run.parts["host-time"] > 0.7 * wall  # it blocked on every evaluation itself
        else:
            assert run.parts["host-time"] < 0.5 * wall  # the host only queued the work


# --- peak memory, for real (Linux)


@pytest.mark.skipif(meters.PeakRss.make() is None, reason="needs a Linux that lets the peak-RSS mark be reset")
def test_peak_rss_follows_what_a_batch_allocates_and_resets_between_batches():
    def small():
        return None

    def big():
        block = bytearray(100 * 2**20)
        for i in range(0, len(block), 4096):
            block[i] = 1
        return None

    meter = meters.PeakRss()
    peaks = []
    for func in (small, big, small):
        run = params.timed_loop(func, meters=[meter])
        run(1)
        peaks.append(run.parts["peak-rss"])
    assert peaks[1] - peaks[0] > 80 * 2**20  # the 100 MB shows
    assert peaks[2] < peaks[1] - 50 * 2**20  # and the mark was reset: the next batch does not carry it


# --- the real GPU meters, against stand-ins for the libraries


class Calls(list):
    def add(self, *what):
        self.append(what)


def stub_torch(calls, elapsed_ms=2.5):
    class Event:
        def __init__(self, enable_timing=False):
            self.enable_timing = enable_timing

        def record(self):
            calls.add("record")

        def elapsed_time(self, end):
            calls.add("elapsed_time")
            return elapsed_ms

    accelerator = types.SimpleNamespace(
        is_available=lambda: True, synchronize=lambda: calls.add("synchronize"), current_accelerator=lambda: "cuda"
    )
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        reset_peak_memory_stats=lambda: calls.add("reset_peak_memory_stats"),
        max_memory_allocated=lambda: 123456,
    )
    return types.SimpleNamespace(Event=Event, accelerator=accelerator, cuda=cuda)


def test_the_torch_gpu_meter_drains_records_blocks_and_gives_seconds(monkeypatch):
    calls = Calls()
    monkeypatch.setitem(sys.modules, "torch", stub_torch(calls, elapsed_ms=2.5))
    meter = meters.REGISTRY["benchx:torch-gpu"].make()
    assert meter is not None
    run = params.timed_loop(lambda: calls.add("call"), meters=[meter])
    run(2)
    assert [c[0] for c in calls] == [
        "synchronize", "record", "call", "call", "record", "synchronize", "elapsed_time",
    ]  # fmt: skip  # drain, start event, the calls, end event (stop), block (wait), read
    assert run.parts == {"gpu-time": 0.0025}  # milliseconds, in seconds


def test_the_torch_waiter_has_no_events_and_the_peak_memory_meter_reads_the_allocators_peak(monkeypatch):
    calls = Calls()
    monkeypatch.setitem(sys.modules, "torch", stub_torch(calls))
    waiter = meters.REGISTRY["benchx:torch-wait"].make()
    params.timed_loop(lambda: calls.add("call"), meters=[waiter])(1)
    assert [c[0] for c in calls] == ["synchronize", "call", "synchronize"]
    peak = meters.REGISTRY["benchx:torch-peak-memory"].make()
    run = params.timed_loop(lambda: None, meters=[peak])
    run(1)
    assert run.parts == {"gpu-peak-memory": 123456}


def stub_cupy(calls, elapsed_ms=4.0, devices=1):
    class Event:
        def record(self):
            calls.add("record")

    stream = types.SimpleNamespace(synchronize=lambda: calls.add("synchronize"))
    cuda = types.SimpleNamespace(
        Event=Event,
        get_current_stream=lambda: stream,
        get_elapsed_time=lambda start, end: elapsed_ms,
        runtime=types.SimpleNamespace(getDeviceCount=lambda: devices),
    )
    return types.SimpleNamespace(cuda=cuda)


def test_the_cupy_gpu_meter_gives_seconds_and_is_absent_without_a_device(monkeypatch):
    calls = Calls()
    monkeypatch.setitem(sys.modules, "cupy", stub_cupy(calls, elapsed_ms=4.0))
    run = params.timed_loop(lambda: None, meters=[meters.REGISTRY["benchx:cupy-gpu"].make()])
    run(1)
    assert run.parts == {"gpu-time": 0.004}
    monkeypatch.setitem(sys.modules, "cupy", stub_cupy(Calls(), devices=0))
    assert meters.REGISTRY["benchx:cupy-gpu"].make() is None


def test_the_jax_waiter_blocks_on_the_value_and_refuses_a_function_that_returns_nothing(monkeypatch):
    blocked = []
    monkeypatch.setitem(sys.modules, "jax", types.SimpleNamespace(block_until_ready=blocked.append))
    meter = meters.REGISTRY["benchx:jax-wait"].make()
    params.timed_loop(lambda: "array", meters=[meter])(3)
    assert blocked == ["array"]  # the last call's value, once per batch
    with pytest.raises(RuntimeError, match="returned None"):
        params.timed_loop(lambda: None, meters=[meter])(1)


@pytest.mark.parametrize(
    "library, name", [("torch", "benchx:torch-gpu"), ("cupy", "benchx:cupy-gpu"), ("jax", "benchx:jax-wait")]
)
def test_a_meter_of_a_library_that_is_not_installed_builds_to_nothing(monkeypatch, library, name):
    monkeypatch.setitem(sys.modules, library, None)  # `import <library>` raises ImportError
    assert meters.REGISTRY[name].make() is None
    assert meters.select([name], {"gpu-time"}, meters.REGISTRY) == []


def test_importing_the_module_and_reading_every_meters_quantities_imports_no_gpu_library():
    code = (
        "import sys\n"
        "from benchx.adapters import benchx_meters as m\n"
        "[(c.quantities, c.benchx_name) for c in m.REGISTRY.values()]\n"
        "assert not {'torch', 'cupy', 'jax'} & set(sys.modules), sorted(set(sys.modules) & {'torch', 'cupy', 'jax'})\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_module_loads_by_its_path_beside_benchx_params_as_the_workers_do(tmp_path):
    here = Path(meters.__file__).parent
    for name in ("benchx_params.py", "benchx_meters.py"):
        (tmp_path / name).write_text((here / name).read_text())
    code = (
        "import importlib.util, sys\n"
        "for name in ('benchx_params', 'benchx_meters'):\n"
        "    spec = importlib.util.spec_from_file_location(name, name + '.py')\n"
        "    module = importlib.util.module_from_spec(spec)\n"
        "    sys.modules[name] = module\n"
        "    spec.loader.exec_module(module)\n"
        "m = sys.modules['benchx_meters']\n"
        "assert sorted(m.REGISTRY)[0].startswith('benchx:'), m.REGISTRY\n"
        "print(m.describe(m.REGISTRY['benchx:torch-gpu']()))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.replace("'", '"')) == {
        "class": "benchx:torch-gpu",
        "synchronization": "device",
        "timer": "torch-events",
    }


# --- what a result and a worker say


def test_describe_names_the_meters_benchx_defines_the_same_wherever_the_module_was_loaded_from():
    assert meters.describe(meters.REGISTRY["benchx:torch-gpu"]()) == {
        "class": "benchx:torch-gpu",
        "synchronization": "device",
        "timer": "torch-events",
    }
    assert meters.describe(meters.REGISTRY["benchx:torch-wait"]()) == {
        "class": "benchx:torch-wait",
        "synchronization": "device",
    }
    # a user's meter: its class, and a hash of its source so that a change to it is visible
    assert meters.describe(Counter()) == {"class": f"{__name__}.Counter", "version": params.source_version(Counter)}

    # a function of the result is described by the function's source
    def nfev(result):
        return result.nfev

    assert meters.describe(meters.FromResult("n", nfev)) == {
        "class": "benchx:result-function",
        "version": params.source_version(nfev),
    }


def test_a_meter_that_declares_a_version_is_described_by_it():
    counter = Counter()
    counter.version = 7
    assert meters.describe(counter)["version"] == "7"


def test_the_description_has_the_meters_the_waiting_ones_who_reports_what_and_the_declarations(dev):
    from fake_device import Gpu

    run = params.timed_loop(lambda: None, meters=[Counter(), Gpu(dev)], host="host-time")
    described = meters.description(run)
    assert [m["class"] for m in described["meters"]] == [f"{__name__}.Counter", "fake_device.Gpu"]
    assert described["waiting"] == [1]  # the counter only reads; the device meter blocks, so wall-time depends on it
    assert described["reported_by"] == {"n": 0, "gpu-time": 1}  # host-time is the loop's own: no meter
    assert described["quantities"] == run.units and set(run.units) == {"n", "gpu-time", "host-time"}


def test_a_meter_with_no_quantities_is_a_waiting_one_and_reports_nothing():
    class OnlyWaits:
        quantities = {}

        def wait(self, state, value):
            pass

    described = meters.description(params.timed_loop(lambda: None, meters=[OnlyWaits()]))
    assert described["waiting"] == [0] and described["reported_by"] == {} and described["quantities"] == {}


def test_the_description_declares_host_time_when_it_is_asked_for():
    run = params.timed_loop(lambda: None, meters=[Counter()], host="host-time")
    assert meters.description(run)["quantities"] == {
        "n": {"unit": "1", "direction": "lower-is-better", "aggregate": "sum"},
        "host-time": {"unit": "s", "direction": "lower-is-better", "aggregate": "sum"},
    }


def test_the_recorder_keeps_a_row_per_batch_and_writes_the_file_of_the_process_only_when_flushed(tmp_path):
    run = params.timed_loop(lambda: None, meters=[Counter()], host="host-time")
    recorded = meters.record(run, tmp_path)
    walls = [recorded(3), recorded(5)]
    assert list(tmp_path.iterdir()) == []  # nothing is written while a value is measured
    recorded.flush()
    rows = json.loads((tmp_path / f"{os.getpid()}.json").read_text())["rows"]
    assert [r["loops"] for r in rows] == [3, 5] and [r["wall"] for r in rows] == walls
    assert all(set(r["parts"]) == {"n", "host-time"} and r["errors"] == {} for r in rows)
    assert recorded.last is None


def test_a_recorded_loop_does_not_hold_what_a_batch_returned_through_the_next_one(tmp_path, monkeypatch):
    monkeypatch.setattr(meters.atexit, "register", lambda writer: None)
    held = []

    class Probe:
        """Reports whether the previous batch's result is still alive when this batch begins."""

        quantities = {"alive": {"unit": "1", "aggregate": "last"}}

        def begin(self):
            held.append(sum(1 for ref in refs if ref() is not None))

        def read(self, state, value):
            return {"alive": 0}

    import weakref

    refs = []

    class Big:
        pass

    def func():
        big = Big()
        refs.append(weakref.ref(big))
        return big

    for wrap in (lambda run: run, lambda run: meters.record(run, tmp_path)):
        held.clear()
        refs.clear()
        run = wrap(params.timed_loop(func, meters=[Probe()]))
        for _ in range(3):
            run(2)
        assert held == [0, 0, 0], held  # no earlier result is alive when a batch begins, recorded or not
    assert run.last is not None  # but the last one is there when asked, as pytest-benchmark returns it


@pytest.mark.parametrize("name", ["num evals", "a,b", "", " lead", "tab\tbed"])
def test_a_quantity_name_that_could_never_be_asked_for_is_refused(name):
    class M:
        quantities = {name: {"unit": "1"}}

        def read(self, state, value):
            return {name: 1}

    with pytest.raises(TypeError, match="a word of at most 64 characters, without spaces or commas"):
        meters.offered_quantities([M()])
    with pytest.raises(TypeError, match="a word of at most 64 characters, without spaces or commas"):
        params.timed_loop(lambda: None, meters=[M()])


@pytest.mark.parametrize("spec", [3, [lambda r: 1, "By"], "nfev", None])
def test_a_dict_meter_whose_spec_is_not_a_function_or_a_function_and_unit_is_refused_at_listing(spec):
    with pytest.raises(TypeError, match="give a function of the result, or \\(function, unit\\)"):
        meters.offered_quantities({"nfev": spec})
    meters.offered_quantities({"nfev": lambda r: 1, "mem": (lambda r: 1, "By")})  # the documented forms are fine


def test_a_function_of_the_parameters_with_nothing_for_a_variant_gives_no_meters_as_none_does():
    declared = lambda backend: {"nfev": lambda r: 1} if backend == "torch" else None  # noqa: E731
    assert meters.offered_quantities(declared, ("numpy",)) == {}
    assert meters.select(declared, set(), args=("numpy",)) == []
    assert set(meters.offered_quantities(declared, ("torch",))) == {"nfev"}


def test_a_quantity_name_too_long_for_a_file_name_is_refused():
    class M:
        quantities = {"x" * 65: {"unit": "1"}}

        def read(self, state, value):
            return {"x" * 65: 1}

    with pytest.raises(TypeError, match="at most 64 characters"):
        meters.offered_quantities([M()])
    M.quantities = {"x" * 64: {"unit": "1"}}
    assert list(meters.offered_quantities([M()])) == ["x" * 64]


def test_a_declaration_keeps_only_what_a_result_carries_so_it_can_be_listed_as_json():
    class M:
        quantities = {"x": {"unit": "1", "note": object(), "direction": "higher-is-better"}}

        def read(self, state, value):
            return {"x": 1}

    declared = meters.offered_quantities([M()])
    assert declared == {"x": {"unit": "1", "direction": "higher-is-better", "aggregate": "last"}}
    json.dumps(declared)


def test_the_runners_own_load_average_is_not_a_name_a_meter_may_take():
    from benchx import runner

    assert params.RUNNER_NAMES == (runner.LOAD["name"],)  # the loop module cannot import the runner: kept equal here

    class M:
        quantities = {"load-average": {"unit": "1"}}

        def read(self, state, value):
            return {"load-average": 1}

    with pytest.raises(TypeError, match="a name benchx uses itself"):
        meters.offered_quantities([M()])
    with pytest.raises(TypeError, match="reported twice or is the loop's own name"):
        params.timed_loop(lambda: None, meters=[M()])


def test_a_built_in_name_must_have_the_adapters_direction_too():
    class M:
        quantities = {"gpu-time": {"unit": "s", "aggregate": "sum", "direction": "higher-is-better"}}

        def read(self, state, value):
            return {"gpu-time": 1}

    with pytest.raises(TypeError, match="direction 'higher-is-better', the adapter's is 'lower-is-better'"):
        meters.offered_quantities([M()])


def test_two_meters_of_one_benchmark_may_not_report_one_quantity():
    class M:
        quantities = {"x": {"unit": "1"}}

        def read(self, state, value):
            return {"x": 1}

    for declared in ([M(), M()], [M(), {"x": lambda r: 1}], [{"x": lambda r: 1}, {"x": lambda r: 2}]):
        with pytest.raises(TypeError, match="reported by two meters of one benchmark"):
            meters.offered_quantities(declared)
