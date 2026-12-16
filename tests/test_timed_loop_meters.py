"""The metered loop, `benchx_params.timed_loop(..., meters=, host=, per_call=)`: what is called when, what is reported,
what is refused. The device is the fake one of fake_device.py (10 calls of a 2 ms kernel are 20 ms of work), so the
timing bounds are loose: they tell the time to completion from the launch time, not 2 ms from 2.1."""

import gc
import time
import weakref

import pytest

from benchx.adapters import benchx_params as params
from fake_device import Block, EventsOnly, FakeDevice, Gpu, Wait, WaitNoBegin

KERNEL, LOOPS = 0.002, 10
WORK = KERNEL * LOOPS


@pytest.fixture
def dev():
    device = FakeDevice()
    yield device
    device.close()


def batch(dev, func, meters=(), loops=LOOPS, host=None, per_call=False, queued=0.0):
    """One batch through the loop, the device idle before it (or with `queued` seconds of earlier work) and after."""
    dev.synchronize()
    if queued:
        dev.launch(queued)
    run = params.timed_loop(func, meters=meters, host=host, per_call=per_call)
    wall = run(loops)
    dev.synchronize()
    return wall, run


class Reporter:
    """A meter whose `read` returns (or raises) what the test says."""

    def __init__(self, quantities, returns=None, raises=None):
        self.quantities, self.returns, self.raises = quantities, returns, raises

    def read(self, state, value):
        if self.raises:
            raise self.raises
        return self.returns


UNIT = {"unit": "1"}


# --- time, and waiting


def test_without_a_meter_the_loop_times_the_launches_only(dev):
    wall, run = batch(dev, lambda: dev.launch(KERNEL))
    assert wall < WORK / 2
    assert not hasattr(run, "parts")


@pytest.mark.parametrize(
    "make", [lambda dev: Wait(dev), lambda dev: Block()], ids=["synchronize", "block on the value"]
)
def test_a_waiting_meter_makes_the_wall_time_the_time_to_completion(dev, make):
    wall, run = batch(dev, lambda: dev.launch(KERNEL), [make(dev)])
    assert WORK * 0.9 <= wall < WORK * 4
    assert run.parts == {} and run.errors == {}


def test_the_gpu_meter_reports_the_device_time_next_to_the_wall_time(dev):
    wall, run = batch(dev, lambda: dev.launch(KERNEL), [Gpu(dev)], host="host-time")
    assert set(run.parts) == {"host-time", "gpu-time"} and run.errors == {}
    assert run.parts["host-time"] < wall / 4  # the host only issued the calls
    assert WORK * 0.9 <= run.parts["gpu-time"] <= wall + 0.001  # the events bracket the whole batch


def test_begin_keeps_earlier_queued_work_out_of_the_batch(dev):
    f = lambda: dev.launch(KERNEL)  # noqa: E731
    with_begin, _ = batch(dev, f, [Gpu(dev)], queued=0.05)
    without, _ = batch(dev, f, [WaitNoBegin(dev)], queued=0.05)
    assert with_begin < WORK * 2  # the 50 ms queued before was drained, outside the clock
    assert without > WORK + 0.04  # a wait with no begin counts it


class SlowWait(Wait):
    """A waiter that takes 3 ms more once the device is idle."""

    def wait(self, state, value):
        self.device.synchronize()
        time.sleep(0.003)


@pytest.mark.parametrize("events_first", [False, True], ids=["[SlowWait, EventsOnly]", "[EventsOnly, SlowWait]"])
def test_a_waiter_that_outlasts_the_work_is_in_the_wall_time_and_not_in_gpu_time_in_either_order(dev, events_first):
    gaps = []
    for _ in range(5):
        meters = [EventsOnly(dev), SlowWait(dev)] if events_first else [SlowWait(dev), EventsOnly(dev)]
        wall, run = batch(dev, lambda: dev.launch(KERNEL), meters)
        gaps.append(run.parts["gpu-time"] - wall)
    assert abs(sorted(gaps)[2] + 0.003) < 0.0015  # every stop ran before any wait: the end event queued first


# --- the order of the methods


class Logging:
    def __init__(self, name, log):
        self.name, self.log = name, log
        self.quantities = {f"q{name}": UNIT}

    def begin(self):
        self.log.append(("begin", self.name))

    def stop(self, state, value):
        self.log.append(("stop", self.name))

    def wait(self, state, value):
        self.log.append(("wait", self.name))

    def read(self, state, value):
        self.log.append(("read", self.name))
        return {f"q{self.name}": 1}


def test_begin_and_read_run_in_list_order_stop_and_wait_in_reverse_every_stop_first():
    log = []
    params.timed_loop(lambda: None, meters=[Logging("A", log), Logging("B", log)])(3)
    assert log == [
        ("begin", "A"), ("begin", "B"),
        ("stop", "B"), ("stop", "A"),
        ("wait", "B"), ("wait", "A"),
        ("read", "A"), ("read", "B"),
    ]  # fmt: skip


@pytest.mark.parametrize("per_call", [False, True])
def test_one_setting_for_all_meters_runs_every_method_of_both_once_per_batch_or_once_per_call(per_call):
    log = []
    params.timed_loop(lambda: None, meters=[Logging("A", log), Logging("B", log)], per_call=per_call)(5)
    counts = {method: sum(1 for m, _ in log if m == method) for method in ("begin", "stop", "wait", "read")}
    assert counts == dict.fromkeys(counts, 10 if per_call else 2)


# --- the host time (`host-time`)


@pytest.mark.parametrize("per_call", [False, True])
def test_the_host_time_asked_for_with_no_meter_is_the_wall_time(per_call):
    ticks = iter(range(0, 100, 3))  # every batch reads the clock twice: 3 s per batch
    run = params.timed_loop(lambda: None, host="host-time", per_call=per_call, timer=lambda: next(ticks))
    wall = run(4)
    assert run.parts == {"host-time": wall} and run.units["host-time"]["unit"] == "s"
    assert wall == (12 if per_call else 3)


def test_the_host_time_with_a_meter_that_only_reads_is_the_wall_time():
    run = params.timed_loop(lambda: None, meters=[Reporter({"n": UNIT}, {"n": 1})], host="host-time")
    wall = run(3)
    assert run.parts == {"n": 1, "host-time": wall}


def test_the_host_time_is_read_before_any_stop_or_wait():
    class Noop:
        quantities = {}

        def wait(self, state, value):
            pass

    class SlowStop:
        quantities = {"m": UNIT}

        def stop(self, state, value):
            time.sleep(0.003)

        def read(self, state, value):
            return {"m": 1}

    f = lambda: time.sleep(0.002)  # noqa: E731
    run = params.timed_loop(f, meters=[Noop()], host="host-time")
    wall = run(5)
    assert 0 <= wall - run.parts["host-time"] < 0.001  # a wait that does nothing: the same reading, almost
    run = params.timed_loop(f, meters=[SlowStop()], host="host-time")
    wall = run(5)
    assert wall - run.parts["host-time"] >= 0.0025  # a 3 ms stop is in the wall time and after the host time


def test_a_function_that_uses_the_host_and_the_device_has_each_part_in_its_number(dev):
    def host_then_kernel():
        time.sleep(0.003)
        return dev.launch(KERNEL)

    wall, run = batch(dev, host_then_kernel, [Gpu(dev)], loops=1, host="host-time")
    assert run.parts["host-time"] >= 0.003 and run.parts["host-time"] < 0.003 + KERNEL / 2
    assert run.parts["gpu-time"] >= 0.9 * (0.003 + KERNEL)  # the events bracket the host work too
    assert wall >= 0.003 + KERNEL * 0.9


# --- what is refused


class BadQuantities:
    def __init__(self, quantities, **hooks):
        self.quantities = quantities
        for name, hook in hooks.items():
            setattr(self, name, hook)


def refused(**kwargs):
    with pytest.raises(TypeError) as info:
        params.timed_loop(lambda: None, **kwargs)
    return str(info.value)


def test_a_class_where_an_instance_is_meant_is_refused_before_it_fails_in_a_worker():
    assert "instance" in refused(meters=[Reporter])


@pytest.mark.parametrize(
    "bad", [print, object(), type("Typo", (), {"begn": lambda self: None})()], ids=["function", "object", "typo"]
)
def test_a_meter_with_none_of_the_four_methods_is_refused(bad):
    assert "needs a begin()" in refused(meters=[bad])


def test_a_read_with_no_quantities_is_refused():
    assert "no quantities" in refused(meters=[BadQuantities({}, read=lambda s, v: {})])


def test_a_quantity_needs_a_unit_and_a_known_aggregate():
    assert "needs a unit" in refused(meters=[Reporter({"x": {}}, {"x": 1})])
    assert "aggregate must be one of" in refused(meters=[Reporter({"x": {"unit": "1", "aggregate": "mean"}}, {"x": 1})])


@pytest.mark.parametrize("name", ["wall-time", "host-time"])
def test_the_loops_own_names_are_refused_even_when_the_host_time_is_not_asked(name):
    assert "own name" in refused(meters=[Reporter({name: UNIT}, {name: 1})])


def test_a_quantity_reported_twice_or_equal_to_the_host_name_is_refused():
    two = [Reporter({"x": UNIT}, {"x": 1}), Reporter({"x": UNIT}, {"x": 1})]
    assert "reported twice" in refused(meters=two)
    assert "reported twice" in refused(meters=[Reporter({"h": UNIT}, {"h": 1})], host="h")


# --- what a failing read costs


def test_a_failing_read_costs_only_that_meters_quantities():
    good, bad = Reporter({"ok": UNIT}, {"ok": 1}), Reporter({"x": UNIT, "y": UNIT}, raises=ValueError("boom"))
    run = params.timed_loop(lambda: None, meters=[bad, good])
    assert isinstance(run(2), float)  # the batch and its wall time stand
    assert run.parts == {"ok": 1}
    assert run.errors == {"x": "ValueError: boom", "y": "ValueError: boom"}


def test_a_read_that_reports_an_undeclared_name_or_omits_a_declared_one_is_an_error_of_its_quantities():
    run = params.timed_loop(lambda: None, meters=[Reporter({"x": UNIT}, {"x": 1, "y": 2})])
    run(1)
    assert run.parts == {} and run.errors["x"].startswith("TypeError: reported ['y']")
    run = params.timed_loop(lambda: None, meters=[Reporter({"x": UNIT, "y": UNIT}, {"x": 1})])
    run(1)
    assert set(run.errors) == {"x", "y"} and "did not report ['y']" in run.errors["x"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "text", True])
def test_a_number_that_is_not_a_finite_number_is_an_error_of_its_quantity(value):
    run = params.timed_loop(lambda: None, meters=[Reporter({"x": UNIT}, {"x": value})])
    run(1)
    assert run.parts == {} and "is not a finite number" in run.errors["x"]


def test_a_numpy_like_scalar_becomes_a_python_number():
    class Scalar:
        def item(self):
            return 3.5

    run = params.timed_loop(lambda: None, meters=[Reporter({"x": UNIT}, {"x": Scalar()})])
    run(1)
    assert run.parts == {"x": 3.5} and type(run.parts["x"]) is float


def test_an_error_in_begin_is_the_cases():
    class Begin:
        quantities = {}

        def begin(self):
            raise RuntimeError("no device")

    with pytest.raises(RuntimeError, match="no device"):
        params.timed_loop(lambda: None, meters=[Begin()])(1)


# --- small rules


def test_bind_gives_a_meter_the_callable_the_loop_calls_with_its_arguments_bound():
    calls = []

    class Binder:
        quantities = {"x": UNIT}

        def bind(self, call):
            self.call = call

        def read(self, state, value):
            self.call()  # an extra call, as a meter that traces the function does
            return {"x": 1}

    meter = Binder()
    run = params.timed_loop(lambda *args, **kw: calls.append((args, kw)), (1,), kwargs={"k": 2}, meters=[meter])
    run(2)
    assert calls == [((1,), {"k": 2})] * 3  # the loop's two calls, and the meter's one


def test_the_previous_batchs_result_is_not_held_while_the_next_is_measured():
    class Thing:
        pass

    seen = []

    class Looking:
        quantities = {}

        def begin(self):
            seen.append(self.ref() is None if hasattr(self, "ref") else None)

    meter = Looking()

    def make():
        thing = Thing()
        meter.ref = weakref.ref(thing)
        return thing

    run = params.timed_loop(make, meters=[meter])
    run(1)
    run(1)
    assert seen == [None, True]  # at the second begin the first result was already let go


@pytest.mark.parametrize("before", [True, False])
def test_the_collector_is_off_from_before_begin_until_after_read_and_back_as_it_was(before):
    seen = []

    class Watch:
        quantities = {"x": UNIT}

        def begin(self):
            seen.append(gc.isenabled())

        def stop(self, state, value):
            seen.append(gc.isenabled())

        def read(self, state, value):
            seen.append(gc.isenabled())
            return {"x": 1}

    was = gc.isenabled()
    try:
        gc.enable() if before else gc.disable()
        params.timed_loop(lambda: seen.append(gc.isenabled()), meters=[Watch()])(2)
        assert seen == [False] * 5 and gc.isenabled() is before
    finally:
        gc.enable() if was else gc.disable()


def test_the_declarations_have_their_defaults_and_the_host_time_is_in_seconds():
    run = params.timed_loop(lambda: None, meters=[Reporter({"x": UNIT}, {"x": 1})], host="host-time")
    assert run.units["x"] == {"unit": "1", "direction": "lower-is-better", "aggregate": "last"}
    assert run.units["host-time"] == {"unit": "s", "direction": "lower-is-better", "aggregate": "sum"}


# --- per call


class Series:
    """Reports a different number on every call, one list per quantity, one aggregate each."""

    quantities = {
        "s": {"unit": "1", "aggregate": "sum"},
        "m": {"unit": "1", "aggregate": "max"},
        "l": {"unit": "1", "aggregate": "last"},
    }

    def __init__(self):
        self.values = {"s": iter([1, 2, 3]), "m": iter([3, 1, 2]), "l": iter([5, 6, 7])}

    def read(self, state, value):
        return {name: next(values) for name, values in self.values.items()}


def test_per_call_combines_each_quantity_by_its_aggregate_and_adds_the_walls():
    ticks = iter([0, 1, 1, 3, 3, 6])  # three batches of one, walls 1, 2, 3
    run = params.timed_loop(lambda: None, meters=[Series()], per_call=True, timer=lambda: next(ticks))
    assert run(3) == 6
    assert run.parts == {"s": 6, "m": 3, "l": 7}


def test_in_a_batch_the_number_of_the_meter_is_reported_as_it_is():
    run = params.timed_loop(lambda: None, meters=[Series()])
    run(3)
    assert run.parts == {"s": 1, "m": 3, "l": 5}


def test_per_call_keeps_the_error_of_a_call_and_leaves_that_quantity_out():
    class FirstFails:
        quantities = {"f": UNIT, "g": UNIT}
        calls = 0

        def read(self, state, value):
            self.calls += 1
            if self.calls == 1:
                raise ValueError("first")
            return {"f": 1, "g": 1}

    run = params.timed_loop(lambda: None, meters=[FirstFails()], per_call=True)
    run(3)
    assert run.parts == {} and set(run.errors) == {"f", "g"} and run.errors["f"] == "ValueError: first"


def test_per_call_with_no_meters_is_batches_of_one_too():
    ticks = iter(range(100))
    run = params.timed_loop(lambda: None, per_call=True, timer=lambda: next(ticks))
    run(4)
    assert next(ticks) == 8  # two clock readings per call: the plain loop's, four times


def test_last_is_the_last_calls_result_with_meters_and_with_per_call():
    for per_call in (False, True):
        run = params.timed_loop(lambda: "result", meters=[Reporter({"x": UNIT}, {"x": 1})], per_call=per_call)
        run(3)
        assert run.last == "result"


def test_before_runs_ahead_of_every_call_outside_the_clock():
    log, ticks = [], iter(range(100))

    def timer():
        log.append("clock")
        return next(ticks)

    run = params.timed_loop(lambda: log.append("call"), per_call=True, before=lambda: log.append("before"), timer=timer)
    assert run(2) == 2
    assert log == ["before", "clock", "call", "clock", "before", "clock", "call", "clock"]


def test_before_without_per_call_is_refused_not_silently_ignored():
    with pytest.raises(TypeError, match="needs per_call"):
        params.timed_loop(lambda: None, before=lambda: None)


def test_carry_makes_a_wrapper_report_what_the_loop_it_calls_reports():
    loop = params.timed_loop(lambda: "result", meters=[Reporter({"x": UNIT}, {"x": 5})], host="host-time")

    def wrapper(loops):
        total = loop(loops)
        params.carry(wrapper, loop)
        return total

    params.carry(wrapper, loop)  # at build: nothing has run, and the declarations are known
    assert set(wrapper.units) == {"x", "host-time"} and wrapper.meters == loop.meters and wrapper.parts == {}
    wrapper(2)
    assert wrapper.parts == loop.parts and wrapper.parts["x"] == 5
    assert not hasattr(wrapper, "last")  # a copy of the last result would live through the next batch
    plain = params.timed_loop(lambda: "result")  # no meters: no parts, no declarations
    params.carry(wrapper, plain)
    assert (wrapper.units, wrapper.meters, wrapper.parts, wrapper.errors) == ({}, [], {}, {})


def test_combine_folds_a_batch_in_by_each_aggregate_and_keeps_the_first_error():
    run = params.timed_loop(lambda: None, meters=[Series()])
    run(1)  # the batch reports s=1 (a sum), m=3 (a max), l=5 (a last)
    parts, errors = {"s": 10, "m": 5, "l": 7}, {"s": "first"}
    params.combine(parts, errors, run)
    assert parts == {"s": 11, "m": 5, "l": 5}  # a sum adds, a max keeps the larger, a last replaces
    run.errors = {"s": "second", "m": "also"}
    params.combine(parts, errors, run)
    assert errors == {"s": "first", "m": "also"}  # the first error of a quantity stays
    assert params.kept(parts, errors) == {"l": 5}  # a quantity that failed in some batch has no number


def test_declarations_are_what_a_loop_built_with_the_meters_has_as_units():
    meters = [Series(), Reporter({"x": UNIT}, {"x": 1})]
    run = params.timed_loop(lambda: None, meters=meters, host="host-time")
    assert params.declarations(meters, "host-time") == run.units
    assert "host-time" not in params.declarations(meters)


class Misnamed:
    quantities = {"evals": UNIT}

    def reed(self, state, value):  # a misspelt read
        return {"evals": 1}

    def begin(self):
        pass


@pytest.mark.parametrize(
    "meter, message",
    [
        (3, "a meter needs a begin"),
        (lambda: None, "a meter needs a begin"),
        (Reporter, "give an instance of Reporter"),
        (Misnamed(), "declares \\['evals'\\] and has no read"),
        (Reporter({"x": {"unit": "1", "direction": "lower"}}, {"x": 1}), "direction must be one of"),
        (Reporter({"x": {"unit": 1}}, {"x": 1}), "needs a unit, a string"),
        (Reporter({"x": {"unit": ""}}, {"x": 1}), "needs a unit, a string"),
    ],
)
def test_what_is_not_a_meter_or_would_fail_in_every_worker_is_refused(meter, message):
    with pytest.raises(TypeError, match=message):
        params.check_meter(meter)
    with pytest.raises(TypeError, match=message):
        params.timed_loop(lambda: None, meters=[meter])


def test_a_per_call_loop_does_not_hold_the_previous_batchs_result_while_the_next_is_measured():
    import weakref

    refs, alive = [], []

    class Big:
        pass

    def func():
        big = Big()
        refs.append(weakref.ref(big))
        return big

    class Probe:
        quantities = {"alive": {"unit": "1", "aggregate": "last"}}

        def begin(self):
            alive.append(sum(1 for ref in refs if ref() is not None))

        def read(self, state, value):
            return {"alive": 0}

    run = params.timed_loop(func, meters=[Probe()], per_call=True)
    for _ in range(3):
        run(2)
    assert alive == [0, 0, 0, 0, 0, 0], alive  # no earlier result is alive at the start of any call
    assert run.last is not None  # the last one is there when asked
