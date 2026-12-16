"""Quantities beyond wall-time: a number the function returns, the process's CPU time, Python allocations.

A benchmark says how to measure them in a `meters` attribute; `bx bench --quantity` asks for them.
A meter nobody asked for is not run.
"""

import time
import tracemalloc

DATA = list(range(200_000, 0, -1))


class Result:
    def __init__(self, nfev):
        self.nfev = nfev


def bench_search():
    """What a solver does: it returns how many evaluations it needed."""
    nfev = 0
    for _ in range(50):
        nfev += 1
        sorted(DATA[:200])
    return Result(nfev)


# A dict of functions of what the function returned: one number each, read after the clock stopped.
bench_search.meters = {"nfev": lambda result: result.nfev}


class ProcessCpuTime:
    """The CPU seconds the whole process used: below wall-time when the function sleeps."""

    quantities = {"process-cpu-time": {"unit": "s", "aggregate": "sum"}}

    def begin(self):  # before the clock starts
        return time.process_time()

    def read(self, state, value):  # after the clock stopped
        return {"process-cpu-time": time.process_time() - state}


def bench_sleep():
    time.sleep(0.01)


def bench_sort():
    sorted(DATA)


bench_sleep.meters = [ProcessCpuTime()]
bench_sort.meters = [ProcessCpuTime()]


class TracedPeak:
    """The peak of Python's allocations in one call, in bytes. Tracing slows every allocation, so the call is
    made once more after the clock, traced."""

    quantities = {"traced-peak": {"unit": "By", "aggregate": "max"}}

    def bind(self, call):  # given the function the loop calls
        self.call = call

    def read(self, state, value):
        tracemalloc.start()
        try:
            self.call()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        return {"traced-peak": peak}


def bench_allocate():
    bytearray(1_000_000)


bench_allocate.meters = [TracedPeak()]
