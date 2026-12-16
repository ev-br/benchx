"""A fake asynchronous device, so that the meters of the timing loop run in tests without a GPU.

`launch(seconds)` queues a "kernel" and returns at once, as a CUDA launch does; a thread runs the kernels one after
another (a sleep each). It stands in for the mechanics only: queued work, events stamped when the device reaches
them, a synchronize that waits for everything queued, and a result that can be waited on. Host work in a test is
`time.sleep`, not a busy loop: a busy loop holds the GIL and the thread could not stamp its events on time.

The meters at the bottom are the shape of a real device's meters (torch's, cupy's), written once against the device:
`Wait` blocks until the work is done, `Gpu` also brackets the batch with two events and reports `gpu-time`.
"""

import queue
import threading
import time


class Event:
    def __init__(self):
        self.stamp = None
        self._done = threading.Event()


class Result:
    """What a launch returns, as a jax.Array is: ready when the kernel has run."""

    def __init__(self):
        self._done = threading.Event()

    def block(self):
        self._done.wait()


class FakeDevice:
    def __init__(self):
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            kind, seconds, handle = item
            if kind == "kernel":
                time.sleep(seconds)
            else:  # an event: stamped when the device reaches it
                handle.stamp = time.perf_counter()
            handle._done.set()
            self._queue.task_done()

    def launch(self, seconds) -> Result:
        result = Result()
        self._queue.put(("kernel", seconds, result))
        return result

    def record(self) -> Event:
        event = Event()
        self._queue.put(("event", 0, event))
        return event

    def synchronize(self):
        self._queue.join()

    def close(self):
        self._queue.put(None)
        self._thread.join(timeout=5)


def elapsed(start: Event, end: Event) -> float:
    return end.stamp - start.stamp


GPU_TIME = {"gpu-time": {"unit": "s", "direction": "lower-is-better", "aggregate": "sum"}}


class Wait:
    """A global synchronize before the batch (earlier work is not counted) and after the calls."""

    quantities = {}

    def __init__(self, device):
        self.device = device

    def begin(self):
        self.device.synchronize()

    def wait(self, state, value):
        self.device.synchronize()


class WaitNoBegin:
    """Blocks after the calls, but does not drain earlier work first."""

    quantities = {}

    def __init__(self, device):
        self.device = device

    def wait(self, state, value):
        self.device.synchronize()


class Block:
    """JAX style: block on the value the last call returned."""

    quantities = {}

    def wait(self, state, value):
        value.block()


class EventsOnly:
    """The events and no wait: the other half of `Gpu`."""

    quantities = GPU_TIME
    clock = True

    def __init__(self, device):
        self.device = device

    def begin(self):
        return [self.device.record()]

    def stop(self, state, value):
        state.append(self.device.record())

    def read(self, state, value):
        return {"gpu-time": elapsed(*state)}


class Gpu:
    """One meter for the GPU's time: drain, start event, end event, block, read the stamps."""

    quantities = GPU_TIME
    clock = True

    def __init__(self, device):
        self.device = device

    def begin(self):
        self.device.synchronize()
        return [self.device.record()]

    def stop(self, state, value):
        state.append(self.device.record())

    def wait(self, state, value):
        self.device.synchronize()

    def read(self, state, value):
        return {"gpu-time": elapsed(*state)}


def registry(device, built=None):
    """What `benchx:` names stand for here: classes with `quantities` as a class attribute and a `make()`. `built`, if
    given, records the names whose `make()` ran, so that a meter that was not kept is seen not to be built."""

    def note(name):
        if built is not None:
            built.append(name)

    class FakeWait(Wait):
        @classmethod
        def make(cls):
            note("benchx:fake-wait")
            return Wait(device)

    class FakeEvents(EventsOnly):
        @classmethod
        def make(cls):
            note("benchx:fake-events")
            return EventsOnly(device)

    class FakeGpu(Gpu):
        @classmethod
        def make(cls):
            note("benchx:fake-gpu")
            return Gpu(device)

    class FakeBlock(Block):
        @classmethod
        def make(cls):
            note("benchx:fake-block")
            return Block()

    return {
        "benchx:fake-wait": FakeWait,
        "benchx:fake-events": FakeEvents,
        "benchx:fake-gpu": FakeGpu,
        "benchx:fake-block": FakeBlock,
    }
