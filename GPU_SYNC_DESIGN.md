# Design: more quantities from the timing loop

Branch `pytest-unified-timers`. Companion: `GPU_SYNC_IMPLEMENTATION_PLAN.md`. Checks:
`gpu-sync-mwe/` (`NN_*.py`; its `README.md` says how to run them). **Not implemented in
`src/`. Run on a GPU twice (§11); `gpu-sync-mwe/gpu/run_gpu.sh` repeats it.**

## 1. Requirements

1. `wall-time` means "until the work is done" on GPU and lazy backends (JAX).
2. CPU time and GPU time are reported separately.
3. No knowledge of one backend (torch, cupy, JAX, …) or sync mode (CUDA events,
   `jax.block_until_ready`, global synchronize).
4. Users can plug in their own machinery.
5. Almost no cost for a plain CPU function.
6. The caller lists the quantities it wants besides `wall-time`. Others are not returned
   and, ideally, not computed.
7. Any mix: wall time + memory with no sync; CPU time + GPU time; …
8. A quantity can be anything the user defines, e.g. an optimizer's evaluations (`nfev`).
9. Each quantity has a unit and a direction, declared once, in the benchmark.
10. Simple. Undecided points are in §9.

## 2. Prior art

### 2.1 scipy `XPBenchmark`

`benchmarks/benchmarks/common.py:22`, scipy `abf8cf15bb` (read, not run).

- An asv base class running one benchmark over array backends.
- `setup()` builds `self.func`: the function itself for numpy, `array_api_strict`,
  torch-CPU; otherwise a wrapper that calls it and synchronizes:
  `torch.cuda.synchronize()`, `jax.block_until_ready(res)`, `dask.compute(res)[0]`,
  `cupy.cuda.get_current_stream().synchronize()`.
- `time_*` methods call `self.func(...)`, return nothing. `self.synchronize(*arrays)`
  finishes the arrays `setup()` makes.
- Weak spot (from reading): a `time_*` that calls the function directly, or a `setup()`
  that forgets `self.synchronize`, skips the sync. Nothing checks.

### 2.2 `cupyx.profiler.benchmark`

`cupyx/profiler/_time.py`, `_repeat` (cupy 14.2.0, read; line numbers from that file).

```
event.record()                  start event                              199
t1 = perf_counter()                                                      203
func(*args, **kwargs)           returns once the work is queued          205
t2 = perf_counter()             cpu_time = t2 - t1                       207-209
end event.record()                                                       211-217
end event.synchronize()         the wait: blocks until the GPU is done   222
gpu_time = elapsed(start, end)  the device clock                         226
```

- Every call is timed separately, after `n_warmup` calls. The return value is dropped.
- Two numbers per call: `cpu_time`, the host clock stopped when the call returns (the
  launch cost, for an asynchronous function); `gpu_time`, the device clock between the
  two events.
- The `synchronize()` only ensures the end event has happened before its stamp is read.
  It is outside both timers.
- There is no host time that runs until the work is done. `gpu_time` takes that role: the
  events bracket the whole call. On a fake device, a function with 3 ms of host work and
  a 2 ms kernel gives `gpu_time` 5.18 ms, not the kernel's 2 ms (`11`).
- Devices come from the caller's `devices=`. The events are hard-wired.

### 2.3 `torch.utils.benchmark.Timer`

`torch/utils/benchmark/utils/timer.py` (torch 2.15.0+cpu, read).

- The default clock calls `torch.accelerator.synchronize()` when an accelerator is
  available, then `timeit.default_timer()` (`timer.py:17-20`). `timeit` reads the clock,
  runs the statement, reads the clock: a global synchronize before both readings of every
  batch. The return value is dropped.
- A custom `timer` can be passed. The C++ path (`CPPTimer`) raises `NotImplementedError`
  when an accelerator is present and the timer is not `timeit.default_timer`
  (`timer.py:37-44`).

### 2.4 JAX

Docs fetched for this design (quotes as the fetch tool returned them): "Benchmarking JAX
code" in https://docs.jax.dev/en/latest/201/profiling.html, and the older page
https://docs.jax.dev/en/latest/async_dispatch.html ("kept for reference").

- "JAX has asynchronous dispatch." "you need to call `.block_until_ready()` to ensure
  that computation has actually happened." Per call: `%timeit
  f_jit(x_jax).block_until_ready()`.
- Older page: without it only dispatch is timed (`jnp.dot(x, x)`, 1000×1000, CPU: "Wall
  time: 269 µs", "surprisingly small"); blocking beats copying the result to the host
  ("Blocking without transferring the result back to Python is usually faster").
- Not documented: the order of successive calls on one device, several devices, several
  outputs, functions returning nothing. Blocking only the last of N calls is not
  documented; JAX's pattern is a batch of one.
- Also advised: the first call compiles, so warm up or time it separately; put inputs on
  the device first (`jax.device_put(x).block_until_ready()`); compare at matched dtypes
  (JAX defaults to 32 bit).

JAX 0.12.1, CPU backend, from an earlier survey of this branch (not in the repository; no
GPU; its scripts were not kept, so these rows cannot be re-run here):

| case | result |
|---|---|
| same jitted function, 2/10/50 calls, one device, block on the last result | earlier call unfinished: 0 of 600 |
| one call, output sharded over 2 devices, 10 calls | 0 of 200 |
| calls alternating between 2 devices | earlier call unfinished: 86 of 200 |
| no `return`, one call timed alone | 0.007 ms, against 2.8 ms with `return` |
| the function returns a tuple | `block_until_ready(tuple)` waits for all |
| `jax.effects_barrier()` instead of a value | calls unfinished in 50 of 50 |

The calls were asynchronous (launch 0.06 ms, run about 3 ms), so earlier calls were still
running and the 0 counts mean something. In a long batch the dispatch queue pushes back
once full (50 queued calls took 79 ms to dispatch), so not blocking errs by about queue
depth ÷ `loops`: for the 3 ms function, 2.98 ms unblocked against 2.85 ms blocked. On
GPUs the launch queue pushes back too (§5).

### 2.5 pyperf and the sync

**Conclusion.** pyperf needs nothing from the sync. It sees one float per value, the
number `time_func(loops)` returns, and calibrates `loops` from that number alone. So:
- any sync style works, as long as the returned number includes the wait;
- the extra quantities (host time, device time, counts) cannot pass through pyperf and
  need another channel (plan §3.4);
- a sync in every call stays at full price whatever `loops` is; a per-batch sync shrinks
  as `loops` grows.

How pyperf 2.11.0 works (`_worker.py`, `_manager.py`; read): one worker calibrates.
`loops` starts at 1 and doubles while a batch's total is under `--min-time` (0.1 s).
Every other process runs that `loops`: one warmup batch, then the values. A value is the
batch total ÷ `loops`.

Evidence, from the earlier survey (JAX CPU, function of about 3 ms; no GPU):
- Sync style does not change calibration. No sync, one sync per batch, a sync in every
  call and an uncompiled function all calibrated to `loops=64` and gave 2.85 to 3.12 ms
  per call. The trace for a sync in every call:

  | `loops` | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
  |---|---|---|---|---|---|---|---|
  | batch total (ms) | 8.5 | 10.1 | 14.8 | 27.9 | 51.5 | 99.0 | 195 |

- Calibration is approximate. `loops` is a power of two, and near the boundary it flips
  (8192 in one run, 16384 in another). Early batches are slower per call (8.5 ms at
  `loops=1`, 3.0 ms at 64), so `loops` can land a factor of 2 off.
- A compile in the first call does not pin `loops` at 1; it lands in each process's
  warmup, which made that run noisier (±0.25 ms against ±0.02 ms; cause not
  investigated). A call longer than `--min-time` stops calibration at `loops=1`, where
  batch and call modes coincide (from the code, not run).
- On a function of about 12 µs the sync styles were indistinguishable (µs per call, three
  runs: no sync 12.0 to 13.3; one sync per batch 12.3 to 14.0; a sync in every call 11.0
  to 13.4; the spread between runs exceeds the difference). A real GPU sync is a round
  trip and could differ (untested).

### 2.6 Side by side

| | cupyx | torch `Timer` | `XPBenchmark` | this design |
|---|---|---|---|---|
| sync happens in | the loop | the clock function | the benchmarked function | the meters |
| sync style | CUDA events | global synchronize | per backend | whatever a meter does |
| runs | every call | every batch | every call | every batch, or every call (§5) |
| needs the return value | no | no | no | only a meter that wants it (JAX) |
| numbers per sample | 2 | 1 | 1 | as many as asked |
| clock pluggable | no | yes, one function | no | yes, any number of meters |
| devices | listed by the caller | the current one | one | one device clock per meter |

- `XPBenchmark`: a sync in the benchmark's code can be forgotten in one method; here it
  is declared once, beside the benchmark (§6). A benchmark that syncs inside its function
  works unchanged with the default loop and no meter.
- cupyx: host time and device time are two numbers of one sample, the device time from
  events. `docs/design/harness-adapter.md` §6.3 already maps them to paired `cpu-time`
  and `gpu-time`.
- torch: a synchronize before the batch (earlier work not counted) and one before the
  clock stops: `begin` and `wait`.
- JAX: the sync may need the function's value, so the loop hands every meter the last
  call's value. None of the three tools hands the value to timing code.

## 3. The design on one page

**The loop measures two numbers itself.**
- `wall-time`: a host stopwatch from before the first call until the work is done. pyperf
  stores and calibrates on it. Always measured; returned only if listed.
- `cpu-time`: the same stopwatch read right after the last call returns, before anything
  stops or waits: the time the host spent issuing the calls. With no `stop` or `wait` to
  run it is the same reading as `wall-time` and is reported equal to it (§4.5).

**Everything else comes from a meter**: a small object the benchmark declares, with up to
four methods the loop calls at fixed points:

```
begin   every meter, in list order                       (not timed)
------- the stopwatch starts ----------------------------------------------
calls   func(), `loops` times
------- cpu-time is read here (the loop's own number) ---------------------
stop    every meter, in reverse list order               quick, never blocks
wait    every meter, in reverse list order               blocks until done
------- the stopwatch stops: wall-time, what pyperf gets ------------------
read    every meter, in list order                       {quantity: number}
```

- `begin`: before the stopwatch. Drain earlier work, reset a counter, queue a device
  clock's start marker.
- `stop`: right after the last call, inside the stopwatch. Quick, never blocks: queue a
  device clock's end marker.
- `wait`: after every `stop`, inside the stopwatch. Block until the work is done. This
  makes `wall-time` cover device work. A meter that only waits is a *waiter*.
- `read`: after the stopwatch. Return `{quantity: number}`.

A meter has only the methods it needs. A CPU function needs none, and then the loop is
the branch's, instruction for instruction. Only the meters for quantities asked run,
except a meter that waits or reports nothing, which is always kept (§4.3). A quantity is
any name the user chooses, with a unit and direction its meter declares. The request is
`adapter.quantities` (exists; default `["wall-time"]`).

## 4. The meter contract

### 4.1 The class, and the loop that calls it

```python
class Meter:
    # An instance with at least one of begin, stop, wait, read.

    # What it reports; {} for a meter that only waits. Required with a read().
    quantities = {
        "gpu-time": {
            "unit": "s",
            "direction": "lower-is-better",
            "aggregate": "sum",
        },
    }

    # True for a device clock (events): it goes after every meter that has
    # a begin or a stop.
    clock = False

    # True: added when its quantity is asked for and nobody declared a meter
    # for it (peak-rss).
    auto = False

    # Optional: recorded with the result when the meter waits (§8).
    protocol = {}

    @classmethod
    def make(cls):
        # Meters benchx names: an instance, or None where the device is absent.
        ...

    def bind(self, call):
        # Once, at build: the function the loop calls, arguments bound.
        ...

    def begin(self):
        # Not timed. Returns a state (anything), handed to stop, wait, read.
        ...

    def stop(self, state, value):
        # Timed, right after the last call. `value` is the last call's result.
        ...

    def wait(self, state, value):
        # Timed, after every stop.
        ...

    def read(self, state, value):
        # After the stopwatch.
        return {"gpu-time": 0.0123}
```

The loop calls the methods at fixed points. Sketch (the real one is
`gpu-sync-mwe/proto.py`, `_metered`):

```python
# pyperf's time_func: returns the seconds for `loops` calls.
# A method a meter does not have is skipped at that point.
def run(loops):
    run.last = None
    gc.disable()

    states = [(m, m.begin()) for m in meters]   # not timed, in list order

    start = clock()
    for _ in range(loops - 1):
        func()
    value = func()                              # the last call's result
    host_time = clock() - start                 # cpu-time, if asked for

    for m, state in reversed(states):           # every stop first ...
        m.stop(state, value)
    for m, state in reversed(states):           # ... then every wait
        m.wait(state, value)
    wall_time = clock() - start                 # what pyperf gets

    run.last = value
    run.parts = {}
    for m, state in states:                     # in list order
        # A failing read costs only that meter's quantities.
        run.parts.update(m.read(state, value))
    gc.enable()
    return wall_time
```

`run.parts` is `{quantity: number}`, set after the stopwatch, with `run.errors`,
`run.last`, `run.units` (the declarations) and `run.meters`. The branch's loop has only
`run.last`; callers use `getattr` for the rest. Signature: `timed_loop(func, args=(),
timer=…, keep_gc=False, kwargs=None, meters=(), host=None, per_call=False)`; `host` names
the time before the wait (or `None`), `per_call` is the setting below.

### 4.2 Quantities, `stop` and `wait`

- **`unit`** is required. The schema takes any non-empty string; the design asks for UCUM
  (`benchmark-result-schema.md:223`): `s` for times, `By` for bytes, `1` for counts. The
  meter returns numbers already in that unit (the torch events meter multiplies
  milliseconds by `1e-3`); nothing is converted. A meter declaring a built-in name
  (`gpu-time`) with another unit or aggregate than the adapter's table is refused (`08`).
- **`direction`**: `lower-is-better` (default) or `higher-is-better`.
- **`aggregate`**: how a batch's calls combine under `meter_granularity="call"`. `"sum"`:
  a total, divided by the number of calls afterwards (times, counts). `"max"`: a peak.
  `"last"` (default): the last call's number (a number from the result). In a batch the
  loop reports the meter's number as it is (`run.parts`), so all three agree there
  (`10`); the adapter then divides `sum` quantities by the number of calls (plan §3.4
  step 5).
- **`stop` and `wait` are separate because their rules differ:**

  | | `stop` | `wait` |
  |---|---|---|
  | does | queues a device clock's end marker; never blocks | blocks until the work is done |
  | kept | with its quantities; dropped when none is asked | always: it decides what `wall-time` means |
  | runs | first, before anything blocks | after every `stop` |

  An end marker queued after a blocking wait would include whatever the wait did once the
  device was idle. `03`: a waiter that takes 3 ms more once the device is idle leaves
  `gpu-time − wall-time` at −3 ms (the 3 ms are in the wall time, not the device time),
  whether it is listed before the events meter (−3.14 ms) or after it (−3.06 ms). A
  mutation (a deliberate bug put in a copy of the loop) that runs the waits before the
  stops fails `03`.

  One meter can do both jobs: `benchx:torch-gpu` has `begin` (drain, queue the start
  marker), `stop` (end marker), `wait` (block) and `read` (`gpu-time`). It has a `wait`,
  so it is always kept (§4.3).

### 4.3 Which meters run: kept or dropped

`select` keeps a meter if it has a `wait` or no quantities, or if one of its quantities
is asked for, and drops the rest (`proto.py`, `_always`). Two requirements decide this:
1. Quantities nobody asked for are not computed (§1.6), so a meter whose quantities are
   not asked for is dropped.
2. `wall-time` must be right whatever is asked. A waiter reports no quantity, so dropping
   it by rule 1 would make `wall-time` depend on the request (the launch cost when only
   `wall-time` is listed). So a meter with a `wait`, or with no quantities (e.g. a
   `begin` that only drains the queue), is always kept.

With `bench.meters = ["benchx:torch-gpu", {"nfev": …}]`:

| `adapter.quantities` | what runs |
|---|---|
| `["wall-time"]` | `torch-gpu` (kept: it waits; it still records events and computes `gpu-time`, not returned). `nfev` function not called |
| `["wall-time", "nfev"]` | `torch-gpu` and the `nfev` function |
| `["wall-time", "gpu-time"]` | `torch-gpu`; `nfev` function not called |

Row 1 records two events per batch although `gpu-time` is not asked (+3 to 5 µs per
batch, §10); `benchx:torch-wait`, the waiter alone, avoids it (§6.1). A result function
not asked for is not called, and a meter with no `wait` is not built when its quantities
are not asked (`08`). A kept meter computes all its quantities when any is asked (its
`read` runs in full), so keep to one quantity per meter.

### 4.4 Order

The list the benchmark writes is the order; there is no second attribute. `begin` and
`read` run in list order; `stop` and `wait` in reverse; every `stop` before any `wait`.

- Where a `wait` stands does not matter (`03`, §4.2).
- A device clock goes **last** among the meters that have a `begin` or a `stop`, so it
  starts last and stops first. A meter sleeping 500 µs in its `begin` moves `gpu-time −
  wall-time` from −99 to +501 µs when listed after the GPU meter, not when listed before
  it (`03`).
- A meter that makes extra calls in its `read` (`tracemalloc`, §7.9) goes after meters
  whose readings it would disturb: with a counter after it, 5 evaluations read as 6
  (`08`). A `read` of any length is outside the stopwatch (`03`: 5 ms, not in the wall
  time).
- A dict of result functions (§7.4) expands in place: `[{"nfev": …}, "benchx:torch-gpu"]`
  and `["benchx:torch-gpu", {"nfev": …}]` differ (`08`).
- A meter added for a quantity nobody declared (`peak-rss`) goes first, outside the
  device clocks.

The loop does not check the order. `select` refuses what would give a silently wrong
`wall-time` or `gpu-time`: a device clock (`clock = True`) with no meter that waits in
the list (a clock with a `wait` of its own counts), or with a meter that has a `begin` or
a `stop` after it (another device clock may follow). A meter that only reads or waits may
follow. `08` checks:

| list | `select` |
|---|---|
| `[Gpu]` | accepted |
| `[a meter with a begin, Gpu]` | accepted |
| `[Gpu, a meter with a begin]` | refused |
| `[Events, Block]` (separate meters) | accepted |
| `[Events, Wait]` | refused: the waiter's `begin` would start inside the bracket |

### 4.5 `cpu-time`

The loop's own: the time from the first call to the end of the last, read before any
`stop` or `wait`. Stored only when asked.

- **Nothing to stop or wait for:** `cpu-time` and `wall-time` are one reading, and
  `cpu-time` is reported equal to `wall-time` (§9.8), so a suite mixing CPU-only and
  device benchmarks has it for every case. `03`: with no meters and `cpu-time` asked,
  `parts` is `{"cpu-time": wall}` (the metered loop with no meters runs, §5). Otherwise
  they differ by the time spent in the `stop` and `wait` methods: for a 2 ms CPU function
  with a `wait` that does nothing, 5 calls, 10.297 and 10.298 ms (1 µs apart); with a
  `stop` that takes 3 ms, 3.06 ms apart (`03`). For a device function still running when
  the call returns, by the device's remaining time.
- **Against cupyx's `cpu_times`** ("delta of the host-side performance counter
  (`time.perf_counter`) between each repeat step"): the same number with
  `meter_granularity="call"` (`11`, one call per batch: 3.07 and 3.07 ms); with `"batch"`
  it grows with `loops` on an asynchronous backend (§5).
- **Not process CPU time**, which is what Google Benchmark's `cpu_time` and the schema's
  Appendix A `cpu-time` mean. The schema says "distinct measurement semantics require
  distinct names", so keeping `cpu-time` for the host clock is a known cost: the docs
  must say it is the host clock before the wait, and a result's protocol names its
  harness (`runner.py:531`) so the meanings do not mix in one series. Process CPU time is
  a user meter with another name (§7.2).

### 4.6 Refusals and errors

Refused when the loop is built (`08`, `03`):
- a meter with none of the four methods (a bare `device.synchronize`, a misspelled
  `begn`): it would time launches only;
- a class where an instance is meant (it would fail at the first batch, in the worker);
- a `read` with no `quantities`; a quantity with no unit;
- a quantity named `wall-time` or `cpu-time` (the loop's own, refused even when the host
  time is not asked), or reported twice.

Errors:
- An error in `read` is an error of that meter's quantities only: the batch and
  `wall-time` stand, and the row says `{"nfev": "AttributeError: …"}` (`04`, real
  pyperf). So is a `read` that reports an undeclared name, omits a declared one, or
  returns a non-finite or non-number (NaN, infinity, a string, a bool; `08`). A numpy
  scalar becomes a Python number (the results file is JSON).
- An error in `begin`, `stop` or `wait` is the case's.
- There is no teardown method: a meter that starts something global in `begin` must not
  leave it started when a batch fails (`tracemalloc` starts it in `read`).

### 4.7 Smaller rules

- `bind(call)`: a meter that must call the function again gets the loop's own callable,
  so it works with `params` in every harness (`08`, `09`).
- The metered loop sets `run.last = None` before the `begin` methods (`run.last` is the
  last call's result; the pytest fixture returns it). The branch's loop keeps the
  previous batch's result until the next batch ends, which would add its size to the next
  batch's peak: a function returning 50 MB reports about 63 MB in every batch (`07`);
  without the reset, about 64, 114, 114 MB (a mutation; `07` fails).
- The garbage collector is off from before the `begin` methods until after the `read`
  methods, and restored after, as in the branch's loop (`08`).
- A meter has no granularity of its own: the setting's applies (§5).

## 5. Per call or per batch

The loop of §4.1 comes in three paths, chosen once at build:
- **No meters, `"batch"`:** the branch's loop (`01`: same `co_code`, exception table,
  constants, names, free variables; a call with no arguments hands the function itself to
  the loop, not a partial). If `cpu-time` is asked, the metered loop runs with no meters
  and reports it equal to `wall-time` (`03`).
- **Meters, `"batch"`:** `begin`s, the calls, one clock read, `stop`s and `wait`s if any,
  `read`s. With neither `stop` nor `wait`, the wall time is that first read: a result or
  memory meter adds nothing inside the stopwatch. A `stop` without a `wait` is inside it.
- **Meters, `"call"`:** `loops` batches of one, combined by each quantity's `aggregate`
  (`10`; four deliberate bugs in the combining each fail `10`, see the README). A case
  with no meters also runs as batches of one, so `wall-time` does not depend on which
  quantities were asked (`08` counts two clock reads per call; `03` counts 2 of each
  method per batch and 20 for 10 calls with `per_call=True`).

### The setting `adapter.precision.meter_granularity`

One setting for all meters: `"batch"` (default) or `"call"`. To be documented in
`docs/benchx.md` next to `gc`.

| | `"batch"` (default) | `"call"` |
|---|---|---|
| methods run | once per batch of `loops` calls | around every call |
| `wall-time` | one wait per batch: its cost shrinks as `loops` grows | every call includes its own wait and reads |
| `cpu-time` | time to issue the batch's calls ÷ `loops`; the queue is not drained between calls, so on an asynchronous backend it grows with `loops` | time to issue one call from an empty queue: cupyx's `cpu_times` |
| `gpu-time` | events around the batch: includes gaps between kernels | events around each call, summed |
| a peak (`peak-rss`, `gpu-peak-memory`) | the peak over the batch | the largest of the calls' peaks |
| a number from the result | the last call's | the last call's |
| cost | methods once per batch | methods and a clock read per call (§10) |
| use it when | default; short functions | an asynchronous backend where the queue matters (JAX); several devices; `cpu-time` must not depend on `loops` |

Why JAX needs the choice (`06`; JAX CPU, jitted 1500×1500 matmul, ms per call, one run;
the pattern held over four runs, values vary up to 10%):

| `loops` | 1 | 10 | 50 | 200 |
|---|---|---|---|---|
| `"batch"`: cpu-time / wall | 0.054 / 3.29 | 0.016 / 2.95 | 1.09 / 2.99 | 2.46 / 2.92 |
| `"call"`: cpu-time / wall | 0.056 / 2.87 | 0.056 / 2.90 | 0.055 / 2.92 | 0.055 / 2.92 |

In a batch the dispatch queue fills and later calls wait for room, so `cpu-time` grows
from 2% to 84% of `wall` with `loops`; per call it is 0.055 ms at every `loops`. For a 3
ms function the wait in every call did not show in `wall` (2.8 to 3.3 ms per call in both
modes, one outlier at 4.6 ms); for a few µs it is untested.

On a GPU (2× RTX 2060, `g03`: a 320 µs kernel; launching one takes 12 µs with torch and
18 µs with cupy), `cpu-time` per call in µs, with `cpu-time`/`wall` in brackets once the
queue is full:

| `loops` | 1 | 10 | 100 | 1000 | 3000 |
|---|---|---|---|---|---|
| torch, batch | 18.1 | 13.2 | 12.4 | 155.9 (0.49) | 265.3 (0.83) |
| cupy, batch | 27.8 | 18.5 | 18.7 | 152.3 (0.49) | 168.6 (0.83) |
| torch, per call | 17.3 | 14.0 | 13.7 | 13.4 | |
| cupy, per call | 23.3 | 32.4 | 20.9 | 19.5 | |

Once the launch queue is full the host launches at the GPU's pace. The torch figures at
1000 and 3000 imply a queue of about 530 launches (derived from `cpu-time`, not measured
directly). Per call is not free: with cupy `wall-time` per call was 1.40 to 1.63 ms at
`loops` 10 to 1000 for this kernel (0.31 to 0.42 ms in a batch), see §11.

JAX on the GPU (`g05`, a jitted 1794×1794 matmul of 2.8 ms), `cpu-time`/`wall` in ms per
call: in a batch 0.105/2.20, 0.076/2.13, 0.756/2.11 and 2.90/3.46 at `loops` 1, 10, 50,
200; per call 0.1 ms (one outlier at 4.1 ms of `wall`).

Blocking the last result (`g05`): 0 of 20, 180 and 980 earlier results unfinished with 2,
10 and 50 calls on one GPU; 23 of 180 with calls alternating between two GPUs (the CPU
survey, §2.4: 86 of 200).

So the caveats hold on a GPU. In `"batch"` the JAX meter blocks on the last result only:
that waits for all earlier calls on one device, not across two; JAX does not document it.
The docs tell a JAX user to set `"call"` for `cpu-time` or several devices. torch and
cupy meters have the same caveat for `cpu-time` in `"batch"`: it depends on `loops` once
the queue is full.

Exceptions: an asv benchmark with a `setup` method (default `setup_scope="call"`) already
makes every call its own batch, as does pytest-benchmark's `pedantic(setup=…)`. asv's
`timer` attribute replaces the clock for the whole loop: with a CPU-time clock the wait
is not in `wall`, so a benchmark with meters needs a wall clock.

## 6. Naming and declaring meters

### 6.1 What an item of `meters` is

`meters` is the only attribute. An item is one of:
- an **instance** of a meter class;
- the **string name of one specific meter** benchx defines, prefixed `benchx:`;
- a **dict of result functions**, `{"nfev": lambda res: res.nfev}`: one meter per name,
  expanded in place.

No backend bundles (`meters="torch"`, `meters=[torch]`): one library has several meters.
Any other string (a bundle, an unprefixed name, a typo) is refused with the list of known
names (`08`). `meters` may also be a function of the case's arguments returning the list
(§7.10).

Three ways to define a quantity, least code first:
1. **A function of the result** (§7.4). One meter per name, so `residual` is not computed
   when only `nfev` is asked (`08`). Read after the stopwatch from the last call's
   result; unit `1`; `aggregate` `"last"`.
2. **A meter class**, for a counter, a system reading, a device. E.g. evaluations counted
   by the objective itself (`08`: ten calls of three give 30, divided to 3 per call
   because the meter says `aggregate: "sum"`), or `tracemalloc` (§7.9).
3. **A meter benchx defines, by name.** Provisional names; each a class with `quantities`
   as a class attribute and a `make()`:

   | name | methods | reports |
   |---|---|---|
   | `benchx:torch-gpu` | `begin`: `torch.accelerator.synchronize()`, then record a `torch.Event(enable_timing=True)`; `stop`: record another; `wait`: `torch.accelerator.synchronize()`; `read`: `elapsed_time` ms × 1e-3 | `gpu-time` |
   | `benchx:torch-wait` | `begin` and `wait`: `torch.accelerator.synchronize()` (no events) | nothing |
   | `benchx:torch-peak-memory` | `begin`: `reset_peak_memory_stats`; `read`: `max_memory_allocated` | `gpu-peak-memory` |
   | `benchx:cupy-gpu`, `benchx:cupy-wait` | the same with cupy's stream and events | `gpu-time`, nothing |
   | `benchx:jax-wait` | `wait`: `jax.block_until_ready(value)`; raises if the value is `None` | nothing |
   | `benchx:peak-rss` | `begin` and `read` of the kernel's peak-RSS mark (Linux); `auto` | `peak-rss` |

   - Names resolve in a static registry, so listing reads each meter's `quantities`
     without importing the library (the classes import it in their methods).
   - `select` builds only the meters it keeps (`08`: a meter with no `wait`,
     `benchx:fake-events`, is not built when its quantity is not asked).
   - A meter whose device is absent (`make()` gives `None`) builds to nothing and its
     quantity has no provider.
   - `05` checks that the torch, cupy and JAX names used exist. The meters are not in
     `src/`; scripts that ran on a GPU are in `gpu-sync-mwe/gpu` (§11).
   - There is no name for events alone: without a wait `wall-time` would be launches only
     (§4.4).

A quantity with no declared meter is looked up among registry meters with `auto = True`.
The prototype has `peak-rss` (Linux, absolute: the interpreter's memory is in it): the
kernel's peak-RSS mark, reset before the batch and read after it
(`/proc/self/clear_refs`, `VmHWM`), both outside the stopwatch (§10). Where the mark
cannot be reset the meter builds to nothing and the quantity is not applicable. Declaring
`"benchx:peak-rss"` gives the same meter at that position.

### 6.2 Where a user declares and requests

In the first version meters are declared statically, once, in the benchmark: quantities
are collected when the suite is listed, before anything runs (plan §3.5). A function of
the parameters (row 1) covers a choice per variant that depends only on the parameter
values. A choice made in asv's `setup()` or a pytest test body is a follow-up that this
design allows (§9.2, §7.11).

| who | declares | requests |
|---|---|---|
| function benchmark (pyperf adapter) | `bench_x.meters = [...]`, or a function of the case's arguments returning the list | `adapter.quantities` in the config, or `--quantity` |
| asv class | `meters` on the method, class or module, like `timer`; a value or a function of the parameters | same |
| pytest test | `@pytest.mark.benchx(meters=[...])` (a list, or a function of the parameters), per parametrization with `pytest.param(..., marks=...)` | same |
| code calling the loop | `timed_loop(func, args, meters=select(...), host="cpu-time", per_call=…)` | its own `want` |

Helpers returning the usual list for a library, and meters from other packages, are not
in this design (§9.1).

### 6.3 What to declare for what you want

| you want | the benchmark declares | `adapter.quantities` | what runs |
|---|---|---|---|
| wall time + memory, no sync | nothing | `["wall-time", "peak-rss"]` | `peak-rss` meter; no waiter, nothing added inside the stopwatch (`07`) |
| CPU time + GPU time | `.meters = ["benchx:torch-gpu"]` | `["cpu-time", "gpu-time"]` | the GPU meter, and the loop's host time |
| wall time + evaluations | `.meters = [{"nfev": …}]` | `["wall-time", "nfev"]` | one result meter, no waiter |
| wall time, correct on a GPU | `.meters = ["benchx:torch-gpu"]`, or `["benchx:torch-wait"]` for no events | `["wall-time"]` | `torch-gpu` still records events (`gpu-time` computed, not returned); `torch-wait` does not |
| everything | all of the above | all the names | each meter once |

## 7. Examples

"Fake device" numbers come from `gpu-sync-mwe/fakedev.py`: a thread that runs queued
sleeps as kernels and stamps events when it reaches them. It stands in for the mechanics,
not for a GPU. The torch, cupy and JAX meters of this section ran on a GPU as scripts
(`gpu-sync-mwe/gpu`, §11); the code shown is a sketch of them, not the script text, and
none of it is in `src/`.

### 7.1 A pure CPU numpy job: no meter

```python
def bench_sort():
    return np.sort(data)
```

`wall-time` from the branch's loop (`01`); no wait, because numpy is done when the call
returns. The loop, minimally:

```python
def run(loops):
    start = perf_counter()
    for _ in range(loops):
        func()
    return perf_counter() - start
```

The real loop (`benchx_params.py:37-69`) also turns the garbage collector off, keeps the
last result in `run.last`, and binds the arguments once.

### 7.2 Process CPU time, for a CPU function

A CPU function needs no meter for `wall-time` or `cpu-time`: the loop gives both. This
meter adds a different quantity, the CPU seconds the process used
(`time.process_time()`). It is below `wall-time` when the function sleeps or waits, and
above it when the function uses several threads. It is also the smallest useful meter:
`begin` and `read`, no `stop`, no `wait` (`12`).

```python
class ProcessCpuTime:
    quantities = {"process-cpu-time": {"unit": "s", "aggregate": "sum"}}

    def begin(self):
        # Before the stopwatch.
        return time.process_time()

    def read(self, state, value):
        # After the stopwatch.
        return {"process-cpu-time": time.process_time() - state}

bench_sort.meters = [ProcessCpuTime()]
```

5 calls: a function sleeping 20 ms per call gives `wall-time` 100.3 ms and
`process-cpu-time` 0.1 ms; sorting 2 million numbers gives about 103 to 109 ms for both
(several runs); a multithreaded 2000×2000 matmul on this 64-core machine gives
`wall-time` 80 to 90 ms and `process-cpu-time` 5.1 to 5.7 s (3 calls, two runs). The name
is `process-cpu-time` because `cpu-time` is the loop's (§4.5).

### 7.3 Peak memory: nothing declared

```
adapter.quantities = ["wall-time", "peak-rss"]
```

The benchmark is unchanged; benchx adds the `peak-rss` meter (§6.1). In `07`, a real
process: 112.5 MB after a function touched 100 MB, 12.9 MB for a no-op (the whole
interpreter's peak); the mark resets between batches; a returned 50 MB array is not held
into the next batch.

### 7.4 A number the function returns: `nfev`

```python
def bench_minimize():
    return minimize(rosen, x0)          # an OptimizeResult

bench_minimize.meters = [
    {
        "nfev": lambda res: res.nfev,
        "residual": lambda res: abs(res.fun),
    },
]
```

Request `["wall-time", "nfev"]`: `residual` is not computed. Read after the stopwatch
from the last call's result (`08`: a function returning 5, 4, 3, 2, 1 gives 1); unit `1`.

### 7.5 A GPU-only function: a meter that waits

Without a meter the stopwatch stops when the function returns, with the work only queued.
Fake device, 10 launches of 2 ms (20 ms of work): no meter, `run(10)` returns 0.03 to
0.06 ms; with the waiting meter 20.7 to 22.6 ms (`03`, ranges over several runs).

```python
class WaitForGpu:                       # benchx:torch-wait
    quantities = {}                     # reports no number

    def begin(self):
        # Before the stopwatch: finish earlier work so it isn't counted.
        torch.accelerator.synchronize()

    def wait(self, state, value):
        # After the last call, before the stopwatch stops:
        # block until this batch's work is done.
        torch.accelerator.synchronize()
```

`begin` keeps earlier queued work out of the batch: with 50 ms queued before, a
value-blocking batch (no `begin`) returned 70.8 to 72.2 ms, a batch with the waiter's
`begin` 20.6 to 21.9 ms (`03`, ranges). A JAX benchmark must block its inputs in `setup`;
the JAX meter is the same with `jax.block_until_ready(value)` as `wait`
(`benchx:jax-wait`). A GPU function with no such meter is timed as launches only, for
`wall-time` and `cpu-time` alike (§9.9).

### 7.6 A function that uses both CPU and GPU

`wall-time` only: a meter that waits (`benchx:torch-wait`, or `benchx:torch-gpu`, which
also records events). The CPU part runs inside the stopwatch anyway; `wait` extends it
over the GPU part.

CPU and GPU time separately: `cpu-time` needs no meter. `gpu-time` needs a marker in the
GPU's queue before the batch and another after it. One meter does that and the waiting (a
sketch of the class in `gpu/gpu_common.py`, which ran on a GPU, §11):

```python
class TorchGpu:                         # benchx:torch-gpu
    quantities = {"gpu-time": {"unit": "s", "aggregate": "sum"}}

    # A device clock: `select` refuses a begin or a stop listed after it.
    clock = True

    def begin(self):
        # Before the stopwatch: finish earlier work so it isn't counted,
        # then queue the start marker.
        torch.accelerator.synchronize()
        start = torch.Event(enable_timing=True)
        start.record()
        return [start]

    def stop(self, state, value):
        # Right after the last call: queue the end marker, don't block.
        end = torch.Event(enable_timing=True)
        end.record()
        state.append(end)

    def wait(self, state, value):
        # After the stop: block until this batch's work is done.
        torch.accelerator.synchronize()

    def read(self, state, value):
        # After the stopwatch.
        start, end = state
        milliseconds = start.elapsed_time(end)
        return {"gpu-time": milliseconds * 1e-3}

bench.meters = [TorchGpu()]             # or the name "benchx:torch-gpu"
```

Fake device (`11`: cupyx's recipe, copied from `_time.py:199-226`, and ours, one call at
a time; medians of 20 calls, four runs, ranges), a function with 3 ms of host work and a
2 ms kernel:

| function | cupyx `cpu_time` | cupyx `gpu_time` | ours `cpu-time` | ours `gpu-time` | ours `wall-time` |
|---|---|---|---|---|---|
| host work, then kernel | 3.07 ms | 5.13 to 5.19 ms | 3.07 ms | 5.13 to 5.19 ms | 5.16 to 5.23 ms |
| kernel, then host work while it runs | 3.06 ms | 3.07 to 3.10 ms | 3.06 to 3.07 ms | 3.07 to 3.10 ms | 3.09 to 3.14 ms |

- Our `cpu-time` and `gpu-time` equal cupyx's: no synchronization cupyx has is missing.
  Our `wall-time` is 0.03 to 0.04 ms above `gpu-time` (event record and wake-up; the
  check's pass threshold is 0.3 ms).
- **Neither number is "time spent computing on the GPU".** `gpu-time` spans the two
  markers, so it includes the GPU idling while the CPU part runs: 5 ms in row 1, not 2
  ms. cupyx's `gpu_time` is the same. On a real GPU (`g02`, second run) the same holds:
  with 3 ms of busy host work before a 2 ms kernel, `gpu-time` and `wall-time` were 4.79
  and 4.79 ms (torch) and 4.90 and 4.90 ms (cupy), and the cupyx recipe's `gpu_time` 4.81
  and 4.82 ms. Equality with the end-to-end time also needs the work on the stream the
  events use (other streams or devices are not covered), and events that are stamped when
  recorded; on torch they were not always (§11, `g09`).

### 7.7 JAX

```python
def bench_matmul():
    # Return the result: the meter blocks on it.
    return jitted_matmul(x, y)

bench_matmul.meters = ["benchx:jax-wait"]
```

`benchx:jax-wait` raises when the function returns `None`: with no value it would block
on nothing and time dispatch only (0.007 ms against 2.8 ms, §2.4). A function that blocks
internally also returns `None`, so a user's own meter may choose otherwise. JAX has no
device clock: only `cpu-time` and `wall-time`. For `cpu-time`, or calls over several
devices, set `meter_granularity = "call"` (§5, `06`).

### 7.8 A minimizer: `nfev`, CPU time and GPU time

An optimizer whose objective runs on the GPU. The benchmark returns the result object,
which has `nfev`:

```python
import torch
from scipy.optimize import minimize

def objective(x):                       # scipy hands in a numpy array
    t = torch.as_tensor(x, device="cuda")
    # .item() copies to the host: this call blocks.
    return ((t - 3) ** 2).sum().item()

def bench_minimize():
    # An OptimizeResult, which has .nfev.
    return minimize(objective, x0, method="L-BFGS-B")

bench_minimize.meters = [
    "benchx:torch-gpu",
    {"nfev": lambda res: res.nfev},
]
# config: adapter.quantities = ["wall-time", "cpu-time", "gpu-time", "nfev"]
```

(This code has not run as written. `g06` ran the same shape on a GPU, with scipy's
L-BFGS-B and a least-squares objective (§11). Order per §4.4: the device clock first; the
dict meter only reads, so it may follow.)

The same shape on the fake device, `13`: two minimizers on one objective (2 ms kernel per
evaluation), declared with `benchx:fake-gpu`. Four runs gave host-driven `wall-time` 12.6
to 13.0 ms and device-side 20.9 to 21.3 ms. One run:

| minimizer | wall-time | cpu-time | gpu-time | nfev |
|---|---|---|---|---|
| host-driven: needs each objective value on the host, so it blocks on every evaluation itself; 1 ms host work per iteration | 12.63 ms | 12.59 ms | 12.60 ms | 4 |
| device-side: queues 10 evaluations, reads nothing back; 0.2 ms host work each | 20.93 ms | 2.61 ms | 20.90 ms | 10 |

- A host-driven optimizer (what scipy does with a GPU objective) blocks inside the
  function, so the final wait has nothing left: `cpu-time` and `gpu-time` are almost all
  of `wall-time` (the markers bracket the call, including the GPU's idle time while the
  host works).
- A loop that stays on the device returns once the work is queued: `cpu-time` is the
  host's 2.6 ms; `wall-time` and `gpu-time` are the 21 ms of device work.
- `nfev` is the last call's number: 3 calls in a batch still give 4, not 12 (`13`). With
  `["wall-time", "nfev"]` `torch-gpu` still runs (it waits) and the `nfev` function is
  called; result functions not asked for are not (`08`).

### 7.9 Python allocations with `tracemalloc`

pyperf's practice (`_worker.py:361-376`, `_manager.py:66-67`; read): `--tracemalloc` is a
separate pyperf invocation whose values are replaced by the peak in bytes, because
tracing slows every allocation. A meter cannot start a worker, so it keeps the rule that
matters, nothing traced while a batch is timed, and calls the function once more after
the stopwatch, traced, through the callable the loop gives it (`bind`):

```python
class TracedPeak:
    # Simplified: `09` also refuses to start when tracemalloc is already
    # tracing, and declares a `protocol`.
    quantities = {
        "traced-peak": {
            "unit": "By",
            "direction": "lower-is-better",
            "aggregate": "max",
        },
    }

    def bind(self, call):
        self.func = call

    def read(self, state, value):
        tracemalloc.start()
        try:
            self.func()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        if not peak:
            raise RuntimeError(
                "tracemalloc didn't trace any Python memory allocation"
            )
        return {"traced-peak": peak}

bench_sort.meters = [TracedPeak()]
# request: adapter.quantities = ["wall-time", "traced-peak"]
```

`09` checks: no timed call is traced, the extra one is; the peak follows the allocation
(1 MB gives 1.00 MB, 20 MB gives 20.00 MB, a function with arguments 3.00 MB); the traced
call is not in the wall time (4.26 ms against 4.10 ms); no allocation is an error.
Limits: the function must be callable again (state `setup_scope="call"` consumed is
gone); the peak is one call's, where pyperf's is the worker's. pyperf's own flag is
unusable here: it replaces timings by bytes, and the adapter maps only seconds to
`wall-time` (`pyperf.py:611-613`).

### 7.10 One benchmark over several backends

```python
bench.meters = lambda backend, n: (
    [] if backend == "numpy" else ["benchx:torch-gpu"]
)
```

A function of the case's arguments returns the list per parameter combination (`08`).
Without it every combination gets the same list, and on a machine with an accelerator the
`numpy` cases would also build events and a device synchronize and report a `gpu-time`
from an idle stream.

### 7.11 Choosing the meters per variant at run time (follow-up, not implemented)

The first version covers a choice that depends only on the parameter values (§6.2,
§7.10). This is for a choice made in code that runs with the variant. The offer is
static; the variant picks from it when it runs (§9.2). The attribute name is provisional.

```python
# pytest-benchmark: one test, two backends
@pytest.mark.benchx(meters=["benchx:torch-gpu", "benchx:cupy-gpu"])  # the offer
@pytest.mark.parametrize("backend", ["torch", "cupy"])
def test_matmul(benchmark, backend):
    # this variant's choice, a subset of the offer
    benchmark.chosen_meters = [f"benchx:{backend}-gpu"]
    benchmark(matmul, backend)
```

```python
# asv
class MatMul:
    params = ["torch", "cupy"]
    meters = ["benchx:torch-gpu", "benchx:cupy-gpu"]    # the offer

    def setup(self, backend):
        # this variant's choice, a subset of the offer
        self.chosen_meters = [f"benchx:{backend}-gpu"]
```

Listing sees the offer, so both variants declare `gpu-time` (and the request is checked)
before anything runs. The `torch` variant runs `torch-gpu`, the `cupy` variant
`cupy-gpu`. A choice outside the offer, or a typo, fails that case with the offer in the
message. With asv's default `setup_scope="call"` the `MatMul` benchmark is per call
anyway (plan §3.9).

## 8. A result must say what it measured

A waiter changes what `wall-time` means (it now includes the wait) without changing the
function's source, so the benchmark's version (a hash of its source) does not change.

- **In the result's protocol:** what changes `wall-time`, and only that: the meters that
  wait (a `wait` or no quantities), by class and `protocol` dict (e.g.
  `{"synchronization": "device", "timer": "torch-events"}` for `benchx:torch-gpu`). A
  revision with a waiter against one without then differs in `wall-time`'s protocol, and
  the comparison treats them as not comparable on `wall-time`: they measure different
  things.
- **Not in it:** read-only meters (a result number, a counter, memory). They add nothing
  inside the stopwatch, and listing them would make `wall-time`'s protocol depend on the
  request (`["wall-time"]` against `["wall-time", "nfev"]`) and fail the `sides-agree`
  check.
- **Provenance:** the meter that produced each quantity (class, version, `protocol`) goes
  in that result's provenance, where a change is visible without splitting the series.
  Editing `lambda r: r.nfev` to `r.njev` continues the `nfev` series with a note (§9.7).
- `meter_granularity` is in the applied protocol only for `"call"`: existing series do
  not split.
- A quantity's name and unit are fixed once used (`benchmark-result-schema.md:100`).

Mechanics: plan §3.7.

Not covered: which GPU was used (§9.5).

## 9. Decisions and open questions

### Decided

| | decision |
|---|---|
| request | `adapter.quantities` (exists; default `["wall-time"]`); `wall-time` always measured, returned only if listed |
| `cpu-time` | the name stays (§4.5): cupyx's `cpu_times` under `meter_granularity="call"`; in a batch the host time of `loops` calls back to back |
| `cpu-time`, nothing to `stop` or `wait` for | reported equal to `wall-time` whenever asked: same reading, no extra clock read (§4.5, §9.8) |
| memory | `peak-rss` in the timing pass, absolute, interpreter included (about 13 MB for a no-op, `07`); a `tracemalloc` meter as an example (§7.9) |
| a number from the result | the last call's only |
| per call or per batch | one setting for all meters, `adapter.precision.meter_granularity`, documented (§5) |
| the request reaches the worker | `run_case` gets a `quantities` keyword (plan §3.3) |
| one attribute | `meters` only; its list is the order (§4.4) |
| the methods | `begin`, `stop`, `wait`, `read`, `bind`; `stop` quick and never blocking, `wait` blocking; a meter with a `wait` or no quantities is always kept; every `stop` before any `wait`; no `waits` attribute (§4.2, §4.3) |
| user-invented names | declared once, in the benchmark, statically; collected when the suite is listed |
| meters per variant, chosen at run time | not in the first version; a follow-up is designed: the meters are offered statically and a variant chooses among them at run time (§9.2, §7.11) |
| declaring a meter | low-level API only: an instance, or the `benchx:` name of one specific meter; no backend bundles (§6.1) |
| the listers | each prints one more field, `quantities`, per case (a benchmark's `meters` may depend on the parameters; plan §3.5) |
| units | each quantity declares unit and direction; the meter's numbers are already in that unit (§4.2) |

### Provisionally decided: needs discussion

| § | decision | to discuss |
|---|---|---|
| 9.6 | a revision that predates the `meters` declaration runs without that quantity, with a warning | whether refusing its run serves better; the new side reports the quantity and the comparison has nothing to compare |
| 9.7 | a changed meter continues its quantity's series, with a note in provenance | whether a change of what `nfev` or `gpu-time` is computed from must split the series (needs a per-quantity protocol: a runner change) |

### Open: needs an answer

| § | question | lean |
|---|---|---|
| 9.1 | helpers returning the usual list for a library, and named meters from other packages: now, or later? | later |
| 9.3-9.5 | calibrating on `wall`; a project-wide default; several devices and which GPU | leave |
| 9.9 | a GPU function with no waiting meter is timed as launches only, silently: document it, or warn at listing? | document it |

### The questions in detail

- **9.1** Not here: a helper returning `["benchx:torch-gpu"]` for the library in use, and
  meters from other packages (e.g. an entry-point group, with the package's name as
  prefix instead of `benchx`). Both can be added without changing the low-level API.
- **9.2 Meters chosen per variant at run time (not in the first version; designed as a
  follow-up).** The first version covers a choice that depends only on the parameter
  values: a function of the parameters (asv, pyperf; §6.2, §7.10) or, in pytest, a marker
  on each `pytest.param`. It does not cover a choice made in code that runs with the
  variant: after a fixture is built, after `setup()` has looked at the device, or one
  line of the test body in place of a marker on every parametrization. Quantities must be
  known at listing (the results of a case that errors, is skipped or times out still
  carry a unit, and a misspelled quantity is refused before any case runs), while such a
  choice is known only at run time. The follow-up splits the declaration in two:
  - the **offer**, static, read at listing: today's `meters`, now "the meters any variant
    may use". Listing reads their quantities, so units, the request check and the
    declarations of results stay as they are;
  - the **choice**, at run time, before the loop is built: a subset of the offer, set in
    asv's `setup()` or, in pytest, in the test body before `benchmark(...)`
    (`chosen_meters`; the name is provisional). With no choice, the whole offer runs, as
    in the first version.

  Rules:
  - A choice outside the offer is an error of that case, naming the offer, before any
    batch. A choice item matches the offer by its `benchx:` name, an instance by its
    class, a dict meter by its quantity names.
  - A quantity offered but not produced by the variant is `skipped` with
    `harness.not-applicable` (plan §3.8). So that it is not mistaken for a lost file,
    `benchx_meters` is set whenever meters are offered, even for an empty choice (plan
    §3.11).
  - Two offered meters may report one quantity if they declare it identically; the
    refusal of a quantity reported twice (§4.6) then applies to the chosen meters.
  - Every worker runs `setup()` or the test body again, so workers could choose
    differently. The adapter compares the meters described in each run's metadata, and a
    case whose workers chose differently is an error.
  - The result's protocol and provenance describe the meters that ran (§8).
  - Each adapter builds its loop after the point where a variant can decide: asv after
    `setup()` (`time_func`, `asv_runtime.py:228-260`), pytest at the `benchmark(...)`
    call (`pytest_runtime.py:175`). Under asv's default `setup_scope="call"` `setup` runs
    before every call, so such a benchmark is per call anyway (plan §3.9), but the loop
    is built once and only the first choice counts.

  What the first version keeps so that this fits is in plan §3.11.
- **9.3** `loops` comes from the time to completion, as with pyperf today. Appendix B
  also describes `target: max(cpu-time, gpu-time)`; not needed here. With only non-time
  quantities listed, calibration still runs on `wall`.
- **9.4** A project-wide default for meters (`adapter.meters` in the config, a work-order
  field) changes two schemas; not here. The `accel.sync` environment check
  (`runner-schema.md:120`) would record, not enforce (`benchmark-environments.md:185`
  says synchronization belongs to the harness, which this design does).
- **9.5** One device clock per meter. cupyx's `devices=` list needs one meter per device,
  named by `resource_selection`. Which GPU ran is not recorded: `CUDA_VISIBLE_DEVICES` is
  allowlisted (`snapshot.py`), recorded under `environment.system.process.environment`
  and matched by the identity policy (only the paths at `identity.py:18-30` are ignored),
  so runs selecting different devices through it are already different series; but the
  policy ignores `/coordinates/environment/system/gpu` (`identity.py:26`), so filling
  `environment.system.gpu` would not split series either. Only `resource_selection`
  (`benchmark-environments.md:80`) would. Recording the GPU is a prerequisite for
  comparing `gpu-time` across machines.
- **9.6 (provisionally (b))** `bx compare` runs each side's own copy of the suite, one
  after the other, each listing its suite inside its own `runner.run`
  (`session.py:306-315`, `runner.py:449`); nothing is shared. So a side without a
  declaration has no unit for a `skipped` result, and "refuse only if no side declares
  the name" cannot be decided at the first side. A baseline older than the `meters` line
  either (a) refuses its run when the request names a user quantity it does not declare,
  or (b) runs without that quantity, with a warning and no result for it. (b): the new
  side reports `nfev`, the old side `wall-time`, and the comparison has nothing to
  compare for `nfev`, which is true. The name check now fires after the target is
  resolved and the suite listed (`session.py:256-260`, `cli.py:1046`): later than the
  static one, but before any case runs.
- **9.7 (provisionally)** Only waiting meters are in the protocol (§8), so changing what
  `nfev` or `gpu-time` is computed from does not split its series; the producing meter is
  in provenance. Alternatives: every producing meter in the protocol (makes `wall-time`'s
  protocol depend on the request and fails the `sides-agree` check), or a per-quantity
  protocol (a runner change). Provisionally the note suffices.
- **9.8 (decided: reported equal to `wall-time`)** `cpu-time` with nothing to `stop` or
  `wait` for is the same reading as `wall-time` (§4.5). Reported whenever asked: no extra
  clock read, one rule ("asked, so returned"), and a suite mixing CPU-only and device
  benchmarks has it for every case, so numpy and torch compare. Not chosen: producing
  nothing, so a request is `skipped` with `harness.not-applicable`.
- **9.9 A GPU function declared with no waiting meter.** The loop cannot tell a function
  uses a GPU. With no waiter, `wall-time` and `cpu-time` are both the launch cost: fake
  device, 10 launches of 2 ms (20 ms of work), 0.03 ms for both without a waiter,
  `wall-time` 20.69 ms with one. Two equal tiny numbers look like a cheap CPU function;
  nothing warns. It predates 9.8 and is `XPBenchmark`'s weak spot too (§2.1). Already
  covered: a device clock with no waiter is refused (§4.4). For the rest: (a) document
  that a GPU function needs a waiting meter; (b) warn at listing when the module imports
  a GPU-capable library (torch, cupy, JAX) and declares no meters: it catches the common
  mistake, needs a check not yet designed, and warns falsely for CPU-only use of those
  libraries. Not decided (lean (a)).

## 10. Costs

| cost | what | where |
|---|---|---|
| plain CPU function, no meters, `cpu-time` not asked | none: the branch's loop, code-identical | `01` |
| a meter that only reads | about +20 to +30 ns per batch at `loops=1` | below, `02` |
| a meter that waits | about +120 to +160 ns per batch at `loops=1` | below, `02` |
| `peak-rss` | reset 16 µs before the stopwatch, read 28 µs after it; nothing inside | `07` |
| a meter with a `wait`, `wall-time` only asked (`torch-gpu`) | its two events are still recorded and the end marker is inside the stopwatch: +3.4 to 5.4 µs per batch (torch) and +4.4 to 5.5 µs (cupy) at `loops=1` (two runs), not visible at `loops=1000` (RTX 2060, `g04`) | §4.3 |
| `meter_granularity="call"` | the methods and a clock read per call: for functions of tens of µs or more; calibration sees only `wall`, so the real run time can exceed it and a case can reach `timeouts.case_s` | §5 |
| the `tracemalloc` meter | one extra, traced call per batch (per call under `"call"`), typically several times slower than an untraced one | §7.9 |
| the calls inside the meters, on a GPU | creating and recording an event 3.2 to 4.0 µs; reading an elapsed time 0.5 to 0.7 µs; a synchronize on an idle device 0.6 to 1.8 µs (`g04`) | |

### Plain CPU functions

No-op function (`02`; one pinned core, CPython 3.15.2, median of many batches):

| ns per call | loops=1 | loops=1000 |
|---|---|---|
| branch loop | 60.1 | 19.3 |
| new loop, no meters | 60.1 | 19.3 |
| a meter that only reads (result, counter, memory) | 80.1 | 19.3 |
| a meter that waits | 179.7 | 19.4 |

`perf_counter` steps are 10 ns here, so +20 and +120 ns are two and twelve steps. Later
runs on this machine (three reruns of `02`, and four more on CPython 3.15.2 and 3.14.11)
gave +20 to +30 ns for a reading meter and +130 to +160 ns for a waiter at `loops=1`, and
19.7 to 20.3 ns at `loops=1000`: the figures move with the machine. So no cost at
`loops=1000` is claimed beyond `02`'s gate (its pass threshold) of 2 ns per call between
the branch's loop and the metered loop with no meters.

`peak-rss` (`07`: median of 8 alternated blocks of 100 batches, gate 5 ns per call): no
measurable difference at `loops=1000`. A deliberate bug that moves the meter's read
inside the stopwatch fails the gate: +26 to +28 ns per call (the read takes 28 µs).

## 11. Verified, and not

Ran (`gpu-sync-mwe/run_all.sh` exits 0; scratch environment with pyperf 2.11.0, numpy,
JAX 0.12.1, torch 2.15.0+cpu):
- the loop with no meters is the branch's loop (`01`); cost for plain functions (`02`);
- the loop's contract on a fake device (`03`, `10`, `11`, `13`); real pyperf with a
  driver shaped like benchx's, a second series from worker files matched to pyperf's
  stored values (`04`);
- backend names exist (`05`); JAX host time (`06`); the real peak-RSS meter (`07`);
  unrequested quantities not built or called, refusals, names, order (`08`);
  `tracemalloc` (`09`); the process-CPU meter (`12`).

Ran on a GPU (two runs of `gpu-sync-mwe/gpu/run_gpu.sh`, the second after the scripts
were fixed: 2× RTX 2060 shared with other processes; torch 2.7.1, cupy 14.1.1, JAX
0.10.2, pyperf 2.10.0, Python 3.12.0; the second run: 106 OK, 2 FAIL, 1 SKIP):
- **The meters** (`g01`): the torch and cupy meters run through the loop. `cpu-time` is
  the launch time (0.16 ms torch, 0.21 ms cupy, for 10 calls of 3.1 ms). With no meter
  `run` returns the launch time only (0.15 and 0.21 ms against 31 ms); with a waiter, the
  time to completion (31.1 and 31.0 ms). `wall-time − gpu-time` was 3.3 to 9.9 µs (torch)
  and 3.2 to 5.7 µs (cupy) over 30 batches each.
- **`begin`:** with 53 ms of work queued before the batch, the GPU meter returned 31.2 ms
  (torch) and 31.0 ms (cupy); a wait with no `begin` returned 83.7 and 83.2 ms.
- **`stop` before `wait`:** a waiter that takes 3 ms more once the device is idle leaves
  `gpu-time − wall-time` at −3.06 ms in both list orders, on torch and on cupy.
- **Against the others** (`g02`): our `cpu-time` and `gpu-time` equal the cupyx recipe's
  and, on cupy, the real `cupyx.profiler.benchmark`'s within 0.12 ms (`gpu-time` 4.90
  against 4.77 ms); our `wall-time` per call equals torch `Timer`'s mean (3.11 against
  3.11 ms and 3.02 against 3.02 ms).
- **Launch queue, JAX:** §5.
- **The minimizer** (`g06`, scipy L-BFGS-B with a torch objective on a least-squares
  problem, not the code of §7.8): host-driven `wall-time` 36.9 ms, `cpu-time` 36.9 ms,
  `gpu-time` 36.9 ms, `nfev` 29; device-side, 200 steps: 206.2, 31.0, 206.2 ms,
  `nfev` 200.
- **pyperf** (`g07`), **peak memory** (`g08`) and the names (`05`: torch 2.7.1, cupy
  14.1.1, JAX 0.10.2): all OK. With pyperf, the rows match the stored values and no parts
  file comes from the manager; peak memory shows the 256 MiB.

What the runs did not settle:
- **GPU load and warm-up.** In the first run the GPUs were idle (0% utilisation, 37 to 41
  W); in the second another user's process kept both busy (93%, 123 to 138 W). In the
  first run the reference drifted (10 torch calls took 28.5 ms measured first and 23 ms
  later; cupy did not drift: 30.9 and 31.0 ms), and `gpu-time` was 0.7 ms (torch) and 2.2
  ms (cupy) below `wall-time` with 3 ms of host work before a kernel. In the second run,
  with a warm-up, a reference measured alongside each batch and busy GPUs, the gap was 4
  µs. Cold clocks fit this; so does the other process; the runs differ in both, and in
  the scripts. The one direct measurement (`g09` T4, second run): a synchronized small
  kernel took 28.5 µs (torch) and 47.7 µs (cupy) back to back, and 62.7 and 84.3 µs after
  100 ms of idle.
- **Events on an idle stream** (`g09`, second run; the host idled by `time.sleep` in that
  version of the script). T1 is a start event, an idle host, an end event; its elapsed
  time should be the idle time.
  - torch.Event read about 0 for an idle of up to 2 ms, and 0.67 to 0.87 ms short at 3 to
    10 ms; torch.cuda.Event 0.10 to 0.75 ms short at 3 to 10 ms; cupy read the idle time
    (+3.8 to +6.2 µs).
  - T2 and T3 (with a kernel) are not interpretable yet: torch's sit 0.85 to 0.9 ms below
    T1 even at 55 µs of idle, which may be the reference kernel time (measured back to
    back) being longer than an isolated kernel's; cupy's are −23 to −189 µs.
  - The elapsed time cannot say which of the two events is late. With busy-wait host work
    (`g02`) torch was end to end (4.788 against 4.792 ms). A busy-wait pass is in `g09`
    now and has not run.
- **cupy in per-call mode** (`g01`, the one check of the second run that fails, and
  `g03`): 5 calls took 38.3 ms of `wall-time` and 26.7 ms of `gpu-time`; one call
  synchronized on its own took 5.4 ms against 3.07 ms back to back, and `wall-time` per
  call was 1.4 to 1.6 ms for a 320 µs kernel. Torch does not show it. `g10` is written to
  isolate it and has not run.
- **JAX on this machine:** `g00`'s JAX operation failed in both runs. In the first, after
  torch and cupy had loaded, with a cuDNN mismatch message (9.10 loaded, 9.12 expected);
  also in the first, `g05`'s allocation failed on the second GPU (out of memory: another
  process held 3.8 GB). The second run shows only the `dnn_support` failure. `g05`, run
  on its own, worked on both GPUs in the second run.

Not verified:
- **A GPU is shared and noisy.** Both GPU runs used 2× RTX 2060 that other processes also
  held (3.8 GB each), so the timings carry that.
- The meters are not in `src/`. The torch and cupy `gpu` and `wait` meters and the JAX
  waiter exist as scripts (`gpu-sync-mwe/gpu/gpu_common.py`, `g05`);
  `benchx:torch-peak-memory` ran in `g08`. The example in §7.8 ran with scipy and a torch
  objective in `g06`.
- `05` only checks that the names exist: torch 2.15.0+cpu and 2.7.1, cupy 14.1.1 (on the
  GPU machine; it prints SKIP in the scratch environment) and JAX 0.12.1 and 0.10.2,
  including `torch.cuda.reset_peak_memory_stats` and `max_memory_allocated`. It exits 2,
  nothing checked, when no library imports. Event units and ordering are from sources
  (cupyx `_time.py`, the torch docstring: "milliseconds") and, on the GPU, from `g00`
  (torch and cupy events around a matmul agree with the synchronized time).
- Events around a batch include gaps between kernels when the host is slower than the
  device (reasoning), as cupyx's do per call. `gpu-time` can exceed `wall` by the gap
  between the start event and the first launch, and a meter inside the bracket adds to it
  (§4.4). In five runs of `04` (21 rows each), `gpu-time` was 32 to 188 µs below wall,
  never above; above only when a meter sat inside the bracket (`03`).
- One machine only: other GPUs, other drivers and an unshared GPU may differ, in
  particular the launch-queue figures (§5) and the idle-stream behaviour of events.
- The JAX survey rows in §2.4 and §2.5 come from scripts that were not kept.
- Unrun implementation steps: plan §6.
