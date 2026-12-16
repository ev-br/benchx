# Example: quantities beyond wall-time, with meters

`bx bench` times each call of a function and reports its wall time. A benchmark can also say how to
measure other things in the same run: a number its function returns, the CPU time of the process,
the peak of Python's allocations. Such a measurement is a *meter*, declared in a `meters` attribute
of the function, and asked for with `--quantity`. A meter nobody asked for is not run.

This directory has one file, `bench_meters.py`, with three groups of functions. Nothing here needs a GPU;
the same attribute holds meters for a GPU function (`benchx:torch-gpu`, `benchx:cupy-gpu`).

## First, install benchx

```sh noexec
python -m venv .venv && . .venv/bin/activate
pip install pyperf benchx[parquet]
```

The `benchx.conf.json` of this directory asks for quick runs (2 processes of 2 values, 10 ms
calibration), so the numbers here are noisy.

## 1. A number the function returns

`bench_search` returns an object with the number of evaluations it needed. Its `meters` is a dict of
functions of what the function returned:

```python noexec
bench_search.meters = {"nfev": lambda result: result.nfev}
```

The meter reads the result after the clock stops. Ask for `nfev` and the loop's `host-time`
alongside `wall-time`.

```sh
$ bx bench bench_meters.py bench_search --quantity wall-time,host-time,nfev
```

```text
measuring bench_meters.py
precision: 2 processes x 2 values
case          quantity   median    mean ± sd            min .. max            n  status
------------  ---------  --------  -------------------  --------------------  -  -------
bench_search  wall-time  64.61 us  64.66 us ± 237.9 ns  64.45 us .. 64.99 us  4  success
bench_search  host-time  64.61 us  64.66 us ± 237.9 ns  64.45 us .. 64.99 us  4  success
bench_search  nfev       50        50 ± 0               50 .. 50              4  success
```

Each row shows one quantity in its own unit. `host-time` measures elapsed time per call through
the function's return. Here it equals `wall-time`. When a meter waits for GPU work after the
function returns, only `wall-time` includes that wait.

## 2. A meter of your own: CPU seconds of the process

`ProcessCpuTime` is a class with two methods, `begin` (before the clock starts) and `read` (after it
stopped), and a `quantities` dict that says what it reports, in what unit, and how a batch of calls adds
up (`sum`: the batch's total, divided by the number of calls in the result):

```sh
$ sed -n '/^class ProcessCpuTime/,/^def bench_sleep/p' bench_meters.py
```

```text
class ProcessCpuTime:
    """The CPU seconds the whole process used: below wall-time when the function sleeps."""

    quantities = {"process-cpu-time": {"unit": "s", "aggregate": "sum"}}

    def begin(self):  # before the clock starts
        return time.process_time()

    def read(self, state, value):  # after the clock stopped
        return {"process-cpu-time": time.process_time() - state}
```

A function that sleeps uses almost no CPU; one that sorts uses as much as the wall time:

```sh
$ bx bench bench_meters.py bench_sleep bench_sort --quantity wall-time,process-cpu-time
```

```text
case         quantity          median    mean ± sd            min .. max            n  status
-----------  ----------------  --------  -------------------  --------------------  -  -------
bench_sleep  wall-time         10.06 ms  10.06 ms ± 1.882 us  10.06 ms .. 10.06 ms  4  success
bench_sleep  process-cpu-time  8.49 us   8.97 us ± 1.936 us   7.4 us .. 11.5 us     4  success
bench_sort   wall-time         839.2 us  838.9 us ± 17.88 us  818.2 us .. 858.9 us  4  success
bench_sort   process-cpu-time  839.5 us  839.1 us ± 17.87 us  818.4 us .. 859.1 us  4  success
```

`process-cpu-time` counts CPU seconds across all threads. The `host-time` clock keeps
running even while the process sleeps.

## 3. Python allocations, with `tracemalloc`

Tracing slows every allocation, so `TracedPeak` leaves the timed calls alone: its `read` calls the function
once more, traced, through the function that `bind` was given, and reports the peak in bytes
(`aggregate: max`):

```sh
$ bx bench bench_meters.py bench_allocate --quantity wall-time,traced-peak
```

```text
case            quantity     median    mean ± sd            min .. max            n  status
--------------  -----------  --------  -------------------  --------------------  -  -------
bench_allocate  wall-time    11.18 us  11.18 us ± 9.761 ns  11.16 us .. 11.19 us  4  success
bench_allocate  traced-peak  976.6 KiB  976.6 KiB ± 0 B     976.6 KiB .. 976.6 KiB  4  success
```

## Asking for a quantity a function does not report

A name nobody declares is refused before any case runs, and says what the selected benchmarks declare.
A benchmark that does not declare a name another one does gets a `skipped` result for it:

```sh exit=2
$ bx bench bench_meters.py bench_search --quantity wall-time,nfef
```

## What was stored

Each quantity is a result of its own, paired with the others of the case by `ordinal` and `group` of its
observations. This checks the numbers above from the store:

```python
import json
import subprocess

shown = subprocess.run(["bx", "head", "--json", "-n", "100"], capture_output=True, text=True, check=True).stdout
found = {}
for line in shown.splitlines():
    document = json.loads(line)
    name = document["coordinates"]["workload"]["name"]
    quantity = document["measurement"]["quantity"]["name"]
    observations = document["measurement"]["observations"]  # a number, or an object that carries one
    found.setdefault((name, quantity), [o["value"] if isinstance(o, dict) else o for o in observations])

assert set(found[("bench_search", "nfev")]) == {50}  # what the function returned, not divided by anything
assert found[("bench_search", "host-time")] == found[("bench_search", "wall-time")]
assert max(found[("bench_sleep", "process-cpu-time")]) < 0.1 * min(found[("bench_sleep", "wall-time")])
assert min(found[("bench_allocate", "traced-peak")]) >= 1_000_000  # the bytearray it allocates
print({key: round(sum(v) / len(v), 6) for key, v in sorted(found.items())})
```
