# Implementation plan: more quantities from the timing loop

What to build, where, in which order, for `GPU_SYNC_DESIGN.md` (meter contract, loop,
examples, decisions: not repeated here). Branch `pytest-unified-timers`, HEAD `5cfea83`.
Each step's tests start from the checks in `gpu-sync-mwe/` (`NN_*.py`). **Nothing is in
`src/` yet. Run on a GPU once, partly (design §11).**

## 1. Scope

In: the metered loop (`begin`, `stop`, `wait`, `read`); the request reaching the worker;
a second series of numbers through pyperf; the listers' `quantities` field;
`precision.meter_granularity`; the protocol for results; the registry of `benchx:`
meters; docs and examples.

Unchanged: a case with nothing asked beyond `wall-time` and no waiting meter gets the
branch's loop and none of the work below: no metadata keys, no recorder, no file (`01`).
Existing series' protocol keys do not move (§3.2, §3.7).

Decided (design §9.8): when `cpu-time` is asked and there is nothing to `stop` or `wait`
for, the metered loop runs with no meters and reports it equal to `wall-time`. This is
the only case where a CPU-only function does not get the branch's loop, and only when
`cpu-time` is asked.

Undecided: design §9.9 (a GPU function declared with no waiting meter: a docs note, or a
warning at listing). No step depends on it.

Out (design §9): helpers and other packages' meters (9.1); a project-wide default for
meters (9.4); several devices and recording which GPU ran (9.5). Also out for now, but
the design allows it (§3.11): meters chosen per variant at run time, in asv's `setup()`
or a pytest test body (9.2).

## 2. Where the pieces go

| piece | file | notes |
|---|---|---|
| metered loop: `timed_loop(meters=, host=, per_call=)`, `parts`, `errors`, meter checks, `bind`, `run.last = None` | `src/benchx/adapters/benchx_params.py` | standalone module copied beside a benchmark; prototype `gpu-sync-mwe/proto.py` |
| `select`, `FromResult`, registry of `benchx:` meters (torch, cupy, jax, `peak-rss`), the recorder | new standalone `benchx_meters.py`, copied beside `benchx_params.py` by `copy_runtime` and the pyperf adapter's own copy | prototype: `select`, `FromResult`, `RssMeter`, `record` in `proto.py` |
| `precision.meter_granularity` | work-order schema; `protocol()` of the pyperf, asv, pytest-benchmark adapters; the three drivers; gbench's refusal; `docs/benchx.md` | §3.2 |
| `quantities` keyword of `run_case` | `runner.py`, `base.py`, the four adapters | §3.3 |
| worker files, `benchx_parts`, `translate`, declarations | `pyperf.py` (and `run_driver` for asv and pytest) | §3.4, §3.6 |
| listers' `quantities` field | pyperf `LISTER` (its argv gains `benchx_meters.py`, to resolve `benchx:` names), asv `Benchmark.describe`, pytest collection hook | §3.5 |
| protocol and provenance | `case_protocol` of each adapter | §3.7 |
| fake device for tests | `tests/` | `gpu-sync-mwe/fakedev.py` |

## 3. Mechanics

### 3.1 The loop and the meter module

The loop is the prototype's `_metered` (design §4.1). `select` is the prototype's: keep a
meter that has a `wait`, no quantities, or an asked-for quantity; put `auto` meters
first; check the device clock's order (design §4.4); check the adapter's table of
built-in names (`known=`); build registry classes through `make()` (None where the device
is absent).

`select`, `make()` and `timed_loop` run **in a worker only**. benchx's pyperf driver
script (`pyperf.py:323-344`) runs its top-level code in the manager too (only the env
file is guarded, by `runner.args.worker`), so the manager would otherwise touch the
accelerator. `04`'s driver exits in the manager before building anything (`if not
runner.args.worker: … sys.exit(0)`): benchx's driver needs that guard. `04` shows the
guard works, not that benchx's driver has it.

A function benchmark with no meters, default granularity and no `cpu-time` asked gets the
branch's loop; `cpu-time` asked selects the metered loop with no meters (`03`). `01`
compares the loop with no meters with commit 5cfea83, not the working tree; its
replacement test must too.

### 3.2 The setting `adapter.precision.meter_granularity`

`"batch"` (default) or `"call"`, one setting for all meters, next to `gc`:

- Work-order schema: an enum with a description
  (`src/benchx/schemas/work-order/0.1.0/schema.json:177`, beside `gc`; the description at
  `:119` lists `protocol.{repetitions,calibration,warmup,gc}`). The config schema needs
  none: its `precision` is a bare object
  (`src/benchx/schemas/config/0.1.0/schema.json:54`) checked against the work-order one
  (`config.py:229`).
- `protocol(precision)` of the pyperf and asv adapters (`pyperf.py:148`, `asv.py:131`;
  pytest-benchmark's is `pyperf.protocol`, `pytestbench.py:60`) puts it in the applied
  protocol and the invocation, as `gc`. The drivers read `invocation["gc"]` in three
  places (`pyperf.py:457`, `asv.py:485`, `pytestbench.py:207`); `per_call=invocation.get(
  "meter_granularity") == "call"` goes there too.
- The key goes in the invocation and the applied protocol **only for `"call"`**. Protocol
  keys are part of a series' identity (`runner.py:531`), so adding it everywhere would
  split every existing series; and the tests asserting the exact invocation
  (`tests/test_asv.py:104`, `:106-113`) keep passing.
- gbench refuses it, as it refuses `gc` (`Unsupported`, `gbench.py:87-88`). No flag, as
  `gc` has none (`docs/benchx.md:200`).

Document in `docs/benchx.md` next to the `gc` paragraph (`:221`), the schema description
and the `timed_loop` docstring ("one clock reading before and one after a batch" needs a
sentence): the table in design §5, and these exceptions:
- an asv benchmark with a `setup` method already makes every call its own batch
  (`asv_runtime.py:246-256`), as does `pedantic(setup=…)` (`pytest_runtime.py:193-205`);
- asv's `timer` attribute replaces the clock for the whole loop, so a benchmark with
  meters needs a wall clock.

The three places that build a timing function are asv's wrapper for no setups or
`setup_scope="sample"` (`asv_runtime.py:237-244`), asv's `run_isolated` (`:246-256`) and
pytest-benchmark's `pedantic` with a setup (`pytest_runtime.py:193-205`). Each must carry
`parts`, `errors`, `units` and `meters` to the recorder, which reads them. The wrapper
forwards only the float today: it copies the four from the loop after every call, because
the loop reassigns them each batch. `run_isolated` and `pedantic` combine `parts` over
their calls by the rules of `"call"`.

### 3.3 `run_case` is told the quantities

Today the runner builds `invocation` from the precision alone
(`adapter.protocol(order["precision"])`, `runner.py:361`; the defaults are `{"flags":
["--processes", "20", "--values", "3", "--min-time", "0.1", "--warmups", "1",
"--copy-env"], "gc": "disabled"}`), calls `adapter.run_case(runnable, case, invocation,
env, timeout, native_path, …)` (`:479`), and passes `order["quantities"]` only to
`translate` (`:534`), after the workers exit. So:

- `run_case` gets a `quantities` keyword, and the pyperf driver script gets `want = {…}`
  written into it, as `keep_gc` is today. The runner passes
  `quantities=order["quantities"]`; `base.py`'s interface text says so; the default is
  `("wall-time",)` because `tests/test_pyperf.py:328` calls `run_case` without it.
- pyperf, asv and pytest-benchmark take it and give it to the driver.
- gbench takes it in its signature and applies nothing (`run_case(binary, case, flags,
  env, timeout, native_path, env_names=(), harness_verbosity=0)` has no `**kwargs`: the
  call would raise `TypeError`, `gbench.py:135`). It refuses what it does not understand,
  as now: any quantity outside its static `wall-time` and `cpu-time`
  (`runner.py:111-113`), and `precision.gc` through `protocol()` (`gbench.py:87-88`),
  where `meter_granularity` is refused too. Its run reports both quantities whatever is
  asked; `translate` returns the asked ones.

### 3.4 How the numbers get to the results

pyperf keeps one float per value, so the worker writes the other quantities itself. `04`
runs the worker side with pyperf 2.11.0 and a driver shaped like benchx's: a calibrated
run of two processes asking for `cpu-time`, `gpu-time`, `nfev`, `peak-rss`; one process
with `--loops 32` asking for `gpu-time` and `nfev`; one whose `nfev` function raises. It
does not run steps 3 and 5, the adapter's failure rules, or the asv and pytest drivers
(§6).

1. **Metadata.** The driver sets, in a worker before `bench_time_func`: `benchx_meters`
   (meters' descriptions and each quantity's declaration, as a JSON string; a real one is
   printed by `04`) whenever a meter waits or reports; and `benchx_worker` (the pid, as
   the env digest is set today) only when a recorder is installed. pyperf puts them in
   that run's metadata, or, with one run in the output, in the file's metadata (it moves
   what every run shares to the top); they are read from the merged file, benchmark and
   run metadata, as `_effective` (`pyperf.py:552`) does. The description is in the
   metadata, not the file written at exit, so a lost file loses no description (§3.7).
2. **The recorder** wraps `run` in a worker only, and only when a quantity beyond
   `wall-time` is asked (in the manager it would write an empty file named by the
   manager's pid). Each `time_func` call appends a row; the process writes them at exit,
   so no file is touched while a value is measured. Workers write to a scratch directory;
   the adapter merges the files into one `{stem}.parts.json`, the artifact (`_artifact`
   reads one file's bytes, `runner.py:75-81`: a directory would fail, and per-worker
   files would repeat in every result's artifacts). One worker's file from `04` (keyed by
   pid; no script merges them yet):

   ```json
   {"rows": [
     {"loops": 32,
      "wall": 0.06722110882401466,
      "errors": {},
      "parts": {"cpu-time": 0.00010389,
                "nfev": 7,
                "gpu-time": 0.06704031676054001,
                "peak-rss": 20492288}},
     …
   ]}
   ```

   and that run's description, from its metadata:

   ```json
   {"meters": [
      {"class": "proto.RssMeter",
       "probe": "VmHWM, reset by /proc/self/clear_refs"},
      {"class": "fakedev.Wait"},
      {"class": "fakedev.Events", "timer": "fake-events"},
      {"class": "proto.FromResult"}],
    "quantities": {
      "gpu-time": {"aggregate": "sum", "direction": "lower-is-better",
                   "unit": "s"},
      "nfev": {"aggregate": "last", "direction": "lower-is-better",
               "unit": "1"},
      "peak-rss": {"aggregate": "max", "direction": "lower-is-better",
                   "unit": "By"},
      "cpu-time": {"aggregate": "sum", "direction": "lower-is-better",
                   "unit": "s"}}}
   ```

3. **The native dict** gets the merged file as `benchx_parts`. Two places build it:
   `run_case` (pyperf adapter) and `run_driver` (`pyperf.py:348-426`, used by asv and
   pytest), so both read the files, `run_driver` inside its scratch `with` block before
   the directory is deleted. `translate` stays a function of the dict.
4. **Matching.** Rows are the warmups then the values, in call order. In `04`
   (`--min-time 0.05`, 2 ms function): 9 rows for the calibration run (all kept by pyperf
   as warmups), 1 + 3 for each value run; `04` asserts rows = warmups + values (9
   calibration rows is what `04` printed). Each row's `wall / (loops × inner_loops)`
   equals the number pyperf stored (largest relative difference 0). `translate` checks
   both, for the quantities that need them.
5. **Results.** For the row above (32 loops) pyperf stored `0.0021006596…` = `wall / 32`:
   `wall-time`, if listed. `gpu-time` has `aggregate: "sum"`: `0.06704031… / 32` =
   `2.095e-03`; `cpu-time`: `1.039e-04 / 32` = `3.2e-06`; `nfev` and `peak-rss` are not
   sums: `7` and `20492288` bytes as is. Each observation carries the `ordinal` and a
   `group` of its batch's `wall-time` observation (as `pyperf.py:600` sets them), and the
   results share an `attempt_key`, which is how `harness-adapter.md` §6.3 pairs cupyx's
   two numbers.

Only what was asked is returned: `translate` emits one output per requested quantity, so
`["gpu-time", "nfev"]` returns no `wall-time` result though pyperf measured it to
calibrate.

### 3.5 The listing step, and what can be declared there

Before any case runs, `bx` plans the cases. For pyperf it starts the benchmark's own
Python once, `python -c LISTER bench_suite.py benchx_params.py benchx_meters.py`
(`list_cases`, `pyperf.py:225-240`, under a timeout). `LISTER` (`pyperf.py:193`) imports
`bench_suite.py` (running its top-level code) and prints one JSON line. For
`examples/pyperf-suite/bench_suite.py`, per function (six functions, two shown):

```json
[{"name": "bench_dict_build", "params": [], "param_names": [],
  "version": "a586213609aa5bc1…"},
 {"name": "bench_env_var", "params": [], "param_names": [],
  "version": "c9737b9662e43fae…"},
 …]
```

`bx` fixes the cases from it (one per function or per `params` combination); nothing has
run yet. asv's equivalent is `python asv_runtime.py list DIR` (`asv_runtime.py:297-341`,
prints each `describe()`), pytest's is `pytest --collect-only`
(`pytest_runtime.py:149-152`). **The plan adds one field to what they print,
`"quantities"`**, read from the benchmark's `meters`: `{"nfev": {"unit": "1",
"direction": "lower-is-better", "aggregate": "last"}}`. Only what `bx` knows before the
run is in the output; what exists only when a function runs (an asv `setup()`, a pytest
test body) is not, which is why meters are declared statically (design §9.2).

Listing runs no `setup()` and no test body, so meters go through each harness's static
channel:
- **pyperf:** a function attribute, `bench_x.meters`.
- **asv:** an attribute on the method, class or module, read by `_first(sources, name)`
  (bound method, class instance, then module; any non-`None` value, so one that is not a
  list or a function is refused). On the class, a function of the parameters stored as a
  plain attribute would be bound to `self` and called with an extra argument
  (`asv_runtime.py:96-101`), so there it must be a `staticmethod`.
- **pytest:** `@pytest.mark.benchx(meters=[...])`. Not `benchmark`: pytest-benchmark's
  plugin raises `ValueError` for any keyword of the `benchmark` marker it does not know
  (`plugin.py:512-531`, 5.3.1), and the adapter keeps that language. The marker reader
  keeps only simple values (`pytest_runtime.py:101-105`), so `meters` gets its own path,
  merging every `benchx` marker (`iter_markers`): `get_closest_marker` returns one, so a
  function-level and a per-parametrization marker would lose one. The per-parametrization
  one wins; a test pins the order `iter_markers` returns them in (when tried, the
  function-level one came first). Per parametrization: `pytest.param(...,
  marks=pytest.mark.benchx(meters=...))`. The fixture resolves `meters` once, because
  `pedantic` builds a new loop per call (`pytest_runtime.py:200`).

Each may be a value or a function of the case's parameters, evaluated per combination at
listing and again in the worker, with the parameter values only (asv's own arguments are
`(cache, *params)` when `setup_cache` exists, `asv_runtime.py:199-200`, and the cache is
absent at listing). The lister prints `quantities` per case, not per benchmark. Assigning
meters in asv's `setup()` or a test body is not in the first version (§3.11 says how it
fits later).

### 3.6 The quantity declaration of every result

A result needs `measurement.quantity.name` and `.unit` (required by
`src/benchx/schemas/measurement-result/0.1.0/schema.json`), including `error`, `skipped`
and timed-out results, which have no worker file. Today `pyperf.skipped` (`:573`) and
`translate` (`:595`) index the static `QUANTITIES` before any status is decided, and an
unknown name raises `KeyError`. So the declaration cannot come only from the worker.

- Built-in names (`wall-time`, `cpu-time`, `gpu-time`, `peak-rss`, `gpu-peak-memory`)
  stay in the adapter's table.
- A user's name is declared by the benchmark's meters and collected at listing (§3.5):
  the pyperf lister already imports the module and prints `{"name", "params",
  "param_names", "version"}` per function; it adds `"quantities"`. asv does the same in
  `Benchmark.describe` (`asv_runtime.py:171`, printed by `list`), pytest in its
  collection hook (`pytest_runtime.py:118`).
- The request is checked against the table plus what the suite declared. A name that is
  neither is refused before any case runs (`gpu-tim`: "no benchmark in bench_opt.py
  declares 'gpu-tim'; declared: nfev"). A case whose benchmark does not declare a
  declared name is `skipped` with `harness.not-applicable`. A result for a case that
  never ran still has its declaration, so a unit is never invented.
- This replaces the static check at `config.py:225`, `runner.py:111`, `session.py:274`
  for the pyperf family; gbench keeps it. The check now fires after the target is
  resolved and the suite listed, where the static one ran before any folder existed
  (`session.py:256-260`, `cli.py:1046`): a typo is caught later, but before any case
  runs.
- Two benchmarks declaring one user name differently are refused at listing.

### 3.7 Protocol and provenance: results must not blend

The runner builds one protocol per case and writes the same dict into every quantity's
result (`runner.py:531`, `:608`). A per-quantity `protocol.timer` (schema Appendix B:
`perf_counter` for `wall-time`, `cuda-events` for `gpu-time`) is therefore impossible
without a runner change: the shared `timer` stays `perf_counter` (`pyperf.py:147`,
`asv.py:152`) on a `gpu-time` result too, and the meters' own description says the rest.

- **In the protocol:** only what changes `wall-time`, the meters that wait (a `wait` or
  no quantities): class path and each one's `protocol` dict (e.g. `{"synchronization":
  "device", "timer": "torch-events"}` for `benchx:torch-gpu`, `{"synchronization":
  "device"}` for `benchx:torch-wait`), under the adapter's key next to
  `benchmark_version`: `protocol.pyperf.meters`, `protocol.asv.meters`,
  `protocol.pytest_benchmark.meters`. The GPU meter waits, so it is in whatever is asked.
  A separately declared events meter (a `stop`, no `wait`) is not, and is dropped when
  `gpu-time` is not asked.
- **Not in the protocol:** read-only meters (a result number, a counter, memory) and the
  quantity declarations. Including every producing meter would change `wall-time`'s
  protocol with the request (`["wall-time"]` against `["wall-time", "nfev"]`) and fail
  the comparison's `sides-agree` check (`run_profile.py:284-319`). A quantity's name and
  unit are fixed once used (`benchmark-result-schema.md:100`); a meter declaring a
  built-in name with another unit is refused (design §4.2).
- **The key is created when there are waiting meters.** Today `case_protocol` creates the
  adapter's key only when a benchmark version exists (`pyperf.py:542`,
  `pytestbench.py:224`; asv's always).
- **The description is read from the run's metadata** (§3.4 step 1), not the file written
  at exit, so a lost file cannot turn a waited wall time into a member of the unwaited
  series. A case with a waiter and only `wall-time` asked sets `benchx_meters` and
  nothing else: no recorder, no file.
- **Provenance:** a meter may declare a `version` (else, at implementation,
  `benchx_params.source_version` of its class or function). The description of the meter
  that produced each quantity (class, version, `protocol` dict) goes in that result's
  `provenance.info`, where a change is visible and does not split the series (the
  identity design records a change of an ignored fact as a warning on the point,
  `benchmark-result-schema.md:204`). Design §9.7 asks whether that is enough.
- `meter_granularity` is in the applied protocol only for `"call"` (§3.2).
- The store enforces unit stability (`UnitConflict`, `results.py:151-157`: the first unit
  seen defines it) but not direction or aggregate: choose the unit once.

### 3.8 Failures stay with their quantity

Files are read and checked only when a quantity that needs them is asked. A worker
failing inside a `read` leaves its `wall-time` and the other quantities (`04`). A
quantity whose `read` failed in some rows (the row says `{"nfev": "AttributeError: …"}`)
is `partial` (the rows that succeeded are its observations); in all rows, `error`, with
the first message. On the adapter side, no file for a pid (worker killed, or the write at
exit failed), a differing row count, or a differing stored number is an `error` for those
quantities with `adapter.mapping-failed` and a message saying which; `wall-time` is
untouched. A quantity no meter of the case provides (`gpu-time` with no backend,
`peak-rss` where the mark cannot be reset) is `skipped` with `harness.not-applicable`
(`harness-adapter.md:93`), not `harness.no-output` ("absent from output", `:92`).

### 3.9 Per adapter

| | pyperf (function benchmark) | asv | pytest-benchmark |
|---|---|---|---|
| declares | `bench_x.meters` | `meters` on method, class or module | `@pytest.mark.benchx(meters=[...])` |
| builds the loop | the driver calls the one shared function: sets metadata keys, `select`s, wraps with the recorder, in a worker | the DRIVER (`asv.py:419-468`) calls it with `host` and `want`; `time_func` passes `meters` and `per_call` and carries `parts`, `errors`, `units`, `meters` on both callables it returns | `Fixture.__call__` (`pytest_runtime.py:175`) and `pedantic` (`:200`) call it; `_time` (`:164-172`) receives the built loop and returns `time_func.last`; `pedantic` with a setup combines `parts` |
| native dict | `run_case` | `run_driver` | `run_driver` |
| protocol key | `protocol.pyperf.meters` | `protocol.asv.meters` | `protocol.pytest_benchmark.meters` |
| `meter_granularity` | applies | applies, except a `setup` method with `setup_scope="call"` | applies, except `pedantic(setup=…)` |
| calls the loop | `benchx_params.timed_loop` | `asv_runtime.py:233` passes `self.timer` as third positional: keeps working | the pytest call sites keep working |

gbench is the exception: it takes `quantities` and `precision` and refuses what it does
not understand (§3.3).

### 3.10 Traps found by review

- The adapter table's entry is used as `measurement.quantity` as it stands
  (`pyperf.py:595`, `gbench.py:188`); that object takes only `name`, `unit`, `direction`,
  `deterministic`. Keep `aggregate` out of it, or every result becomes
  `adapter.mapping-failed` (`runner.py:624-648`).
- `runner.py:669-680`: the `setup-per-call-unbatched` detail takes the first result with
  observations and prints it in seconds, so a request starting with `nfev` prints counts
  as seconds. The fix must not take `wall-time`'s observations instead (a request may
  omit `wall-time`): compute from the native values, as `asv._unbatched` does
  (`asv.py:585`).
- The asv and pytest wrappers forward `parts` and `errors` after every call, not once at
  build.
- `run.last = None` at the start of the metered loop (design §4.7), or a returned 50 MB
  array inflates the next batch's `peak-rss`.
- A class where an instance is meant is refused before `bind` runs (`08`).

### 3.11 Room for meters chosen per variant at run time

Design §9.2 and §7.11: the benchmark *offers* meters statically, and a variant *chooses*
among them in asv's `setup()` or in a pytest test body. It is not built now. The first
version keeps these, so that adding it touches only the places listed at the end:

- **A meter's `quantities` stays a class-level declaration**, readable without an
  instance (`select` already reads a registry class's `quantities` before it builds
  anything). The offer can then list classes and names, and listing never needs an
  instance.
- **The listing prints the offer's quantities per case, and every result takes its
  declaration from them** (§3.6), including `error`, `skipped` and timed-out results. A
  variant's choice only narrows what runs; it never adds a quantity the listing did not
  see.
- **`select` is given the list to build from and runs when the loop is built, in the
  worker** (§3.1). Today it gets the offer; the follow-up gives it the choice. Nothing
  earlier than the loop's construction may depend on which meters were chosen.
- **A quantity no meter of the case provides is `skipped` with `harness.not-applicable`**
  (§3.8): that is what an offered quantity a variant did not choose becomes.
- **The protocol and the provenance are built from the meters that ran** (§3.7, from the
  run's metadata), not from the offer.
- **The refusal of a quantity reported twice is made on the list given to `select`.** In
  the first version the offer is what runs, so two meters of one benchmark offering one
  quantity are refused at listing (they would fail every worker once it is asked for).
  The follow-up relaxes that: at listing, two offered meters may declare one quantity if
  the declarations are identical.

What the follow-up adds, and where (read, not run):
- pytest: a `chosen_meters` attribute on the fixture, read once at the top of `pedantic`
  and in `__call__` (`pytest_runtime.py:175`, `:193`), before `bench_time_func` starts;
  line 200 builds a loop per call inside `pedantic`'s `time_func`, too late. The fixture
  resolves its meters once (§3.5). The test sets the attribute before calling
  `benchmark(...)`.
- asv: a `chosen_meters` attribute on the benchmark, read when `time_func` builds the
  loop (`asv_runtime.py:233`), which the driver does after `setup()`. With the default
  `setup_scope="call"` `setup` runs again before every call but the loop is built once,
  so only the first choice counts.
- both: a choice outside the offer raises before any batch, naming the offer.
- both: a choice item matches the offer by its `benchx:` name, an instance by its class,
  a dict meter by its quantity names.
- both: `benchx_meters` is set whenever meters are offered, even for an empty choice, so
  that a quantity with no rows is `skipped` (nothing provided it) and not mistaken for a
  lost file (§3.8). In the first version it is set only when a meter waits or reports
  (§3.4 step 1).
- both: every worker runs `setup()` or the test body again and could choose differently.
  The adapter compares the meters described in each run's metadata; a case whose workers
  chose differently is an `error`, with a message saying so.
- tests: `08`'s cases on the fake device, plus one case per adapter.

## 4. Steps, one commit each

1. **The loop.** `timed_loop(meters=, host=, per_call=)` in `benchx_params.py` (`begin`,
   `stop`, `wait`, `read`, `parts`, `errors`, meter checks, `bind`, `run.last = None`)
   and the fake device in `tests/`. No adapter change. Tests from `01` (against 5cfea83,
   not the working tree), `03`, `10`, `11`; the cost script `02` stays a script.
2. **`benchx_meters.py`**, standalone like `benchx_params.py`, copied beside it by
   `copy_runtime` and the pyperf adapter's own copy: `select` (with the adapter's table
   of built-in names), `FromResult`, the registry of `benchx:` meters (torch, cupy, jax,
   `peak-rss`). Tests from `08`, `07`, `13`.
3. **`precision.meter_granularity`:** schema entry; `protocol()` of the pyperf, asv,
   pytest-benchmark adapters and the three `invocation["gc"]` readers (§3.2); gbench's
   refusal; the `docs/benchx.md` paragraph with design §5's table.
4. **`run_case` takes `quantities`** (runner, `base.py` docstring, the four adapters, a
   default for the tests; §3.3).
5. **pyperf adapter:** one function in the standalone module that the three drivers call
   (sets the metadata keys, wraps with the recorder in a worker only); `run_case` and
   `run_driver` read the workers' files and merge them into `{stem}.parts.json`;
   `translate` builds results from the declarations; the listers print each benchmark's
   `quantities` and the request is checked against them (§3.5, §3.6: `LISTER`,
   `Benchmark.describe`, the pytest collection hook and its marker path);
   `protocol.<adapter>.meters` (§3.7); bump `PRODUCER` and `mapping_version` of the
   pyperf, asv and pytest adapters (`pyperf.py:70`, `asv.py:81`, `pytestbench.py:50`);
   the three static-name checks (`config.py:225`, `runner.py:111`, `session.py:274`);
   `runner.py:669-680` (§3.10). Existing tests and text that change with the static table
   of §3.6, here and not earlier because nothing reports `cpu-time` before:
   `tests/test_config.py:79` and `tests/test_pyperf.py:451` assert that the pyperf family
   refuses `cpu-time`; the `--quantity` help says only google-benchmark reports it
   (`cli.py:1312`). Tests from `04`.
6. **asv:** the DRIVER calls that function with `host` and `want`; `time_func` passes
   `meters` and `per_call` and carries `parts`, `errors`, `units`, `meters` on both
   callables it returns.
7. **pytest:** the `meters` marker path; `Fixture.__call__` (`pytest_runtime.py:175`) and
   `pedantic` (`:200`) call the same function; `pedantic` combines `parts`.
8. **Docs and examples:** `harness-adapter.md` §6.3; `examples/` directories for `nfev`
   (design §7.4, §7.8), `tracemalloc` (§7.9, from `09`) and process CPU time (§7.2, from
   `12`), each with a README. CI runs examples, so none can be added before the feature
   lands.
9. **Later, not now:** meters chosen per variant at run time (design §9.2, §7.11; §3.11
   here).

## 5. Tests, CI, docs

- A check's printed `OK:` lines become the step's assertions. `run_all.sh` and the
  `gpu-sync-mwe/` README say how to run them now (pyperf, numpy, JAX, torch in one
  environment; `05` exits 2 when no backend library imports; `06` prints SKIP without
  JAX).
- **CI integration:** a GPU runner is the only way to test the torch and cupy meters on a
  device. Until there is one they are unrun beyond §6. The fake device exercises the
  loop's contract only. `gpu-sync-mwe/gpu/run_gpu.sh` runs the real torch, cupy and JAX
  meters by hand on a GPU machine; its checks become the GPU runner's tests.
- Docs: `docs/benchx.md` (the setting and its table), the `timed_loop` docstring,
  `harness-adapter.md` §6.3, the `--quantity` help; a sentence that the pyperf family's
  `cpu-time` is the host clock before the wait (design §4.5); a sentence that a user
  listing their own meters puts the device clock last (design §4.4).

## 6. Not verified

Steps 1 to 8 are implemented on `gpu-sync-meters` (step 5 in three commits, step 8 as one
example, `examples/meters`), with a fix commit after an independent review. The full
suite passes, and each step's tests were checked to fail when the code they cover is
broken. What that does not show:

- **No real GPU.** The torch, cupy and JAX meters are in `src/benchx/adapters/
  benchx_meters.py`. They were run against stand-in modules (`tests/test_meters.py`: call
  order, units, absent library), and JAX's on CPU JAX. The hand scripts in
  `gpu-sync-mwe/gpu/` ran on two RTX 2060 cards twice (design §11), but the meters in
  `src/` have not. Their cost is design §10.
- **The two GPU questions of §11 stay open:** torch events stamped late on an idle stream
  (`g09`), and the extra cost of cupy in per-call mode (`g10`, written, not run).
- **Not run:** `bx compare` over real git revisions with more than one quantity (a review
  ran it between two directories), and the store beyond a four-result ingest of `nfev`.
- **Reasoned only:** a worker killed by the timeout writes no file (`kill_group`,
  `base.py:219`); pid reuse between workers of one case (the row count and the stored
  wall time would disagree: `adapter.mapping-failed`); a stale parts directory.
- **By design, not a gap:** the listing reads the meters whatever is asked, so a suite
  whose meters conflict is refused even for a wall-time-only run (a waiting meter that
  was ignored would leave the synchronization out of the wall time).
- pyperf's `--in-process` was not tried with meters.
- JAX: blocking the last result left 0 of 1180 earlier results unfinished on one GPU and
  23 of 180 across two; CUDA launches block when their queue is full (design §5).
