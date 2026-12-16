"""The pyperf adapter's worker side with meters: what a worker keeps beside the numbers pyperf stores, and how the
adapter hands it on.

A case is run through `run_case` with `quantities` and the native dict is read: nothing here goes through the runner,
which does not yet accept a quantity other than wall-time (that is the next step)."""

import copy
import json
import os
import textwrap
from types import SimpleNamespace

import pytest

from benchx import runner
from benchx.adapters import benchx_meters as meters
from benchx.adapters import pyperf as adapter
from benchx.adapters.base import Unsupported
from conftest import SOURCE_URI, order

PRECISION = {
    "repetitions": {"mode": "fixed", "levels": [{"unit": "process", "n": 2}, {"unit": "value", "n": 2}]},
    "calibration": {"mode": "fixed", "n_iterations": 8},
    "warmup": {"mode": "count", "n_warmup": 1},
}
MODULE = textwrap.dedent("""
    import os, sys, time

    def bench_plain():
        sum(range(1000))

    def bench_result():
        time.sleep(0.001)
        return {"nfev": 7}
    bench_result.meters = {"nfev": lambda result: result["nfev"]}

    def never(result):
        raise AssertionError("a quantity nobody asked for was computed")

    def bench_unasked():
        return {"nfev": 7}
    bench_unasked.meters = {"nfev": lambda result: result["nfev"], "never": never}

    def bench_failing():
        return {}
    bench_failing.meters = {"nfev": lambda result: result["nfev"]}

    calls = [0]
    def bench_sometimes():
        # the last call of each batch of 8 gives a result without nfev every second batch
        calls[0] += 1
        return {"nfev": 1} if (calls[0] // 8) % 2 else {}
    bench_sometimes.meters = {"nfev": lambda result: result["nfev"]}

    def bench_grid(backend):
        pass
    bench_grid.params = [["numpy", "torch"]]
    bench_grid.param_names = ["backend"]
    bench_grid.meters = lambda backend: {"nfev": lambda result: 1} if backend == "torch" else []

    def bench_big():
        return b"x" * 100_000_000  # written to, so it counts in the process's resident memory
    bench_big.meters = {}

    class Waiter:
        # waits for nothing in particular: a meter with no quantities, kept whatever is asked
        quantities = {}
        protocol = {"synchronization": "none, a test"}
        def wait(self, state, value):
            pass

    def bench_waited():
        pass
    bench_waited.meters = [Waiter()]

    def _where(*args):
        # which process builds the meters: a worker (given --worker), the lister, or the manager
        if "WHERE" in os.environ:
            with open(os.environ["WHERE"], "a") as f:
                f.write("--worker" if "--worker" in sys.argv else "other")
                f.write("\\n")
        return []

    def bench_built_where():
        pass
    bench_built_where.meters = _where
""")


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "tree"
    root.mkdir()
    (root / "mod.py").write_text(MODULE)
    return root


def run(tmp_path, tree, case, quantities, flags=None, env=None):
    env = {**os.environ, **(env or {})}
    runnable = adapter.locate(tree, "mod.py", env)
    _, invocation = adapter.protocol(PRECISION)
    if flags is not None:
        invocation = {**invocation, "flags": flags}
    adapter.list_cases(runnable, "^bench_|^never$", env)
    native = tmp_path / "out" / "0000.native.json"
    native.parent.mkdir(exist_ok=True)
    done = adapter.run_case(runnable, case, invocation, env, 120, native, quantities=quantities)
    assert done["exit_status"] == 0, done["stderr"]
    return done, native


def runs_of(done, case):
    """(pyperf's run, its effective metadata) for each of the case's runs."""
    return adapter._runs(done["native"], adapter._benchmark(done["native"], case))


def test_a_worker_keeps_the_asked_quantities_of_every_batch_beside_the_numbers_pyperf_stores(tmp_path, tree):
    done, native = run(tmp_path, tree, "bench_result", ["wall-time", "cpu-time", "nfev"])
    runs = runs_of(done, "bench_result")
    workers = done["native"]["benchx_parts"]["workers"]
    assert {md["benchx_worker"] for _, md in runs} == set(workers)  # every run says which file is its own
    for r, md in runs:
        rows = workers[md["benchx_worker"]]["rows"]
        stored = [v for _, v in r.get("warmups", [])] + r.get("values", [])
        assert len(rows) == len(stored)  # the warmups, then the values: one row per call of pyperf's function
        for row, number in zip(rows, stored):
            assert row["wall"] / (row["loops"] * md.get("inner_loops", 1)) == pytest.approx(number, rel=1e-9)
            assert set(row["parts"]) == {"cpu-time", "nfev"} and row["errors"] == {}
            assert row["parts"]["nfev"] == 7 and 0 < row["parts"]["cpu-time"] <= row["wall"]
        described = json.loads(md["benchx_meters"])
        assert set(described["quantities"]) == {"cpu-time", "nfev"}
        assert described["quantities"]["nfev"] == {"unit": "1", "direction": "lower-is-better", "aggregate": "last"}
        assert described["quantities"]["cpu-time"] == {"unit": "s", "direction": "lower-is-better", "aggregate": "sum"}
        (meter,) = described["meters"]
        assert meter["class"] == "benchx:result-function" and "version" in meter
        assert described["waiting"] == [] and described["reported_by"] == {"nfev": 0}


def test_the_workers_files_are_merged_into_one_artifact_and_the_scratch_files_are_gone(tmp_path, tree):
    done, native = run(tmp_path, tree, "bench_result", ["wall-time", "nfev"])
    path = native.with_name("0000.parts.json")
    assert ("worker-parts", "application/json", path) in done["artifacts"]
    assert json.loads(path.read_text()) == done["native"]["benchx_parts"]
    assert not [
        p for p in native.parent.iterdir() if p.stem.isdigit()
    ]  # the per-pid files lived in a scratch directory


def test_nothing_beyond_wall_time_asked_keeps_nothing_and_a_waiting_meter_is_still_described(tmp_path, tree):
    done, native = run(tmp_path, tree, "bench_plain", ["wall-time"])
    assert "benchx_parts" not in done["native"] and not native.with_name("0000.parts.json").exists()
    assert all("benchx_worker" not in md and "benchx_meters" not in md for _, md in runs_of(done, "bench_plain"))
    done, native = run(tmp_path, tree, "bench_waited", ["wall-time"])
    assert "benchx_parts" not in done["native"]  # no recorder, no file
    for _, md in runs_of(done, "bench_waited"):
        described = json.loads(md["benchx_meters"])  # the waiter changes what wall-time means: it is described
        (waiter,) = described["meters"]
        assert waiter["class"].endswith("Waiter") and waiter["synchronization"] == "none, a test"
        assert described["quantities"] == {} and "benchx_worker" not in md


def test_a_quantity_nobody_asked_for_is_not_computed(tmp_path, tree):
    done, _ = run(tmp_path, tree, "bench_unasked", ["wall-time", "nfev"])
    for _, md in runs_of(done, "bench_unasked"):
        assert set(json.loads(md["benchx_meters"])["quantities"]) == {"nfev"}  # `never` would have raised
    rows = [row for w in done["native"]["benchx_parts"]["workers"].values() for row in w["rows"]]
    assert rows and all(set(row["parts"]) == {"nfev"} for row in rows)


def test_a_read_that_fails_costs_its_own_quantity_only(tmp_path, tree):
    done, _ = run(tmp_path, tree, "bench_failing", ["wall-time", "cpu-time", "nfev"])
    rows = [row for w in done["native"]["benchx_parts"]["workers"].values() for row in w["rows"]]
    assert rows
    for row in rows:
        assert set(row["parts"]) == {"cpu-time"} and set(row["errors"]) == {"nfev"}
        assert "KeyError" in row["errors"]["nfev"]
    assert all(r.get("values") for r, _ in runs_of(done, "bench_failing") if not r.get("calibrate_loops"))


def test_only_the_lister_and_the_workers_build_the_meters(tmp_path, tree):
    where = tmp_path / "where.txt"
    run(tmp_path, tree, "bench_built_where", ["wall-time", "cpu-time"], env={"WHERE": str(where)})
    built = where.read_text().split()
    assert built.count("other") == 1  # the listing reads the offer once; the manager, which starts workers, never
    assert built.count("--worker") >= 1


def test_the_adapter_reads_back_one_file_per_worker_and_leaves_out_what_does_not_parse(tmp_path):
    (tmp_path / "123.json").write_text(json.dumps({"rows": [{"loops": 1}]}))
    (tmp_path / "456.json").write_text("{not json")
    (tmp_path / "notes.json").write_text(json.dumps({"rows": []}))  # not named by a pid
    assert adapter.read_parts(tmp_path) == {"workers": {"123": {"rows": [{"loops": 1}]}}}
    assert adapter.read_parts(tmp_path / "missing") == {"workers": {}}


def test_a_driver_that_is_not_a_worker_gets_the_plain_loop_and_writes_nothing(tmp_path, monkeypatch):
    registered = []
    monkeypatch.setattr(meters.atexit, "register", registered.append)
    runner = SimpleNamespace(args=SimpleNamespace(worker=False), metadata={})
    run_ = meters.worker_loop(runner, lambda: None, offered=[object()], want=["wall-time", "cpu-time", "nfev"],
                              directory=tmp_path)  # fmt: skip
    assert runner.metadata == {} and registered == [] and not hasattr(run_, "meters")
    runner.args.worker = True
    run_ = meters.worker_loop(runner, lambda: None, want=["wall-time", "cpu-time"], directory=tmp_path)
    assert set(runner.metadata) == {"benchx_meters", "benchx_worker"} and len(registered) == 1
    assert runner.metadata["benchx_worker"] == str(os.getpid())
    run_(3)
    registered[0]()
    (written,) = tmp_path.glob("*.json")
    assert written.stem == str(os.getpid()) and len(json.loads(written.read_text())["rows"]) == 1


# --- results, through the runner


def measure(tmp_path, tree, quantities, case_filter, name="measured"):
    """{(case, quantity): result document} of one order."""
    document = order(tree, None, name, quantities=quantities)
    document["target"] = {
        "kind": "working_tree",
        "path": str(tree),
        "source_dir": str(tree),
        "source": {"uri": SOURCE_URI, "type": "git"},
    }
    document["suites"] = [{"adapter": "pyperf", "suite": "mod.py", "filter": case_filter}]
    document["precision"] = copy.deepcopy(PRECISION)
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(document))
    runner.run(path, tmp_path / name)
    docs = [json.loads(p.read_text()) for p in sorted((tmp_path / name).glob("*.json"))]
    return {
        (d["coordinates"]["workload"]["name"], d["measurement"]["quantity"]["name"]): d
        for d in docs
        if d.get("measurement") and d["measurement"].get("kind") != "condition"
    }


def test_each_asked_quantity_is_a_result_paired_with_the_wall_time_by_ordinal_and_group(tmp_path, tree):
    found = measure(tmp_path, tree, ["wall-time", "cpu-time", "nfev"], "^bench_result$")
    assert sorted(q for _, q in found) == ["cpu-time", "nfev", "wall-time"]
    wall, cpu, nfev = (found[("bench_result", q)] for q in ("wall-time", "cpu-time", "nfev"))
    assert {d["measurement"]["status"] for d in found.values()} == {"success"}
    assert wall["measurement"]["quantity"] == {"name": "wall-time", "unit": "s", "direction": "lower-is-better"}
    assert nfev["measurement"]["quantity"] == {"name": "nfev", "unit": "1", "direction": "lower-is-better"}
    assert len(wall["measurement"]["observations"]) == 4  # 2 processes of 2 values
    pairs = zip(
        wall["measurement"]["observations"], cpu["measurement"]["observations"], nfev["measurement"]["observations"]
    )
    for w, c, n in pairs:
        assert (c["ordinal"], c["group"]) == (n["ordinal"], n["group"]) == (w["ordinal"], w["group"])
        assert n["value"] == 7
        assert c["value"] == pytest.approx(w["value"], rel=1e-9)  # nothing waits: the host time is the wall time
    assert len({d["attempt_key"] for d in found.values()}) == 1  # one attempt: how a harness pairs its numbers


def test_a_quantity_not_asked_for_is_not_a_result_even_though_pyperf_measured_wall_time(tmp_path, tree):
    found = measure(tmp_path, tree, ["nfev"], "^bench_result$")
    assert list(found) == [("bench_result", "nfev")]


def test_a_case_whose_meters_do_not_report_a_quantity_is_skipped_as_not_applicable_with_its_declared_unit(
    tmp_path, tree
):
    found = measure(tmp_path, tree, ["wall-time", "nfev", "gpu-time"], "^bench_(plain|result)$")
    for case, quantity in (("bench_plain", "nfev"), ("bench_plain", "gpu-time"), ("bench_result", "gpu-time")):
        measurement = found[(case, quantity)]["measurement"]
        assert (measurement["status"], measurement["reason"]) == ("skipped", "harness.not-applicable"), (case, quantity)
        assert quantity in found[(case, quantity)]["provenance"]["info"]["message"]
    assert found[("bench_plain", "nfev")]["measurement"]["quantity"]["unit"] == "1"  # the suite's, never invented
    assert found[("bench_plain", "wall-time")]["measurement"]["status"] == "success"
    assert found[("bench_result", "nfev")]["measurement"]["status"] == "success"


def test_a_read_that_fails_in_every_batch_is_an_error_of_that_quantity_only(tmp_path, tree):
    found = measure(tmp_path, tree, ["wall-time", "cpu-time", "nfev"], "^bench_failing$")
    nfev = found[("bench_failing", "nfev")]
    assert (nfev["measurement"]["status"], nfev["measurement"]["reason"]) == ("error", "harness.error")
    assert "KeyError" in nfev["provenance"]["info"]["message"]
    assert found[("bench_failing", "wall-time")]["measurement"]["status"] == "success"
    assert found[("bench_failing", "cpu-time")]["measurement"]["status"] == "success"


def test_a_read_that_fails_in_some_batches_keeps_the_others_as_a_partial_result(tmp_path, tree):
    found = measure(tmp_path, tree, ["wall-time", "nfev"], "^bench_sometimes$")
    nfev = found[("bench_sometimes", "nfev")]["measurement"]
    assert (nfev["status"], nfev["reason"]) == ("partial", "harness.partial")
    assert len(nfev["observations"]) == 2 and {o["value"] for o in nfev["observations"]} == {1}
    wall = found[("bench_sometimes", "wall-time")]["measurement"]
    assert wall["status"] == "success" and len(wall["observations"]) == 4
    # an observation keeps the ordinal and group of its batch's wall time, so a missing one leaves a gap
    walls = {(o["ordinal"], o["group"]) for o in wall["observations"]}
    assert {(o["ordinal"], o["group"]) for o in nfev["observations"]} < walls


@pytest.fixture
def native_run(tmp_path, tree):
    done, _ = run(tmp_path, tree, "bench_result", ["wall-time", "nfev"])
    return done


def nfev_of(done):
    (out,) = adapter.translate("bench_result", ["nfev"], done, attempted=4)
    return out["measurement"], out["info"]


def test_translate_reads_the_workers_files_back_and_checks_them_against_pyperfs_numbers(native_run):
    measurement, _ = nfev_of(native_run)
    assert measurement["status"] == "success" and len(measurement["observations"]) == 4


def test_a_lost_worker_file_is_a_failed_mapping_of_the_quantities_that_need_it_and_not_of_wall_time(native_run):
    workers = native_run["native"]["benchx_parts"]["workers"]
    del workers[next(iter(workers))]
    measurement, info = nfev_of(native_run)
    assert (measurement["status"], measurement["reason"]) == ("error", "adapter.mapping-failed")
    assert "no file from worker" in info["message"]
    wall = adapter.translate("bench_result", ["wall-time"], native_run, attempted=4)[0]["measurement"]
    assert wall["status"] == "success"


def test_batches_that_do_not_match_the_numbers_pyperf_stored_are_a_failed_mapping(native_run):
    workers = native_run["native"]["benchx_parts"]["workers"]
    first = next(iter(workers.values()))
    first["rows"].append(dict(first["rows"][-1]))
    measurement, info = nfev_of(native_run)
    assert measurement["reason"] == "adapter.mapping-failed" and "batches, pyperf stored" in info["message"]
    first["rows"].pop()
    first["rows"][-1]["wall"] *= 2
    measurement, info = nfev_of(native_run)
    assert measurement["reason"] == "adapter.mapping-failed" and "not the number pyperf stored" in info["message"]


# --- the listing


def listed(tmp_path, tree, text):
    (tree / "mod.py").write_text(text)
    runnable = adapter.locate(tree, "mod.py", dict(os.environ))
    adapter.list_cases(runnable, "^bench_", dict(os.environ))
    return runnable


def test_the_listing_prints_what_each_cases_meters_can_report_and_the_suite_declares_each_name_once(tmp_path, tree):
    runnable = listed(tmp_path, tree, MODULE)
    assert runnable["declared"]["nfev"] == {"unit": "1", "direction": "lower-is-better", "aggregate": "last"}
    assert set(adapter.case_quantities(runnable, "bench_result")) == {"nfev"}
    assert adapter.case_quantities(runnable, "bench_plain") == {}
    assert adapter.case_quantities(runnable, "bench_grid-0") == {}  # a function of the params: per combination
    assert set(adapter.case_quantities(runnable, "bench_grid-1")) == {"nfev"}


def test_the_listing_refuses_what_would_fail_in_every_worker(tmp_path, tree):
    def refused(text, message):
        with pytest.raises(Unsupported, match=message):
            listed(tmp_path, tree, text)

    both = "def meter(unit):\n    class M:\n        quantities = {'x': {'unit': unit}}\n        def read(s, a, b):\n            return {'x': 1}\n    return M()\n"
    refused(
        both
        + "def bench_a(): pass\nbench_a.meters = [meter('1')]\ndef bench_b(): pass\nbench_b.meters = [meter('s')]\n",
        "'x' is declared differently by bench_.* and by another benchmark",
    )
    refused(
        "class M:\n    quantities = {'gpu-time': {'unit': 'ms', 'aggregate': 'sum'}}\n    def read(s, a, b):\n"
        "        return {'gpu-time': 1}\ndef bench_a(): pass\nbench_a.meters = [M()]\n",
        "the adapter's is 's'",
    )
    refused(
        "class M:\n    quantities = {'wall-time': {'unit': 's'}}\n    def read(s, a, b):\n        return {'wall-time': 1}\n"
        "def bench_a(): pass\nbench_a.meters = [M()]\n",
        "a name benchx uses itself",
    )
    refused("def bench_a(): pass\nbench_a.meters = ['benchx:no-such']\n", "unknown meter 'benchx:no-such'")
    # what is not a meter, or would fail in every worker, is refused at listing, not as an error of every case
    refused("def bench_a(): pass\nbench_a.meters = 3\n", "a meter needs a begin")
    refused(
        "class M:\n    quantities = {'x': {'unit': '1', 'direction': 'lower'}}\n    def read(s, a, b):\n"
        "        return {'x': 1}\ndef bench_a(): pass\nbench_a.meters = [M()]\n",
        "direction must be one of",
    )
    refused(
        "class M:\n    quantities = {'x': {'unit': '1'}}\n    def reed(s, a, b):\n        return {'x': 1}\n"
        "    def begin(s):\n        pass\ndef bench_a(): pass\nbench_a.meters = [M()]\n",
        "has no read",
    )


# --- protocol and provenance


def test_asking_for_a_quantity_that_only_reads_does_not_change_the_protocol_of_the_wall_times(tmp_path, tree):
    alone = measure(tmp_path, tree, ["wall-time"], "^bench_result$", name="alone")
    with_nfev = measure(tmp_path, tree, ["wall-time", "cpu-time", "nfev"], "^bench_result$", name="with")
    protocols = [d["coordinates"]["protocol"] for d in (alone[("bench_result", "wall-time")], *with_nfev.values())]
    assert all(p == protocols[0] for p in protocols)  # one series, whatever else was asked
    assert "meters" not in protocols[0].get("pyperf", {})  # a number from the result changes no wall time


def test_a_meter_that_waits_is_in_the_protocol_without_its_version_and_not_in_the_one_that_does_not(tmp_path, tree):
    found = measure(tmp_path, tree, ["wall-time"], "^bench_(waited|plain)$")
    waited = found[("bench_waited", "wall-time")]["coordinates"]["protocol"]["pyperf"]
    (waiter,) = waited["meters"]
    assert waiter["class"].endswith("Waiter") and waiter["synchronization"] == "none, a test"
    assert "version" not in waiter  # a change to a meter's code is provenance, not a new series
    assert "meters" not in found[("bench_plain", "wall-time")]["coordinates"]["protocol"].get("pyperf", {})


def test_the_meter_that_produced_a_quantity_is_in_that_results_provenance_with_its_version(tmp_path, tree):
    found = measure(tmp_path, tree, ["wall-time", "cpu-time", "nfev"], "^bench_result$")
    meter = found[("bench_result", "nfev")]["provenance"]["info"]["meter"]
    assert meter["class"] == "benchx:result-function" and meter["version"]
    assert "meter" not in found[("bench_result", "cpu-time")]["provenance"]["info"]  # the loop's own reading
    assert "meter" not in found[("bench_result", "wall-time")]["provenance"]["info"]


def test_workers_whose_meters_that_wait_differ_do_not_make_one_series(native_run):
    runs = runs_of(native_run, "bench_result")
    described = json.loads(runs[0][1]["benchx_meters"])
    described["meters"].append({"class": "benchx:torch-wait", "synchronization": "device"})
    described["waiting"] = [len(described["meters"]) - 1]
    first = native_run["native"]["benchmarks"][0]["runs"][next(i for i, (r, _) in enumerate(runs) if r.get("values"))]
    first["metadata"]["benchx_meters"] = json.dumps(described)
    for out in adapter.translate("bench_result", ["wall-time", "nfev"], native_run, attempted=4):
        assert out["measurement"]["reason"] == "adapter.mapping-failed"
        assert "different meters that wait" in out["info"]["message"]


def test_a_change_to_a_meters_version_leaves_the_waiting_meters_of_the_protocol_as_they_were():
    described = {"meters": [{"class": "m.W", "synchronization": "device", "version": "a"}], "waiting": [0]}
    changed = {"meters": [{"class": "m.W", "synchronization": "device", "version": "b"}], "waiting": [0]}
    assert adapter._waiting(described) == adapter._waiting(changed) == [{"class": "m.W", "synchronization": "device"}]


@pytest.mark.skipif(meters.PeakRss.make() is None, reason="needs a Linux that lets the peak-RSS mark be reset")
def test_peak_rss_counts_the_result_of_a_batch_once_not_through_the_next_batch_too(tmp_path, tree):
    found = measure(tmp_path, tree, ["wall-time", "peak-rss"], "^bench_big$")
    peaks = [o["value"] for o in found[("bench_big", "peak-rss")]["measurement"]["observations"]]
    # the interpreter and one 100 MB result: a copy of the previous result kept through the batch would add 100 MB
    assert len(peaks) == 4 and all(100e6 < peak < 200e6 for peak in peaks), peaks


def test_a_worker_that_declares_a_quantity_differently_from_the_listing_is_a_failed_mapping(native_run):
    # the listing said nfev is a count; a worker that declared it in seconds would have it written as a count
    native = native_run["native"]
    (benchmark,) = native["benchmarks"]
    levels = [native["metadata"], benchmark.get("metadata", {}), *(r["metadata"] for r in benchmark["runs"])]
    for level in levels:  # pyperf moves a key every run shares to the benchmark's or the file's metadata
        if "benchx_meters" in level:
            described = json.loads(level["benchx_meters"])
            described["quantities"]["nfev"]["unit"] = "s"
            level["benchx_meters"] = json.dumps(described)
    (out,) = adapter.translate("bench_result", ["nfev"], native_run, attempted=4)
    assert out["measurement"]["reason"] == "adapter.mapping-failed"
    assert "declared nfev" in out["info"]["message"] and "'unit': 's'" in out["info"]["message"]


MIXED = textwrap.dedent("""
    BACKENDS = {"a": {"nfev": lambda result: 1}}

    def bench_b(backend):
        pass
    bench_b.params = [["a", "b"]]
    bench_b.param_names = ["backend"]
    bench_b.meters = lambda backend: BACKENDS[backend]  # nothing for "b": a KeyError
""")


def test_a_meters_function_that_fails_for_one_combination_refuses_only_a_case_that_selects_it(tmp_path, tree):
    (tree / "mod.py").write_text(MIXED)
    env = dict(os.environ)
    runnable = adapter.locate(tree, "mod.py", env)
    adapter.list_cases(runnable, r"bench_b\('a'\)", env)  # the good combination alone is listed and declared
    assert set(runnable["declared"]) == {"nfev"}
    with pytest.raises(Unsupported, match=r"cannot read the meters of bench_b-1 in mod.py: KeyError: 'b'"):
        adapter.list_cases(adapter.locate(tree, "mod.py", env), r"bench_b\('b'\)", env)
    with pytest.raises(Unsupported, match="KeyError: 'b'"):  # both selected: the one that fails refuses
        adapter.list_cases(adapter.locate(tree, "mod.py", env), "bench_b", env)
