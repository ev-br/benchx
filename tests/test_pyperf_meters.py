"""The pyperf adapter's worker side with meters: what a worker keeps beside the numbers pyperf stores, and how the
adapter hands it on.

A case is run through `run_case` with `quantities` and the native dict is read: nothing here goes through the runner,
which does not yet accept a quantity other than wall-time (that is the next step)."""

import json
import os
import textwrap
from types import SimpleNamespace

import pytest

from benchx.adapters import benchx_meters as meters
from benchx.adapters import pyperf as adapter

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
        # which process builds the meters: one that was given --worker
        with open(os.environ["WHERE"], "a") as f:
            f.write("--worker" if "--worker" in sys.argv else "manager")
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
        assert described["meters"] == [{"class": "benchx:result-function"}]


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


def test_only_a_worker_builds_the_meters(tmp_path, tree):
    where = tmp_path / "where.txt"
    run(tmp_path, tree, "bench_built_where", ["wall-time", "cpu-time"], env={"WHERE": str(where)})
    built = where.read_text().split()
    assert built and set(built) == {"--worker"}  # the manager never called the function that makes them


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
