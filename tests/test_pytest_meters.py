"""pytest-benchmark tests with meters: `@pytest.mark.benchx(meters=...)`; what the lister prints, what the worker keeps,
what the results say. The way the loop's numbers are mapped is the pyperf adapter's (tests/test_pyperf_meters.py);
here the pytest-specific parts: the mark, a parametrization's mark over the function's, `pedantic` with a setup
(every call a batch of one, combined by the aggregates), a case that is skipped, and the protocol key."""

import json
import textwrap

import pytest

from benchx import cli
from benchx.adapters import benchx_meters as meters

SUITE = textwrap.dedent("""
    import time
    import pytest

    COUNT = {"nfev": lambda result: result["nfev"]}

    @pytest.mark.benchx(meters=COUNT)
    def test_counts(benchmark):
        benchmark(lambda: time.sleep(0.001) or {"nfev": 7})

    class Calls:
        # reports 1 for every batch it measures; summed over the calls of a value, divided by their number: 1
        quantities = {"ncalls": {"unit": "1", "aggregate": "sum"}}

        def read(self, state, value):
            return {"ncalls": 1}

    @pytest.mark.benchx(meters=[Calls()])
    def test_pedantic(benchmark):
        benchmark.pedantic(lambda n: n, setup=lambda: ((1,), {}))

    @pytest.mark.benchx(meters=COUNT)
    @pytest.mark.parametrize("backend", [
        "numpy",
        pytest.param("torch", marks=pytest.mark.benchx(meters={"calls": lambda result: 1})),
    ])
    def test_backends(benchmark, backend):
        benchmark(lambda: {"nfev": 1})

    @pytest.mark.benchx(meters=lambda backend: {"nfev": lambda result: 1} if backend == "torch" else [])
    @pytest.mark.parametrize("backend", ["numpy", "torch"])
    def test_of_the_parameters(benchmark, backend):
        benchmark(lambda: {"nfev": 1})

    class Waiter:
        quantities = {}
        protocol = {"synchronization": "none, a test"}

        def wait(self, state, value):
            pass

    @pytest.mark.benchx(meters=[Waiter()])
    def test_waits(benchmark):
        benchmark(lambda: None)

    @pytest.mark.benchx(meters=COUNT)
    def test_not_here(benchmark):
        pytest.skip("not today")

    def test_plain(benchmark):
        benchmark(lambda: None)
""")
PB = ["bench", "benchmarks", "--adapter", "pytest-benchmark", "--no-project"]
FAST = ["--processes", "2", "--values", "2", "--warmups", "0", "--min-time", "0.001"]
FILE = "benchmarks/test_bm.py"


@pytest.fixture
def suite(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    (root / "benchmarks").mkdir(parents=True)
    (root / "benchmarks" / "test_bm.py").write_text(SUITE)
    monkeypatch.chdir(root)
    return root


def measure(root, filter_, quantities, key="m"):
    """{(workload, parameters, quantity): result document}."""
    args = [*PB, "--tree", str(root), "--filter", filter_, "--quantity", ",".join(quantities)]
    assert cli.main([*args, "--run-key", key, "--no-ingest", *FAST]) == cli.EXIT_OK
    docs = [json.loads(p.read_text()) for p in (root / "results" / key).glob("*.json")]
    return {
        (
            d["coordinates"]["workload"]["name"],
            json.dumps(d["coordinates"]["workload"].get("parameters", {}), sort_keys=True),
            d["measurement"]["quantity"]["name"],
        ): d
        for d in docs
        if d.get("measurement") and d["measurement"].get("kind") != "condition"
    }


def test_a_mark_on_the_test_gives_the_quantity_beside_the_wall_time(suite):
    found = measure(suite, "test_counts", ["wall-time", "host-time", "nfev"])
    name = f"{FILE}::test_counts"
    assert {d["measurement"]["status"] for d in found.values()} == {"success"}
    assert {o["value"] for o in found[(name, "{}", "nfev")]["measurement"]["observations"]} == {7}
    wall = [o["value"] for o in found[(name, "{}", "wall-time")]["measurement"]["observations"]]
    host = [o["value"] for o in found[(name, "{}", "host-time")]["measurement"]["observations"]]
    assert host == pytest.approx(wall, rel=1e-9)  # nothing waits: the host time is the wall time


def test_pedantic_with_a_setup_makes_every_call_a_batch_of_one_combined_by_the_aggregates(suite):
    found = measure(suite, "test_pedantic", ["wall-time", "host-time", "ncalls"])
    name = f"{FILE}::test_pedantic"
    ncalls = found[(name, "{}", "ncalls")]["measurement"]
    assert ncalls["status"] == "success" and len(ncalls["observations"]) == 4
    # every call is a batch of one that reports 1; a sum over the `loops` calls, divided by `loops`, is 1
    assert [o["value"] for o in ncalls["observations"]] == pytest.approx([1.0] * 4)
    wall = [o["value"] for o in found[(name, "{}", "wall-time")]["measurement"]["observations"]]
    host = [o["value"] for o in found[(name, "{}", "host-time")]["measurement"]["observations"]]
    assert host == pytest.approx(wall, rel=1e-9)  # per-call host times add up as the per-call wall times do


def test_a_parametrizations_mark_overrides_the_functions_mark(suite):
    found = measure(suite, "test_backends", ["wall-time", "nfev", "calls"])
    name = f"{FILE}::test_backends"
    numpy, torch = (json.dumps({"backend": f"'{b}'"}) for b in ("numpy", "torch"))
    assert found[(name, numpy, "nfev")]["measurement"]["status"] == "success"
    assert found[(name, numpy, "calls")]["measurement"]["reason"] == "harness.not-applicable"
    assert found[(name, torch, "calls")]["measurement"]["status"] == "success"  # the parametrization's mark wins
    assert found[(name, torch, "nfev")]["measurement"]["reason"] == "harness.not-applicable"  # not the function's


def test_meters_that_are_a_function_of_the_parameters_give_each_case_its_own(suite):
    found = measure(suite, "test_of_the_parameters", ["wall-time", "nfev"])
    name = f"{FILE}::test_of_the_parameters"
    torch, numpy = (json.dumps({"backend": f"'{b}'"}) for b in ("torch", "numpy"))
    assert found[(name, torch, "nfev")]["measurement"]["status"] == "success"
    assert found[(name, numpy, "nfev")]["measurement"]["reason"] == "harness.not-applicable"
    assert found[(name, numpy, "nfev")]["measurement"]["quantity"]["unit"] == "1"  # the suite's declaration


def test_a_test_that_skips_still_has_a_result_for_a_quantity_the_suite_declared(suite):
    found = measure(suite, "test_not_here", ["wall-time", "nfev"])
    for quantity in ("wall-time", "nfev"):
        measurement = found[(f"{FILE}::test_not_here", "{}", quantity)]["measurement"]
        assert (measurement["status"], measurement["reason"]) == ("skipped", "harness.skipped")
    assert found[(f"{FILE}::test_not_here", "{}", "nfev")]["measurement"]["quantity"]["unit"] == "1"


def test_a_meter_that_waits_is_in_the_protocol_and_a_number_from_the_result_is_not(suite):
    found = measure(suite, "test_waits|test_counts", ["wall-time", "nfev"])
    waited = found[(f"{FILE}::test_waits", "{}", "wall-time")]["coordinates"]["protocol"]["pytest_benchmark"]
    (waiter,) = waited["meters"]
    assert waiter["class"].endswith("Waiter") and waiter["synchronization"] == "none, a test"
    counted = found[(f"{FILE}::test_counts", "{}", "wall-time")]["coordinates"]["protocol"]["pytest_benchmark"]
    assert "meters" not in counted


def test_the_benchx_mark_is_registered_so_pytest_does_not_warn_about_it(suite):
    measure(suite, "test_counts", ["wall-time", "nfev"])
    said = [p.read_text() for p in (suite / "results" / "m" / "artifacts").glob("*/*.stdout")]  # the workers' output
    assert said and not any("PytestUnknownMarkWarning" in text for text in said)


def test_a_quantity_no_test_declares_is_refused_before_any_case_runs(suite, caplog):
    args = [*PB, "--tree", str(suite), "--filter", "test_counts", "--quantity", "wall-time,nfef"]
    assert cli.main([*args, "--run-key", "typo", "--no-ingest", *FAST]) != cli.EXIT_OK
    assert "declares 'nfef'" in caplog.text and "declared by the selected benchmarks: nfev" in caplog.text
    written = [p.name for p in (suite / "results" / "typo").glob("*.json") if not p.name.startswith("workorder-")]
    assert written == []


def test_the_listing_refuses_a_test_whose_meters_cannot_be_read(suite):
    (suite / "benchmarks" / "test_bm.py").write_text(
        "import pytest\n\n@pytest.mark.benchx(meters=['benchx:no-such'])\ndef test_bad(benchmark):\n    benchmark(len, [])\n"
    )
    args = [*PB, "--tree", str(suite), "--filter", "test_bad"]
    assert cli.main([*args, "--run-key", "bad", "--no-ingest", *FAST]) != cli.EXIT_OK


SCOPES = textwrap.dedent("""
    import pytest

    pytestmark = pytest.mark.benchx(meters={"nfev": lambda result: 1, "from_module": lambda result: 1})

    @pytest.mark.benchx(meters={"nfev": lambda result: 3})
    def test_top(benchmark):
        benchmark(lambda: None)

    def test_bare(benchmark):
        benchmark(lambda: None)

    class TestInner:
        pytestmark = pytest.mark.benchx(meters={"nfev": lambda result: 2})

        def test_in_class(self, benchmark):
            benchmark(lambda: None)

        @pytest.mark.benchx(meters={"nfev": lambda result: 4})
        def test_both(self, benchmark):
            benchmark(lambda: None)
""")


def test_the_closest_declaration_wins_the_function_over_the_class_over_the_module(suite):
    (suite / "benchmarks" / "test_scope.py").write_text(SCOPES)
    found = measure(suite, "test_scope", ["wall-time", "nfev"])
    seen = {
        name.split("::", 1)[1]: {o["value"] for o in doc["measurement"]["observations"]}
        for (name, _, quantity), doc in found.items()
        if quantity == "nfev"
    }
    assert seen == {"test_top": {3}, "test_bare": {1}, "TestInner::test_in_class": {2}, "TestInner::test_both": {4}}
    # a name only the module declares is reported by the tests that fall back to it, and by no other
    only = measure(suite, "test_scope.py::test_bare$", ["wall-time", "from_module"], key="only")
    assert only[("benchmarks/test_scope.py::test_bare", "{}", "from_module")]["measurement"]["status"] == "success"


STACKED = textwrap.dedent("""
    import pytest

    @pytest.mark.benchx(meters=lambda n, backend: {"nfev": lambda result: n} if backend == "torch" else [])
    @pytest.mark.parametrize("n", [1, 2])
    @pytest.mark.parametrize("backend", ["numpy", "torch"])
    def test_stacked(benchmark, n, backend):
        benchmark(lambda: None)
""")


def test_a_function_of_the_parameters_gets_them_in_the_order_of_the_tests_arguments(suite):
    # pytest keeps stacked parametrizations in the reverse order (backend, n): the test's signature says (n, backend)
    (suite / "benchmarks" / "test_stacked.py").write_text(STACKED)
    found = measure(suite, "test_stacked", ["wall-time", "nfev"])
    by_case = {
        tuple(json.loads(parameters)[k] for k in ("backend", "n")): doc["measurement"]
        for (_, parameters, quantity), doc in found.items()
        if quantity == "nfev"
    }
    assert set(by_case) == {("'numpy'", "1"), ("'numpy'", "2"), ("'torch'", "1"), ("'torch'", "2")}
    assert by_case[("'numpy'", "1")]["reason"] == "harness.not-applicable"
    assert {o["value"] for o in by_case[("'torch'", "2")]["observations"]} == {2}  # n was the number given
    assert {o["value"] for o in by_case[("'torch'", "1")]["observations"]} == {1}


BIG = textwrap.dedent("""
    def test_pedantic_big(benchmark):
        benchmark.pedantic(lambda: b"x" * 100_000_000, setup=lambda: ((), {}))
""")


@pytest.mark.skipif(meters.PeakRss.make() is None, reason="needs a Linux that lets the peak-RSS mark be reset")
def test_pedantic_with_a_setup_does_not_add_a_result_to_the_peak_memory_for_every_call(suite):
    (suite / "benchmarks" / "test_big.py").write_text(BIG)
    found = measure(suite, "test_big", ["wall-time", "peak-rss"])
    peaks = [
        o["value"]
        for o in found[("benchmarks/test_big.py::test_pedantic_big", "{}", "peak-rss")]["measurement"]["observations"]
    ]
    # the interpreter and one 100 MB result; a loop per call that keeps its result adds 100 MB for every call
    assert len(peaks) == 4 and all(100e6 < peak < 200e6 for peak in peaks), peaks
