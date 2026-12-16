"""asv benchmarks with meters: a `meters` attribute on a method, its class or its module; what the lister prints, what
the worker keeps, what the results say. The way the loop reads the numbers is the pyperf adapter's
(tests/test_pyperf_meters.py); here the asv-specific parts: where the declaration is found, a `setup` that makes every
call a batch of one, a case that is skipped, and the protocol key."""

import json
import textwrap

import pytest

from benchx import cli

SUITE = textwrap.dedent("""
    import time

    class Counts:
        # a number from the result, declared on the method
        def time_search(self):
            time.sleep(0.001)
            return {"nfev": 7}
        time_search.meters = {"nfev": lambda result: result["nfev"]}

    class OnTheClass:
        meters = {"nfev": lambda result: result["nfev"]}

        def time_search(self):
            return {"nfev": 3}

    class WithSetup:
        # setup before every call: every call is a batch of one
        meters = {"nfev": lambda result: result["nfev"]}

        def setup(self):
            self.calls = 0

        def time_search(self):
            self.calls += 1
            return {"nfev": self.calls}

    class Backends:
        params = [["numpy", "torch"]]
        param_names = ["backend"]
        # a function of the parameters on a class is a staticmethod: a plain one would be bound to the instance
        meters = staticmethod(lambda backend: {"nfev": lambda result: 1} if backend == "torch" else [])

        def time_search(self, backend):
            return {"nfev": 1}

    class Waits:
        def time_search(self):
            pass
        time_search.meters = [type("Waiter", (), {
            "quantities": {}, "protocol": {"synchronization": "none, a test"},
            "wait": lambda self, state, value: None})()]

    class NotHere:
        meters = {"nfev": lambda result: result["nfev"]}

        def setup(self):
            raise NotImplementedError  # asv: skip this benchmark

        def time_search(self):
            return {"nfev": 1}

    def time_plain():
        sum(range(100))
""")
ASV = ["bench", ".", "--adapter", "asv"]
FAST = ["--processes", "2", "--values", "2", "--warmups", "0", "--min-time", "0.001"]


@pytest.fixture
def suite(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    (root / "benchmarks").mkdir(parents=True)
    (root / "asv.conf.json").write_text('{"version": 1, "project": "json", "benchmark_dir": "benchmarks"}\n')
    (root / "benchmarks" / "__init__.py").write_text("")
    (root / "benchmarks" / "bm.py").write_text(SUITE)
    monkeypatch.chdir(root)
    return root


def measure(root, filter_, quantities, key="m", extra=()):
    """{(case, parameters, quantity): result document}."""
    code = cli.main(
        [*ASV, "--filter", filter_, "--quantity", ",".join(quantities), "--run-key", key, "--no-ingest", *FAST, *extra]
    )
    assert code == cli.EXIT_OK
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


def test_a_declaration_on_the_method_or_on_the_class_gives_the_quantity_beside_the_wall_time(suite):
    found = measure(suite, "Counts|OnTheClass", ["wall-time", "host-time", "nfev"])
    for case, expected in (("bm.Counts.time_search", 7), ("bm.OnTheClass.time_search", 3)):
        by_quantity = {q: d for (c, _, q), d in found.items() if c == case}
        assert set(by_quantity) == {"wall-time", "host-time", "nfev"}
        assert {d["measurement"]["status"] for d in by_quantity.values()} == {"success"}
        assert {o["value"] for o in by_quantity["nfev"]["measurement"]["observations"]} == {expected}
        assert by_quantity["nfev"]["measurement"]["quantity"]["unit"] == "1"
        wall = [o["value"] for o in by_quantity["wall-time"]["measurement"]["observations"]]
        host = [o["value"] for o in by_quantity["host-time"]["measurement"]["observations"]]
        assert host == pytest.approx(wall, rel=1e-9)  # nothing waits: the host time is the wall time


def test_a_setup_before_every_call_makes_every_call_a_batch_of_one_and_the_last_number_is_the_last_calls(suite):
    found = measure(suite, "WithSetup", ["wall-time", "host-time", "nfev"])
    nfev = found[("bm.WithSetup.time_search", "{}", "nfev")]["measurement"]
    assert nfev["status"] == "success"
    assert {o["value"] for o in nfev["observations"]} == {1}  # setup reset the count before each call: one call each
    host = found[("bm.WithSetup.time_search", "{}", "host-time")]["measurement"]
    wall = found[("bm.WithSetup.time_search", "{}", "wall-time")]["measurement"]
    assert [o["value"] for o in host["observations"]] == pytest.approx(
        [o["value"] for o in wall["observations"]], rel=1e-9
    )


def test_a_function_of_the_parameters_gives_each_case_its_own_meters(suite):
    found = measure(suite, "Backends", ["wall-time", "nfev"])
    torch = found[("bm.Backends.time_search", json.dumps({"backend": "'torch'"}, sort_keys=True), "nfev")]
    numpy = found[("bm.Backends.time_search", json.dumps({"backend": "'numpy'"}, sort_keys=True), "nfev")]
    assert torch["measurement"]["status"] == "success"
    assert (numpy["measurement"]["status"], numpy["measurement"]["reason"]) == ("skipped", "harness.not-applicable")
    assert numpy["measurement"]["quantity"]["unit"] == "1"  # the suite's declaration, though this case has no meter


def test_a_case_the_benchmark_skips_still_has_a_result_for_a_quantity_the_suite_declared(suite):
    found = measure(suite, "NotHere", ["wall-time", "nfev"])
    for quantity in ("wall-time", "nfev"):
        measurement = found[("bm.NotHere.time_search", "{}", quantity)]["measurement"]
        assert (measurement["status"], measurement["reason"]) == ("skipped", "harness.skipped")
    assert found[("bm.NotHere.time_search", "{}", "nfev")]["measurement"]["quantity"]["unit"] == "1"


def test_a_meter_that_waits_is_in_the_asv_protocol_and_a_number_from_the_result_is_not(suite):
    found = measure(suite, "Waits|Counts", ["wall-time", "nfev"])
    waited = found[("bm.Waits.time_search", "{}", "wall-time")]["coordinates"]["protocol"]["asv"]
    (waiter,) = waited["meters"]
    assert waiter["class"].endswith("Waiter") and waiter["synchronization"] == "none, a test"
    counted = found[("bm.Counts.time_search", "{}", "wall-time")]["coordinates"]["protocol"]["asv"]
    assert "meters" not in counted
    assert counted == found[("bm.Counts.time_search", "{}", "nfev")]["coordinates"]["protocol"]["asv"]


def test_a_quantity_no_benchmark_declares_is_refused_before_any_case_runs(suite, caplog):
    code = cli.main(
        [*ASV, "--filter", "Counts", "--quantity", "wall-time,nfef", "--run-key", "typo", "--no-ingest", *FAST]
    )
    assert code != cli.EXIT_OK
    assert "declares 'nfef'" in caplog.text and "declared by the selected benchmarks: nfev" in caplog.text
    written = [p.name for p in (suite / "results" / "typo").glob("*.json") if not p.name.startswith("workorder-")]
    assert written == []  # the log and the work order are there; no case ran


def test_the_listing_refuses_a_benchmark_whose_meters_cannot_be_read(suite):
    (suite / "benchmarks" / "bm.py").write_text(
        "class Bad:\n    def time_x(self):\n        pass\n    time_x.meters = ['benchx:no-such']\n"
    )
    code = cli.main([*ASV, "--filter", "Bad", "--run-key", "bad", "--no-ingest", *FAST])
    assert code != cli.EXIT_OK


def test_the_unbatched_detail_in_the_case_line_quotes_wall_times_whatever_quantity_comes_first(suite, caplog):
    (suite / "benchmarks" / "bm.py").write_text(
        textwrap.dedent("""
            class Inner:
                quantities = {"inner-time": {"unit": "s", "aggregate": "last"}}

                def read(self, state, value):
                    return {"inner-time": 0.5}

            class Unbatched:
                def setup(self):
                    self.x = 1

                def time_x(self):
                    return self.x

                time_x.meters = [Inner()]
        """)
    )
    measure(suite, "Unbatched", ["inner-time", "wall-time"])
    line = next(line for line in caplog.text.splitlines() if "setup-per-call-unbatched: median" in line)
    median = float(line.split("median ")[1].split(" s")[0])
    assert median < 0.01, line  # microseconds of wall time, not the 0.5 s the meter reported


def test_a_timer_that_does_not_count_waiting_is_refused_with_a_meter_that_waits(suite):
    (suite / "benchmarks" / "bm.py").write_text(
        textwrap.dedent("""
            import time

            class Waiter:
                quantities = {}

                def wait(self, state, value):
                    time.sleep(0.01)

            class Clocked:
                timer = time.process_time

                def time_x(self):
                    pass

                time_x.meters = [Waiter()]

            class Wall:
                def time_x(self):
                    pass

                time_x.meters = [Waiter()]
        """)
    )
    found = measure(suite, "Wall", ["wall-time"], key="wall")
    wall = found[("bm.Wall.time_x", "{}", "wall-time")]["measurement"]
    assert wall["status"] == "success" and min(o["value"] for o in wall["observations"]) > 0.009  # the wait counts
    code = cli.main([*ASV, "--filter", "Clocked", "--run-key", "clocked", "--no-ingest", *FAST])
    assert code == cli.EXIT_OK  # bx bench exits 0 when a case fails; the result says so
    (doc,) = [
        d
        for d in (json.loads(p.read_text()) for p in (suite / "results" / "clocked").glob("*.json"))
        if d.get("measurement") and d["measurement"].get("kind") != "condition"
    ]
    assert doc["measurement"]["status"] == "error"
    assert "needs a wall clock" in doc["provenance"]["info"]["message"]


def test_a_meters_function_that_fails_for_one_combination_refuses_only_a_case_that_selects_it(suite, caplog):
    (suite / "benchmarks" / "bm.py").write_text(
        textwrap.dedent("""
            BACKENDS = {"a": {"nfev": lambda result: 1}}

            class Mixed:
                params = [["a", "b"]]
                param_names = ["backend"]
                meters = staticmethod(lambda backend: BACKENDS[backend])  # nothing for "b": a KeyError

                def time_x(self, backend):
                    return {}
        """)
    )
    good = measure(suite, r"Mixed.*\('a'\)", ["wall-time", "nfev"], key="good")
    assert good[("bm.Mixed.time_x", json.dumps({"backend": "'a'"}), "nfev")]["measurement"]["status"] == "success"
    code = cli.main([*ASV, "--filter", "Mixed", "--run-key", "both", "--no-ingest", *FAST])
    assert code != cli.EXIT_OK and "KeyError: 'b'" in caplog.text
