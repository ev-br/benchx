"""How a benchmark callable is timed (`benchx_timing`): one rule for the pyperf and asv adapters.

The collector, the clock and the setup hooks of a timed call. None of this needs pyperf: `time_func`
is called here as pyperf would call it.
"""

import gc
import hashlib
import importlib.util
import itertools
import json
import textwrap

import pytest

from benchx import config, harnesses
from benchx.adapters import benchx_timing as timing
from benchx.adapters import gbench
from benchx.adapters.base import Unsupported

_counter = itertools.count()


def module(tmp_path, text):
    """A module made of `text`, in a file of its own (inspect reads source files)."""
    path = tmp_path / f"t{next(_counter)}.py"
    path.write_text(textwrap.dedent(text))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def timed(tmp_path, text, name="bench", index=None):
    return timing.function(module(tmp_path, text), name, index)


GC_PROBE = """
    import gc

    seen = []

    def bench():
        seen.append(gc.isenabled())
"""


@pytest.fixture
def collector_on():
    enabled = gc.isenabled()
    gc.enable()
    yield
    if not enabled:
        gc.disable()


def test_the_collector_is_off_while_calls_are_timed_by_default(tmp_path, collector_on):
    bench = timed(tmp_path, GC_PROBE)
    assert bench.timing()["gc"] is None  # the benchmark says nothing: the order's policy applies
    bench.time_func()(3)
    assert bench.func.__globals__["seen"] == [False] * 3
    assert gc.isenabled()  # and back on afterwards


def test_the_orders_policy_applies_to_a_benchmark_that_declares_none(tmp_path, collector_on):
    bench = timed(tmp_path, GC_PROBE)
    bench.default_gc(True)
    bench.time_func()(2)
    assert bench.func.__globals__["seen"] == [True, True]


@pytest.mark.parametrize("declared, order, expected", [(True, False, True), (False, True, False)])
def test_a_declared_gc_enabled_wins_over_the_order(tmp_path, collector_on, declared, order, expected):
    bench = timed(tmp_path, GC_PROBE + f"\n    bench.gc_enabled = {declared}\n")
    bench.default_gc(order)
    bench.time_func()(2)
    assert bench.func.__globals__["seen"] == [expected] * 2
    assert bench.timing()["gc"] == ("enabled" if declared else "disabled")


def test_a_module_level_gc_enabled_applies_to_its_functions(tmp_path, collector_on):
    bench = timed(tmp_path, GC_PROBE + "\n    gc_enabled = True\n")
    bench.time_func()(1)
    assert bench.func.__globals__["seen"] == [True]


def test_the_benchmarks_own_clock_is_read(tmp_path):
    bench = timed(
        tmp_path,
        """
        ticks = iter(range(0, 100, 10))

        def tick():
            return next(ticks)

        def bench():
            pass

        bench.timer = tick
        """,
    )
    assert bench.time_func()(5) == 10  # two readings of the declared clock, nothing else
    assert bench.timing()["timer"] == "tick"
    assert timed(tmp_path, "def bench():\n    pass\n").timing()["timer"] == "perf_counter"


def test_setup_runs_before_every_call_outside_the_timer(tmp_path):
    bench = timed(
        tmp_path,
        """
        import itertools
        clock = itertools.count()
        state = {}

        def setup():
            state["data"] = [1]
            for _ in range(100):  # setup's own readings would show up in the total
                next(clock)

        def bench():
            state["data"].pop()  # fails unless every call sees a fresh setup

        bench.timer = lambda: next(clock)
        bench.setup_scope = "call"
        """,
    )
    assert bench.timing()["setup_scope"] == "call"
    bench.setup()  # the driver runs the first setup
    assert bench.time_func()(4) == 4  # one tick per timed call: setup's ticks fall outside


def test_sample_scope_shares_one_setup_across_a_values_calls(tmp_path):
    bench = timed(
        tmp_path,
        """
        calls = []

        def setup():
            calls.append("setup")

        def bench():
            calls.append("call")

        setup_scope = "sample"
        """,
    )
    bench.setup()
    run = bench.time_func()
    run(2)
    run(2)
    assert bench.func.__globals__["calls"] == ["setup", "call", "call", "setup", "call", "call"]


def test_a_functions_setup_runs_once_per_value_unless_it_declares_call(tmp_path):
    text = "def setup():\n    pass\n\ndef bench():\n    pass\n"
    assert timed(tmp_path, text).timing()["setup_scope"] == "sample"
    assert timed(tmp_path, text + "\nbench.setup_scope = 'call'\n").timing()["setup_scope"] == "call"
    mod = module(tmp_path, text)
    assert timing.Timed(mod.bench, [mod.bench, mod]).timing()["setup_scope"] == "call"  # the asv adapter's default


def test_skip_params_and_not_implemented_skip(tmp_path):
    text = """
        def bench(n):
            pass

        bench.params = [1, 2]
        bench.skip_params = [(2,)]
    """
    timed(tmp_path, text, index=0).setup()
    with pytest.raises(timing.Skipped, match="skip_params"):
        timed(tmp_path, text, index=1).setup()
    with pytest.raises(timing.Skipped, match="NotImplementedError"):
        timed(tmp_path, "def setup():\n    raise NotImplementedError\n\ndef bench():\n    pass\n").setup()


def test_a_functions_parameters_are_its_own_not_its_modules(tmp_path):
    bench = timed(tmp_path, "params = [7, 8]\n\ndef bench(n=0):\n    pass\n\nbench.params = [1, 2]\n", index=1)
    assert bench.current == (2,)


def test_the_version_of_a_function_without_hooks_is_unchanged(tmp_path):
    mod = module(tmp_path, "def bench():\n    # a comment counts\n    return 1\n")
    # the hash pyperf-adapter results have always recorded: results made before stay comparable
    source = "def bench():\n    # a comment counts\n    return 1"
    assert timing.function(mod, "bench").version == hashlib.sha256(source.encode()).hexdigest()


def test_a_setup_hook_is_part_of_the_version(tmp_path):
    plain = timed(tmp_path, "def bench():\n    pass\n").version
    hooked = timed(tmp_path, "def setup():\n    pass\n\ndef bench():\n    pass\n").version
    assert hooked != plain
    assert timed(tmp_path, "def bench():\n    pass\n\nbench.version = 'v2'\n").version == "v2"


def test_a_version_name_in_the_module_is_not_the_functions_version(tmp_path):
    plain = timed(tmp_path, "def bench():\n    pass\n").version
    imported = timed(tmp_path, "from importlib.metadata import version\n\ndef bench():\n    pass\n")
    assert imported.version == plain  # not "<function version at 0x...>", which differs in every process
    assert timed(tmp_path, "version = '9'\n\ndef bench():\n    pass\n").version == plain


@pytest.mark.parametrize(
    "text, problem",
    [
        (
            "def setup():\n    pass\n\nsetup_scope = 'value'\n",
            "setup_scope must be one of 'call', 'sample', not 'value'",
        ),
        ("gc_enabled = 'yes'\n", "gc_enabled must be True or False, not 'yes'"),
        ("timer = 3\n", "timer must be a clock to call, not 3"),
    ],
)
def test_what_cannot_be_timed_as_declared(tmp_path, text, problem):
    assert timed(tmp_path, text + "\ndef bench():\n    pass\n").timing()["problem"] == problem


# --- precision.gc: benchx.conf.json, the order, the adapters ------------------------------


def test_the_config_file_sets_the_orders_gc_and_no_flag_does(tmp_path):
    (tmp_path / "benchx.conf.json").write_text(
        json.dumps(
            {
                "schema_version": "benchx/config/0.1.0",
                "adapter": {"name": "pyperf", "precision": {"gc": "enabled"}},
            }
        )
    )
    cfg = config.load(tmp_path)
    assert harnesses.PYPERF.precision({}, cfg.adapter["precision"])["gc"] == "enabled"
    assert harnesses.ASV.precision({}, cfg.adapter["precision"])["gc"] == "enabled"
    assert harnesses.PYPERF.precision({})["gc"] == "disabled"  # stated in every order
    assert "gc" not in harnesses.PYPERF.FLAGS and "gc" not in harnesses.ASV.FLAGS


def test_a_gc_value_the_schema_does_not_know_is_refused(tmp_path):
    (tmp_path / "benchx.conf.json").write_text(
        json.dumps({"schema_version": "benchx/config/0.1.0", "adapter": {"name": "pyperf", "precision": {"gc": "off"}}})
    )
    with pytest.raises(config.ConfigError, match="gc"):
        config.load(tmp_path)


def test_google_benchmark_refuses_gc():
    with pytest.raises(Unsupported, match="no garbage collector"):
        gbench.protocol({"repetitions": 3, "gc": "disabled"})


def test_the_template_states_gc():
    assert config.template("pyperf")["adapter"]["precision"]["gc"] == "disabled"
