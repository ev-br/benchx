"""The loop with no meters is the loop the adapters had before meters: not a similar one, the same code.

`timed_loop(func)` with no meters and no `host` must cost a fast function nothing more than it did, so its `run`
is compared, instruction for instruction, with the one the branch had at 5cfea83 (kept below as text, so the test
needs no git history)."""

import pytest

from benchx.adapters import benchx_params as params

# `timed_loop` of benchx_params.py at commit 5cfea83, verbatim.
REFERENCE = '''
def timed_loop(func, args=(), timer=time.perf_counter, keep_gc=False, kwargs=None):
    """pyperf's `time_func(loops)` for `func(*args, **kwargs)`: one clock reading before and one after a
    batch of calls, as pyperf's `bench_func` does, with the collector off while they run unless `keep_gc`.
    What the last call returned is `run.last`, set once the clock has stopped: the loop stores nothing
    at the other calls, so a very fast function reads no slower for it. The arguments are bound once with
    `functools.partial`; a call without any is a plain call, which a `partial` would make slower."""
    if args or kwargs:
        func = functools.partial(func, *args, **(kwargs or {}))

    def run(loops):
        local_func, local_timer = func, timer  # fast locals, as in pyperf's loop
        enabled = gc.isenabled()
        if not keep_gc:
            gc.disable()
        try:
            if loops != 1:
                calls = range(loops - 1)  # made before the clock starts
                start = local_timer()
                for _ in calls:
                    local_func()
                value = local_func()
            else:
                start = local_timer()
                value = local_func()
            elapsed = local_timer() - start
            run.last = value
            return elapsed
        finally:
            if enabled:
                gc.enable()

    run.last = None  # until a batch has run
    return run
'''


def reference_run(func):
    # With the module's own imports in the source: the compiler emits a different (equivalent) call sequence for
    # `gc.isenabled()` when it knows `gc` is an imported module, so the text must be compiled as the module is.
    namespace = {}
    exec("import functools\nimport gc\nimport time\n" + REFERENCE, namespace)
    return namespace["timed_loop"](func)


def code_of(run):
    code = run.__code__
    return {
        "co_code": code.co_code,
        "co_consts": code.co_consts,
        "co_names": code.co_names,
        "co_varnames": code.co_varnames,
        "co_freevars": code.co_freevars,
        "co_exceptiontable": code.co_exceptiontable,
    }


def func():
    return None


@pytest.mark.parametrize(
    "part", ["co_code", "co_consts", "co_names", "co_varnames", "co_freevars", "co_exceptiontable"]
)
def test_the_loop_with_no_meters_has_the_code_it_had_before_meters(part):
    assert code_of(params.timed_loop(func))[part] == code_of(reference_run(func))[part]


def test_a_call_without_arguments_hands_the_function_itself_to_the_loop():
    run = params.timed_loop(func)
    assert func in [cell.cell_contents for cell in run.__closure__ if callable(cell.cell_contents)]


def test_the_loop_with_no_meters_has_no_meter_attributes():
    run = params.timed_loop(func)
    assert not any(hasattr(run, name) for name in ("parts", "errors", "units", "meters"))  # callers use getattr
    assert run.last is None
