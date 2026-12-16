"""`bx bench`: one target, one order, one table (prototype-design.md §1).

`bx bench` is the single-target form of `bx compare`: `session.bench_target`
resolves the target and builds the order the way a comparison session does
(no round, no slot, no comparison). What is left here is the shorthand
`bx bench MODULE.py [FUNCTION ...]`, which names a Python module's checkout as
the target and the module's path in it as the suite, its asv and
pytest-benchmark counterparts `bx bench PATH --adapter asv|pytest-benchmark`, and the table that summarizes the results.
"""

import json
import logging
import statistics
from pathlib import Path

from . import core, snapshot
from .errors import SessionError
from .projection import declared_workload, said, workload_label
from .results import warning_codes

logger = logging.getLogger(__name__)


def tree_of(module: Path, tree=None) -> Path:
    """The tree being measured: --tree, else the module's git checkout, else its directory. `module`
    may be a directory (asv's benchmark directory): its checkout is looked for from itself, so a
    checkout's top directory is its own tree."""
    if tree:
        logger.debug("the shorthand's tree is %s, from --tree", Path(tree).resolve())
        return Path(tree).resolve()
    top = snapshot._run(["git", "rev-parse", "--show-toplevel"], cwd=module if module.is_dir() else module.parent)
    if top:
        logger.debug("the shorthand's tree is %s, the git checkout of %s", Path(top).resolve(), module)
        return Path(top).resolve()
    logger.info("no git checkout: the directory %s is the tree", module.parent.resolve())
    return module.parent.resolve()


def module_target(module, tree=None) -> tuple[str, str]:
    """The shorthand's target and suite: the module's tree, and the module's path in it."""
    module = Path(module).resolve()
    if not module.is_file():
        raise SessionError(f"no such module: {module}")
    return _in_tree(module, tree_of(module, tree))


def _in_tree(path: Path, root: Path) -> tuple[str, str]:
    """A shorthand's target and suite: the tree `root`, and `path` in it."""
    try:
        suite = path.relative_to(root).as_posix()
    except ValueError:
        raise SessionError(f"{path} is not inside the tree {root}; give --tree") from None
    logger.debug("the shorthand's suite is %s", suite)
    return str(root), suite


def asv_target(path, tree=None) -> tuple[str, str]:
    """The asv shorthand's target and suite. `path` is a directory holding
    asv.conf.json (its `benchmark_dir`, default `benchmarks`, is the suite) or the
    benchmark directory itself; the target is its tree, as for a module."""
    from .adapters import asv

    benchmark_dir = Path(path).resolve()
    for name in asv.CONF_NAMES:
        if (benchmark_dir / name).is_file():
            conf = asv._read_conf(benchmark_dir / name)
            logger.debug("read %s: benchmark_dir %s", benchmark_dir / name, conf.get("benchmark_dir", "benchmarks"))
            benchmark_dir = (benchmark_dir / conf.get("benchmark_dir", "benchmarks")).resolve()
            break
    if not benchmark_dir.is_dir():
        raise SessionError(f"no such benchmark directory: {benchmark_dir}")
    return _in_tree(benchmark_dir, tree_of(benchmark_dir, tree))


def tests_target(path, tree=None) -> tuple[str, str]:
    """The pytest-benchmark shorthand's target and suite: `path` is a test file or a directory of tests,
    the target is its tree (`tree_of`) and the suite its path in it."""
    path = Path(path).resolve()
    if not path.exists():
        raise SessionError(f"no such test file or directory: {path}")
    return _in_tree(path, tree_of(path, tree))


def summarize(files) -> list[dict]:
    """One row per result document among `files`."""
    rows = []
    for path in files:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        if document.get("schema_version") == core.catalog.WORK_ORDER:
            continue
        if document["measurement"].get("kind") == "condition":
            continue  # the runner's load-average sibling: a condition, not a case (schema §4.4)
        rows.append(row_of(document))
    return rows


def row_of(document: dict) -> dict:
    """The table row of one result document."""
    measurement = document["measurement"]
    quantity = measurement.get("quantity", {})
    # An observation is a number, or an object carrying one with its metadata (pyperf's).
    values = [o["value"] if isinstance(o, dict) else o for o in measurement.get("observations", [])]
    return {
        "case": workload_label(declared_workload(document)),
        "quantity": quantity.get("name"),
        "unit": quantity.get("unit", "s"),
        "status": measurement["status"] + (f" ({measurement['reason']})" if measurement.get("reason") else ""),
        "n": len(values),
        "median": statistics.median(values) if values else None,
        "mean": statistics.fmean(values) if values else None,
        "stdev": statistics.stdev(values) if len(values) > 1 else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "loops": document.get("procedure", {}).get("inner_iterations"),
        "warnings": warning_codes(document),
        "message": None if measurement["status"] == "success" else said(document),
    }


def _time(seconds) -> str:
    if seconds is None:
        return "-"
    for scale, unit in ((1, "s"), (1e-3, "ms"), (1e-6, "us"), (1e-9, "ns")):
        if seconds >= scale:
            return f"{seconds / scale:.4g} {unit}"
    return f"{seconds / 1e-9:.4g} ns"


def _value(number, unit) -> str:
    """A number of the table in its quantity's unit: seconds scaled (`_time`), bytes by powers of 1024 as the dashboard
    writes them, a count (unit `1`) as it is, any other unit written after the number."""
    if number is None:
        return "-"
    if unit == "s":
        return _time(number)
    if unit == "1":  # a count: every digit of a big one (1.234e+04 is not 12345)
        return f"{number:.4g}" if abs(number) < 1e4 else f"{number:.0f}"
    if unit == "By":
        for scale, name in ((1024**3, "GiB"), (1024**2, "MiB"), (1024, "KiB")):
            if abs(number) >= scale:
                return f"{number / scale:.4g} {name}"
        return f"{number:.4g} B"
    return f"{number:.4g} {unit}"


def render(rows, leading=()) -> str:
    """The table; `leading` names row keys to show as columns before the case. A run of more than one quantity, or of
    one that is not wall-time, has a column that says which, and every number is in its quantity's unit."""
    named = {r["quantity"] for r in rows if r.get("quantity")}
    several = len(named) > 1 or named not in (set(), {"wall-time"})
    header = (*leading, "case", *(("quantity",) if several else ()), "median", "mean ± sd", "min .. max", "n", "status")
    body = [
        (
            *(str(r[key]) for key in leading),
            r["case"],
            *((r.get("quantity") or "",) if several else ()),
            _value(r["median"], r.get("unit", "s")),
            f"{_value(r['mean'], r.get('unit', 's'))} ± {_value(r['stdev'], r.get('unit', 's'))}"
            if r["mean"] is not None
            else "-",
            f"{_value(r['min'], r.get('unit', 's'))} .. {_value(r['max'], r.get('unit', 's'))}"
            if r["min"] is not None
            else "-",
            str(r["n"]),
            r["status"] + (f"  [{', '.join(r['warnings'])}]" if r["warnings"] else ""),
        )
        for r in rows
    ]
    widths = [max(len(row[i]) for row in [header, *body]) for i in range(len(header))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in [header, *body]]
    return "\n".join([lines[0], "  ".join("-" * w for w in widths), *lines[1:]])


def split_caveats(rows) -> tuple[list[str], list[dict]]:
    """The warnings every row carries (sorted, as `bx compare` lists them) and the rows without them, so that
    `bx bench` says them once, above the table. A warning only some rows carry stays on those rows."""
    common = set.intersection(*(set(r["warnings"]) for r in rows)) if rows else set()
    return sorted(common), [{**r, "warnings": [w for w in r["warnings"] if w not in common]} for r in rows]


def failures(rows, names=3) -> str:
    """The section under the table for the cases that were not measured: what each said, `case: message`,
    cases with the same message as one line, `message (K cases: a, b, c, …)`. Empty when none has a message
    (the status column is then all there is). A row's message is one line already (`projection.said`)."""
    said_by = {}
    for row in rows:  # a case that failed in several quantities has one row each, and is one case
        if row.get("message") and row["case"] not in said_by.setdefault(row["message"], []):
            said_by[row["message"]].append(row["case"])
    if not said_by:
        return ""
    lines = [
        f"  {message} ({len(cases)} cases: {', '.join(cases[:names])}{', …' if len(cases) > names else ''})"
        if len(cases) > 1
        else f"  {cases[0]}: {message}"
        for message, cases in said_by.items()
    ]
    return "\n".join(["", f"not measured ({len({case for cases in said_by.values() for case in cases})})", *lines])
