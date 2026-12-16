"""The `bx bench` table when a run has quantities other than a time: which quantity a row is, and its unit."""

from benchx import bench


def result(quantity, unit, values, name="bench_search"):
    return {
        "coordinates": {"workload": {"name": name}},
        "measurement": {
            "quantity": {"name": quantity, "unit": unit},
            "status": "success",
            "observations": [{"value": v, "ordinal": i} for i, v in enumerate(values)],
        },
        "provenance": {"info": {}},
    }


def table(*documents):
    return bench.render([bench.row_of(d) for d in documents]).splitlines()


def test_one_time_quantity_is_the_table_it_always_was():
    lines = table(result("wall-time", "s", [0.002, 0.003]))
    assert lines[0].split() == ["case", "median", "mean", "±", "sd", "min", "..", "max", "n", "status"]  # no quantity
    assert lines[2].split()[:3] == ["bench_search", "2.5", "ms"]


def test_a_run_of_several_quantities_says_which_each_row_is_and_writes_each_in_its_unit():
    lines = table(
        result("wall-time", "s", [0.002, 0.002]),
        result("nfev", "1", [50, 50]),
        result("traced-peak", "By", [1_000_000, 1_000_000]),
        result("gpu-power", "W", [250.5, 251.5]),
    )
    assert lines[0].split()[:2] == ["case", "quantity"]
    rows = {line.split()[1]: line for line in lines[2:]}
    assert " 2 ms " in rows["wall-time"] and " ms " in rows["wall-time"]
    assert rows["nfev"].split()[2:5] == ["50", "50", "±"]  # a count has no unit to write, and no "s"
    assert "976.6 KiB" in rows["traced-peak"] and "50 s" not in rows["traced-peak"]  # as the dashboard writes bytes
    assert "251 W" in rows["gpu-power"]  # a unit the table does not know is written after the number


def test_a_run_of_one_count_is_written_as_counts_not_as_seconds_and_says_which_quantity_it_is():
    (header, rule, row) = table(result("nfev", "1", [7, 7]))
    assert header.split()[:2] == ["case", "quantity"] and row.split()[:3] == ["bench_search", "nfev", "7"]


def test_a_run_of_one_quantity_that_is_not_the_wall_time_says_which_it_is_even_when_it_is_a_time():
    (header, rule, row) = table(result("host-time", "s", [0.002, 0.002]))
    assert header.split()[:2] == ["case", "quantity"] and row.split()[1] == "host-time"


def test_a_result_with_no_quantity_is_a_time_as_before():
    document = result("wall-time", "s", [0.002])
    del document["measurement"]["quantity"]
    assert bench.row_of(document)["unit"] == "s" and "2 ms" in table(document)[2]


def test_a_big_count_keeps_its_digits():
    assert bench._value(12345, "1") == "12345" and bench._value(123456.0, "1") == "123456"
    assert bench._value(9999, "1") == "9999" and bench._value(0.5, "1") == "0.5"
