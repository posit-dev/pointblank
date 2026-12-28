"""Tests for comparing a column of dates with a column of datetimes in pandas."""

from __future__ import annotations

import datetime

import pandas as pd
import pyarrow as pa
import pytest

import pointblank as pb

_DATES = [datetime.date(2024, 1, 1), datetime.date(2024, 1, 2), datetime.date(1500, 1, 3), None]
_DATETIMES = [
    datetime.datetime(2024, 1, 1),
    datetime.datetime(2024, 1, 2, 5),
    datetime.datetime(1500, 1, 2),
    datetime.datetime(2024, 1, 4),
]

_DATE_COLUMNS = {
    "object": pd.Series(_DATES, dtype=object),
    "date32": pd.Series(_DATES, dtype=pd.ArrowDtype(pa.date32())),
    "date64": pd.Series(_DATES, dtype=pd.ArrowDtype(pa.date64())),
}
_DATETIME_COLUMNS = {
    "numpy": pd.Series(_DATETIMES, dtype="datetime64[us]"),
    "arrow": pd.Series(_DATETIMES, dtype=pd.ArrowDtype(pa.timestamp("us"))),
    "arrow_s": pd.Series(_DATETIMES, dtype=pd.ArrowDtype(pa.timestamp("s"))),
}


@pytest.fixture(params=list(_DATE_COLUMNS))
def dates(request):
    return _DATE_COLUMNS[request.param]


@pytest.fixture(params=list(_DATETIME_COLUMNS))
def datetimes(request):
    return _DATETIME_COLUMNS[request.param]


# A date is midnight, so the first row is equal, the second is earlier, and the third is later
@pytest.mark.parametrize(
    "method, n_passed, n_passed_reversed",
    [
        ("col_vals_eq", 1, 1),
        ("col_vals_ne", 2, 2),
        ("col_vals_gt", 1, 1),
        ("col_vals_ge", 2, 2),
        ("col_vals_lt", 1, 1),
        ("col_vals_le", 2, 2),
    ],
)
def test_dates_with_datetimes(dates, datetimes, method, n_passed, n_passed_reversed) -> None:
    # (a repeated index shouldn't matter)
    tbl = pd.DataFrame({"date": dates, "time": datetimes}).set_axis([0] * 4)
    validation = pb.Validate(tbl)
    for column, value in (("date", "time"), ("time", "date")):
        for na_pass in (False, True):
            step = getattr(validation, method)
            validation = step(column, pb.col(value), na_pass=na_pass)
    validation = validation.interrogate()

    assert [step.eval_error for step in validation.validation_info] == [None] * 4
    assert list(validation.n_passed().values()) == [
        n_passed,
        n_passed + 1,
        n_passed_reversed,
        n_passed_reversed + 1,
    ]

    # The extracts have the columns of the table as they are
    extract = validation.get_data_extracts(i=1, frame=True)
    assert extract["date"].dtype == dates.dtype
    assert extract["time"].dtype == datetimes.dtype


def test_dates_between_datetimes(dates, datetimes) -> None:
    tbl = pd.DataFrame({"date": dates, "time": datetimes})
    time, date = pb.col("time"), pb.col("date")
    validation = (
        pb.Validate(tbl)
        .col_vals_between("date", time, time)
        .col_vals_between("time", datetime.date(1400, 1, 1), date)
        .col_vals_outside("date", time, time)
        .interrogate()
    )

    assert [step.eval_error for step in validation.validation_info] == [None] * 3
    assert list(validation.n_passed().values()) == [1, 2, 2]
