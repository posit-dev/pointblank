"""
The geospatial steps on the executors of a PySpark DataFrame.

A binary (WKB) or text (WKT) geometry column of a PySpark DataFrame is checked where it is, with
shapely in pandas UDFs, rather than having its distinct values collected to the driver (as an Ibis
table without spatial functions has; see `pointblank._geo.with_geo_values()`):

- **A check of each row** (`with_geo_values()` without `counted=True`) gets its columns from a
  pandas UDF that decodes each batch of rows, computes them, and gives them as a struct, which is
  taken apart. The checks that follow from them, such as the grid joins of points, are Narwhals
  expressions, which run in Spark too.
- **A check across rows** (`counted=True`, with the `reach` of the check: the distance within which
  lie the geometries that a geometry's result depends on) is computed on groups of the distinct
  geometries, each with its number of rows. Each distinct geometry is the home of one group (by a
  range of the Z-order curve of the centres of their bounds, with the ranges found from quantiles,
  so that the groups have about `_GROUP_ROWS` homes however the geometries are spread), and is in
  the group of every geometry whose bounds, grown by the reach, meet its own. These pairs are
  found by a grid join: each geometry's bounds, grown by half the reach, are cut into the cells of
  a grid (with sides of the 90th percentile of the grown bounds' larger side), the cells are
  joined to each other, and a pair is kept only in the cell of the lower left corner of where
  their grown bounds meet (so once). A pandas UDF then runs the check on each group at once and
  keeps the results of its homes, which have every geometry that they depend on with them. The
  results (one row for each distinct geometry) are kept on the executors (with
  `localCheckpoint()`, so that the step's counts don't compute them again) and joined back to
  the table.

The executors need shapely, as the driver does, and pointblank itself (a UDF refers to its
functions by their module). The step's error says so if shapely is missing there.
"""

import json
from collections.abc import Callable
from typing import Any

import narwhals as nw

from pointblank._geo import (
    GEO_INSTALL_HINT,
    _computed_values,
    _is_missing,
    _shapely_or_none,
    decode,
)

# The column of the struct that a check of each row gives, which is taken apart
VALUES_COLUMN = "pb_geo_values_"

# The columns of a check across rows: each distinct geometry, its number of rows, its bounds, its
# group, whether it's the group's own, its cell, and the step's information from a group (see
# `spark_grid_values()`)
_VALUE = "pb_geo_value_"
_ROWS = "pb_geo_rows_"
_BOUNDS = ("pb_geo_x0_", "pb_geo_y0_", "pb_geo_x1_", "pb_geo_y1_")
_GROUP = "pb_geo_group_"
_HOME = "pb_geo_home_"
_CELL = ("pb_geo_cx_", "pb_geo_cy_")
_FOUND = "pb_geo_found_"

# The number of distinct geometries that a group of a check across rows is the home of
_GROUP_ROWS = 5000

# The bits of each coordinate of the Z-order curve
_Z_BITS = 20


def on_executors(nw_tbl: Any) -> bool:
    """Whether a table's geometries are checked on the executors (a PySpark DataFrame)."""
    return nw_tbl.implementation.is_pyspark()


def _executor_shapely(step: str) -> Any:
    """shapely, on an executor, or an error that says it's missing there."""
    shapely = _shapely_or_none()
    if shapely is None:
        raise RuntimeError(
            f"{step}() needs shapely 2.1.1 or later on the Spark executors, as well as on the "
            f"driver: install it with {GEO_INSTALL_HINT} in the executors' Python environment."
        )
    return shapely


def _spark_type(dtype: str) -> Any:
    from pyspark.sql.types import BooleanType, DoubleType, LongType, StringType

    return {
        "float64": DoubleType,
        "int64": LongType,
        "string": StringType,
        "boolean": BooleanType,
    }[dtype]()


def _quoted(name: str) -> str:
    """A column's name for `F.col()`, which would otherwise read a dot as a struct's field."""
    return "`" + name.replace("`", "``") + "`"


def _frame(computed: dict[str, tuple[list, str]], names: list[str], keep: Any = None) -> Any:
    """
    The pandas frame of the new columns (as `object`, so that pyarrow gives `None` as a null of
    each type), of the rows of `keep` (all, if `None`).
    """
    import pandas as pd

    columns = {}
    for name in names:
        values = computed[name][0]
        if keep is not None:
            values = [value for value, kept in zip(values, keep) if kept]
        columns[name] = pd.Series(values, dtype=object)
    return pd.DataFrame(columns, columns=names)


# ---------------------------------------------------------------------------------------------
# A check of each row
# ---------------------------------------------------------------------------------------------


def spark_values(
    nw_tbl: Any,
    column: str,
    kind: str,
    step: str,
    added: dict[str, str],
    compute: Callable[..., dict[str, Any]],
    by: str | None = None,
) -> Any:
    """
    Add columns computed from the geometries of `column` of a PySpark DataFrame, on the executors
    (see `pointblank._geo.with_geo_values()`, whose `compute` and `by` these are). A float NaN
    that `compute` gives becomes null, as pyarrow converts it.
    """
    import pandas as pd
    from pyspark.sql import functions as F
    from pyspark.sql.functions import pandas_udf
    from pyspark.sql.types import IntegralType, StructField, StructType

    native = nw_tbl.to_native()
    names = list(added)
    schema = StructType([StructField(name, _spark_type(added[name]), True) for name in names])
    # (an integer key with a missing value comes to pandas as a float)
    whole_keys = by is not None and isinstance(native.schema[by].dataType, IntegralType)

    def values_of(series: pd.Series, keys: pd.Series | None) -> pd.DataFrame:
        if not len(series):
            return pd.DataFrame({name: pd.Series([], dtype=object) for name in names})
        shapely = _executor_shapely(step)
        values = [None if _is_missing(value) else value for value in series.tolist()]
        row_keys = None
        if keys is not None:
            row_keys = [
                None if _is_missing(key) else (int(key) if whole_keys else key)
                for key in keys.tolist()
            ]
        computed = _computed_values(compute, decode(values, kind, shapely), added, None, row_keys)
        return _frame(computed, names)

    if by is None:

        @pandas_udf(schema)  # type: ignore[call-overload]
        def udf(series: pd.Series) -> pd.DataFrame:
            return values_of(series, None)

        struct = udf(F.col(_quoted(column)))
    else:

        @pandas_udf(schema)  # type: ignore[call-overload]
        def udf_by(series: pd.Series, keys: pd.Series) -> pd.DataFrame:
            return values_of(series, keys)

        struct = udf_by(F.col(_quoted(column)), F.col(_quoted(by)))

    with_struct = native.withColumn(VALUES_COLUMN, struct)
    out = with_struct.withColumns(
        {name: F.col(VALUES_COLUMN).getField(name) for name in names}
    ).drop(VALUES_COLUMN)
    return nw.from_native(out)


# ---------------------------------------------------------------------------------------------
# A check across rows
# ---------------------------------------------------------------------------------------------


def _z_order(x: Any, y: Any) -> Any:
    """The Z-order key of cells (`x` and `y` integers below `2**_Z_BITS`), with NumPy."""
    import numpy as np

    def spread(v: Any) -> Any:
        v = v.astype(np.uint64) & np.uint64(0xFFFFFFFF)
        for shift, mask in (
            (16, 0x0000FFFF0000FFFF),
            (8, 0x00FF00FF00FF00FF),
            (4, 0x0F0F0F0F0F0F0F0F),
            (2, 0x3333333333333333),
            (1, 0x5555555555555555),
        ):
            v = (v | (v << np.uint64(shift))) & np.uint64(mask)
        return v

    return (spread(x) | (spread(y) << np.uint64(1))).astype(np.int64)


def spark_grid_values(
    nw_tbl: Any,
    column: str,
    kind: str,
    step: str,
    added: dict[str, str],
    compute: Callable[..., dict[str, Any]],
    reach: float,
    found: dict[str, Any] | None = None,
    merge: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
) -> Any:
    """
    Add columns computed from the distinct geometries of `column` of a PySpark DataFrame, with
    the number of rows of each, on the executors, in groups of the geometries near each other
    (see the module's docstring): a geometry's result may depend only on the geometries whose
    bounds are within `reach` of its own.

    `found` is the dictionary that `compute` fills in for the step's note: each group's is sent
    back to the driver as JSON, and `merge` gives `found` from them.
    """
    import numpy as np
    import pandas as pd
    from pyspark.sql import functions as F
    from pyspark.sql.functions import pandas_udf
    from pyspark.sql.types import DoubleType, StringType, StructField, StructType

    native = nw_tbl.to_native()
    names = list(added)
    value_type = native.schema[column].dataType
    x0, y0, x1, y1 = (F.col(name) for name in _BOUNDS)

    bounds_schema = StructType([StructField(name, DoubleType(), True) for name in _BOUNDS])

    @pandas_udf(bounds_schema)  # type: ignore[call-overload]
    def bounds_of(series: pd.Series) -> pd.DataFrame:
        box = np.full((len(series), 4), np.nan)
        if len(series):
            shapely = _executor_shapely(step)
            values = decode(series.tolist(), kind, shapely).values
            present = np.flatnonzero([value is not None for value in values])
            if len(present):
                box[present] = shapely.bounds(values[present])
            # (an empty geometry has NaN bounds, which pyarrow makes null, as it does those of a
            # geometry with an infinite coordinate, which meets nothing)
            box[~np.isfinite(box).all(axis=1)] = np.nan
        return pd.DataFrame(box, columns=list(_BOUNDS))

    distinct = (
        native.filter(F.col(_quoted(column)).isNotNull())
        .groupBy(F.col(_quoted(column)).alias(_VALUE))
        .agg(F.count(F.lit(1)).alias(_ROWS))
    )
    bounded = (
        distinct.withColumn("pb_geo_bounds_", bounds_of(F.col(_VALUE)))
        .select(
            _VALUE,
            _ROWS,
            *[F.col("pb_geo_bounds_").getField(name).alias(name) for name in _BOUNDS],
        )
        .localCheckpoint(eager=True)
    )

    # The extent, the number of distinct geometries, and the side of the grid's cells
    half = float(reach) / 2
    boxed = bounded.filter(x0.isNotNull())
    stats = bounded.agg(
        F.count(F.lit(1)).alias("n"),
        F.count(x0).alias("n_boxed"),
        F.min(x0).alias("x0"),
        F.min(y0).alias("y0"),
        F.max(x1).alias("x1"),
        F.max(y1).alias("y1"),
    ).first()
    n_distinct, n_boxed = int(stats["n"]), int(stats["n_boxed"])
    n_groups = max(1, -(-n_distinct // _GROUP_ROWS))

    side = 1.0
    if n_boxed:
        ex0, ey0 = float(stats["x0"]), float(stats["y0"])
        width = max(float(stats["x1"]) - ex0, float(stats["y1"]) - ey0)
        larger = F.greatest(x1 - x0, y1 - y0) + 2 * half
        (q90,) = boxed.select(larger.alias("pb_geo_side_")).stat.approxQuantile(
            "pb_geo_side_", [0.9], 0.01
        )
        side = float(q90)
        if not (np.isfinite(side) and side > 0):
            # (points, with no reach: a cell for about every 4 of them, were they spread evenly)
            side = 2 * width / np.sqrt(n_boxed) if width > 0 else 1.0

        scale = (2**_Z_BITS - 1) / (width if width > 0 else 1.0)

        @pandas_udf("long")  # type: ignore[call-overload]
        def z_order(a: pd.Series, b: pd.Series, c: pd.Series, d: pd.Series) -> pd.Series:
            cx = np.nan_to_num(((a.to_numpy() + c.to_numpy()) / 2 - ex0) * scale)
            cy = np.nan_to_num(((b.to_numpy() + d.to_numpy()) / 2 - ey0) * scale)
            limit = 2**_Z_BITS - 1
            return pd.Series(_z_order(np.clip(cx, 0, limit), np.clip(cy, 0, limit)))

        z = z_order(x0, y0, x1, y1)
        splits: list[float] = []
        if n_groups > 1:
            splits = sorted(
                boxed.select(z.alias("pb_geo_z_")).stat.approxQuantile(
                    "pb_geo_z_",
                    [k / n_groups for k in range(1, n_groups)],
                    1 / (4 * n_groups),
                )
            )
        cut = np.asarray(splits, dtype=float)

        @pandas_udf("long")  # type: ignore[call-overload]
        def group_of(keys: pd.Series) -> pd.Series:
            return pd.Series(np.searchsorted(cut, keys.to_numpy(), side="right").astype(np.int64))

        # (a geometry without bounds is checked alone, in a group by its hash)
        group = F.when(x0.isNull(), F.pmod(F.xxhash64(F.col(_VALUE)), F.lit(n_groups))).otherwise(
            group_of(z)
        )
    else:
        group = F.pmod(F.xxhash64(F.col(_VALUE)), F.lit(n_groups))

    homes = bounded.withColumn(_GROUP, group)
    members = homes.select(_GROUP, _VALUE, _ROWS, F.lit(True).alias(_HOME))

    if n_boxed:
        cx, cy = _CELL

        def cell(v: Any) -> Any:
            return F.floor((v) / F.lit(side))

        cells = (
            homes.filter(x0.isNotNull())
            .withColumn(cx, F.explode(F.sequence(cell(x0 - half), cell(x1 + half))))
            .withColumn(cy, F.explode(F.sequence(cell(y0 - half), cell(y1 + half))))
        )
        a, b = cells.alias("a"), cells.alias("b")

        def ab(name: str) -> tuple[Any, Any]:
            return F.col(f"a.{name}"), F.col(f"b.{name}")

        (ax0, bx0), (ay0, by0) = ab(_BOUNDS[0]), ab(_BOUNDS[1])
        (ax1, bx1), (ay1, by1) = ab(_BOUNDS[2]), ab(_BOUNDS[3])
        (acx, bcx), (acy, bcy) = ab(cx), ab(cy)
        (av, bv), (an, bn), (ag, bg) = ab(_VALUE), ab(_ROWS), ab(_GROUP)
        r = F.lit(2 * half)
        pairs = a.join(
            b,
            (acx == bcx)
            & (acy == bcy)
            & (av < bv)
            & (ax0 <= bx1 + r)
            & (bx0 <= ax1 + r)
            & (ay0 <= by1 + r)
            & (by0 <= ay1 + r)
            # (the cell of the lower left corner of where the grown bounds meet, with the same
            # arithmetic as each one's own cells)
            & (cell(F.greatest(ax0, bx0) - half) == acx)
            & (cell(F.greatest(ay0, by0) - half) == acy),
        ).select(
            ag.alias("pb_geo_ag_"),
            av.alias("pb_geo_av_"),
            an.alias("pb_geo_an_"),
            bg.alias("pb_geo_bg_"),
            bv.alias("pb_geo_bv_"),
            bn.alias("pb_geo_bn_"),
        )
        # (each side of a pair goes to the group of the other, unless it's its own)
        pairs = pairs.filter(F.col("pb_geo_ag_") != F.col("pb_geo_bg_"))
        near = pairs.select(
            F.col("pb_geo_ag_").alias(_GROUP),
            F.col("pb_geo_bv_").alias(_VALUE),
            F.col("pb_geo_bn_").alias(_ROWS),
            F.lit(False).alias(_HOME),
        ).unionByName(
            pairs.select(
                F.col("pb_geo_bg_").alias(_GROUP),
                F.col("pb_geo_av_").alias(_VALUE),
                F.col("pb_geo_an_").alias(_ROWS),
                F.lit(False).alias(_HOME),
            )
        )
        members = (
            members.unionByName(near)
            .groupBy(_GROUP, _VALUE)
            .agg(F.max(_ROWS).alias(_ROWS), F.max(_HOME).alias(_HOME))
        )

    out_fields = [StructField(_VALUE, value_type, True)]
    out_fields += [StructField(name, _spark_type(added[name]), True) for name in names]
    if found is not None:
        out_fields.append(StructField(_FOUND, StringType(), True))

    def run(frame: pd.DataFrame) -> pd.DataFrame:
        shapely = _executor_shapely(step)
        values = frame[_VALUE].tolist()
        home = frame[_HOME].to_numpy(dtype=bool)
        counts = frame[_ROWS].astype("int64").tolist()
        computed = _computed_values(compute, decode(values, kind, shapely), added, counts)
        out = _frame(computed, names, home)
        out.insert(0, _VALUE, pd.Series([v for v, h in zip(values, home) if h], dtype=object))
        if found is not None:
            # (`compute` filled in the executor's copy of `found`, which came with it)
            texts: list[str | None] = [None] * len(out)
            if texts:
                texts[0] = json.dumps(found)
            out[_FOUND] = pd.Series(texts, dtype=object)
        return out

    results = (
        members.groupBy(_GROUP)
        .applyInPandas(run, schema=StructType(out_fields))
        .localCheckpoint(eager=True)
    )
    if found is not None:
        texts = results.filter(F.col(_FOUND).isNotNull()).select(_FOUND).collect()
        merged = [json.loads(row[0]) for row in texts]
        found.clear()
        if merge is not None:
            found.update(merge(merged))
        results = results.drop(_FOUND)

    lookup = results.withColumnRenamed(_VALUE, column)
    return nw_tbl.join(nw.from_native(lookup), on=[column], how="left")
