from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NamedTuple

import narwhals as nw

from pointblank.column import ColumnLiteral

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from narwhals.dtypes import DType

__all__ = ["elements", "list_len"]

# The internal names of the columns that hold the fields a step checks (`pb_field_1_`, ...)
FIELD_COLUMN_PREFIX = "pb_field_"

# The columns that number the rows of a table, and give the length of their lists, while the
# elements of a list are checked
ELEMENT_ROW = "pb_element_row_"
ELEMENT_LEN = "pb_element_len_"

# The methods that can check the elements of lists: those that check each value on its own
ELEMENTS_METHODS = frozenset(
    {
        "col_vals_gt",
        "col_vals_lt",
        "col_vals_eq",
        "col_vals_ne",
        "col_vals_ge",
        "col_vals_le",
        "col_vals_between",
        "col_vals_outside",
        "col_vals_in_set",
        "col_vals_not_in_set",
        "col_vals_null",
        "col_vals_not_null",
        "col_vals_blank",
        "col_vals_not_blank",
        "col_vals_regex",
        "col_vals_within_spec",
        "col_vals_str_len",
    }
)


class FieldPathError(Exception):
    """
    A path to a field of a struct column (e.g., `"address.country"`) that isn't in the table.

    `parent` is the column or field the path goes into, and `field` the part of the path that isn't
    one of its fields. `fields` has the fields of `parent`, or is `None` if `parent` isn't a struct
    (`is_object` is set for a pandas `object` column, whose values can't be read as fields).
    """

    def __init__(
        self, path: str, parent: str, field: str, fields: list[str] | None, is_object: bool = False
    ):
        self.path = path
        self.parent = parent
        self.field = field
        self.fields = fields
        self.is_object = is_object
        if is_object:
            message = (
                f"The fields of `{parent}` can't be read, as it's a pandas `object` column (use "
                "`ArrowDtype` columns or a Polars table)."
            )
        elif fields is None:
            message = f"`{parent}` isn't a struct, so it has no field `{field}`."
        else:
            listed = ", ".join(f"`{name}`" for name in fields)
            message = f"`{parent}` has no field `{field}`; its fields are {listed}."
        super().__init__(message)


def field_path(schema: Mapping[str, DType], name: Any) -> tuple[str, list[str]] | None:
    """
    Split a name into a column of the table and the path of fields into that column's struct.

    A name that's a column of the table is that column, so a column whose name has a dot keeps its
    meaning. Otherwise a name with dots that starts with a column (the longest such start, e.g.,
    `"address"` in `"address.country"`) is a path to a field. Returns `None` for a column, or for a
    name that's neither a column nor a path, and raises `FieldPathError` for a path whose field
    isn't there.
    """
    if not isinstance(name, str) or name in schema or "." not in name:
        return None

    parts = name.split(".")
    for k in range(len(parts) - 1, 0, -1):
        root = ".".join(parts[:k])
        if root in schema:
            break
    else:
        return None

    fields = parts[k:]
    parent = root
    dtype = schema[root]
    for field in fields:
        dtype = _field_dtype(name, parent=parent, dtype=dtype, field=field)
        parent = f"{parent}.{field}"

    return root, fields


def _field_dtype(
    path: str, parent: str, dtype: DType | type[DType], field: str
) -> DType | type[DType]:
    """The type of a field of a struct (`parent`, of type `dtype`), or `FieldPathError`."""
    if not isinstance(dtype, nw.Struct):
        raise FieldPathError(
            path=path, parent=parent, field=field, fields=None, is_object=dtype == nw.Object
        )
    struct_fields = {f.name: f.dtype for f in dtype.fields}
    if field not in struct_fields:
        raise FieldPathError(path=path, parent=parent, field=field, fields=list(struct_fields))
    return struct_fields[field]


def field_expr(root: str, fields: list[str]) -> nw.Expr:
    """The expression for a field of a struct column."""
    expr = nw.col(root)
    for field in fields:
        expr = expr.struct.field(field)
    return expr


def column_expr(schema: Mapping[str, DType], name: str) -> nw.Expr:
    """The expression for a column or, for a path, a field of a struct column."""
    path = field_path(schema, name)
    return nw.col(name) if path is None else field_expr(*path)


class ListColumnError(Exception):
    """
    The list column of a `pb.list_len()` or `pb.elements()` that isn't in the table (`missing`),
    or that isn't a list (`is_object` is set for a pandas `object` column, whose lists can't be
    read).
    """

    def __init__(self, column: str, missing: bool = False, is_object: bool = False):
        self.column = column
        self.missing = missing
        self.is_object = is_object
        if missing:
            message = (
                f"The target column provided ({column}) does not match any columns in the table."
            )
        elif is_object:
            message = (
                f"The elements of `{column}` can't be read, as it's a pandas `object` column (use "
                "`ArrowDtype` columns or a Polars table)."
            )
        else:
            message = f"`{column}` isn't a list column."
        super().__init__(message)


def path_root(columns: Iterable[str], name: str) -> str | None:
    """
    The column of a table that a name is or starts with (e.g., `"items"` for `"items.price"`), as
    in `list_path()`, or `None` if there's no such column.
    """
    columns = set(columns)
    if name in columns:
        return name
    parts = name.split(".")
    for k in range(len(parts) - 1, 0, -1):
        if ".".join(parts[:k]) in columns:
            return ".".join(parts[:k])
    return None


def list_path(schema: Mapping[str, DType], name: str) -> tuple[nw.Expr, list[str]]:
    """
    Get the expression for a list column (or a list field of a struct column) and the fields of
    its elements that a name goes into (e.g., `["price"]` for `"items.price"`, where `items` is a
    list of structs). Raises `ListColumnError` for a column that isn't there or isn't a list, and
    `FieldPathError` for a field that isn't there.
    """
    if name in schema:
        root, fields = name, []
    else:
        parts = name.split(".")
        for k in range(len(parts) - 1, 0, -1):
            if ".".join(parts[:k]) in schema:
                break
        else:
            raise ListColumnError(name, missing=True)
        root, fields = ".".join(parts[:k]), parts[k:]

    expr, dtype, parent = nw.col(root), schema[root], root
    while not isinstance(dtype, (nw.List, nw.Array)):
        if not fields:
            raise ListColumnError(name, is_object=dtype == nw.Object)
        field = fields.pop(0)
        dtype = _field_dtype(name, parent=parent, dtype=dtype, field=field)
        expr = expr.struct.field(field)
        parent = f"{parent}.{field}"
    if isinstance(dtype, nw.Array):
        # (a fixed-size list, e.g., the Polars `Array` type, is checked as a list)
        expr = expr.cast(nw.List(dtype.inner))

    # The fields of the elements are checked here, so that a missing one has the same note
    inner = dtype.inner
    for field in fields:
        inner = _field_dtype(name, parent=parent, dtype=inner, field=field)
        parent = f"{parent}.{field}"

    return expr, fields


class ListColumn:
    """
    The base of `ListLength` (made by `list_len()`) and `ListElements` (made by `elements()`): a
    list column given to `columns=`, which a step checks through the lengths or the elements of
    its lists. The `pb.geo` measures (`pointblank.geo.GeoMeasure`) are computed columns too.

    These are objects rather than strings so that they're checked when they're made, can be
    compared and pickled, and are written out exactly (as `pb.list_len("items")`) by `to_code()`,
    `to_yaml()`, step keys, and results files. In the report, they're shown as `list_len(items)`.
    """

    __slots__ = ("column",)

    # The name of the function that makes the object (as in `pb.list_len()`)
    _name: ClassVar[str]

    def __init__(self, column: str) -> None:
        if not isinstance(column, str) or not column:
            raise ValueError(
                f"`{self._name}()` needs the name of a list column (or a path to a list field of "
                f"a struct column), not {column!r}."
            )
        self.column = column

    def _args(self) -> tuple[Any, ...]:
        return (self.column,)

    def _code_args(self) -> list[str]:
        return [json.dumps(self.column, ensure_ascii=False)]

    def _to_code(self) -> str:
        # (JSON strings are Python strings, and the declarative YAML subset reads them too)
        return f"pb.{self._name}({', '.join(self._code_args())})"

    def __repr__(self) -> str:
        return self._to_code()

    def __str__(self) -> str:
        return f"{self._name}({self.column})"

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, ListColumn)
            and type(other) is type(self)
            and other._args() == self._args()
        )

    def __hash__(self) -> int:
        return hash((type(self), self._args()))

    def __getstate__(self) -> tuple[Any, ...]:
        return self._args()

    def __setstate__(self, state: tuple[Any, ...]) -> None:
        (self.column,) = state


class ListLength(ListColumn):
    """The number of elements in each row's list (see `list_len()`)."""

    __slots__ = ()
    _name = "list_len"


class ListElements(ListColumn):
    """Each element of each row's list, with a row passing if all or any pass (see `elements()`)."""

    __slots__ = ("how",)
    _name = "elements"

    def __init__(self, column: str, how: Literal["all", "any"] = "all") -> None:
        super().__init__(column)
        if how not in ("all", "any"):
            raise ValueError(f'`how=` in `elements()` must be "all" or "any", not {how!r}.')
        self.how = how

    def _args(self) -> tuple[Any, ...]:
        return (self.column, self.how)

    def _code_args(self) -> list[str]:
        args = super()._code_args()
        return args if self.how == "all" else [*args, 'how="any"']

    def __str__(self) -> str:
        return f"elements({self.column})" if self.how == "all" else f"elements({self.column}, any)"

    def __setstate__(self, state: tuple[Any, ...]) -> None:
        self.column, self.how = state


def column_refs(value: Any) -> list[str]:
    """The names of the columns that `pb.col()` refers to in a step's values."""
    if isinstance(value, ColumnLiteral):
        return [value.exprs] if isinstance(value.exprs, str) else []
    if isinstance(value, (list, tuple)):
        return [name for item in value for name in column_refs(item)]
    if isinstance(value, dict):
        return [name for item in value.values() for name in column_refs(item)]
    return []


def with_column_refs(value: Any, names: Mapping[str, str]) -> Any:
    """
    Replace the names in the `pb.col()` references of a step's values. Containers are only copied
    if something in them was replaced, so the values are otherwise left as they are.
    """
    if isinstance(value, ColumnLiteral):
        return ColumnLiteral(exprs=names[value.exprs]) if value.exprs in names else value
    if isinstance(value, (list, tuple)):
        items = [with_column_refs(item, names) for item in value]
        if all(new is old for new, old in zip(items, value)):
            return value
        return type(value)(items)
    if isinstance(value, dict):
        replaced = {key: with_column_refs(item, names) for key, item in value.items()}
        if all(replaced[key] is item for key, item in value.items()):
            return value
        return replaced
    return value


class ElementsTables(NamedTuple):
    """
    The tables of a step on the elements of lists, from before the lists were exploded: `indexed`
    has the rows numbered (`ELEMENT_ROW`) and the length of their lists (`ELEMENT_LEN`), and `base`
    is the table the step checks, for a pyarrow or pandas table (whose lists are exploded through
    Polars, so `indexed` is a Polars table), or else `None`.
    """

    indexed: Any
    base: Any


def add_field_columns(
    tbl: Any, column: Any, value: Any
) -> tuple[Any, Any, Any, dict[str, str] | None, ElementsTables | None, dict[str, Any] | None]:
    """
    Add the fields a step checks to its table, as columns with internal names.

    The paths to fields can be in `column` (a name, or a list of them) and in the `pb.col()`
    references of `value`. Each field gets a column without dots in its name (PySpark reads a dot
    in a column name as a path), and `column` and `value` are given with those names, so the step
    runs as on any column. A `pb.list_len()` column is added as the lengths of the lists, a
    `pb.geo.area()` column (or another `pb.geo` measure) as the measures of the geometries, and
    for a `pb.elements()` column the table is exploded, with a row for each element (see
    `combine_elements()`, which makes the results a row for each row of the table again).

    Returns the table, `column`, `value`, the internal name of each path or helper (`None` if the
    step has neither, in which case the table is left as it is), the tables that the results of a
    `pb.elements()` step are combined with (or `None`), and the details of a `pb.geo` measure for
    the step's note (or `None`).
    """
    from pointblank.geo import GeoMeasure, GeoPoint

    names = [column] if not isinstance(column, list) else column
    # (an aggregate step has its column in a list)
    helper = next((name for name in names if isinstance(name, ListColumn)), None)
    # (the columns of a `pb.geo.point()` can be paths to fields)
    point_columns = column.columns if isinstance(column, GeoPoint) else []
    names = [
        name
        for name in [*names, *point_columns, *column_refs(value)]
        if isinstance(name, str) and "." in name
    ]
    if not names and helper is None:
        return tbl, column, value, None, None, None

    tbl_nw = nw.from_native(tbl)
    schema = dict(tbl_nw.collect_schema())

    # The column of a helper comes first, so that it's `pb_field_1_`
    exprs: dict[str, nw.Expr] = {}
    element_fields: list[str] = []
    measure_info = None
    if isinstance(helper, GeoMeasure):
        from pointblank._geo_steps import with_geo_measure

        if helper.column not in schema:
            raise ListColumnError(helper.column, missing=True)
        measure_name = f"{FIELD_COLUMN_PREFIX}1_"
        tbl_nw, measure_info = with_geo_measure(tbl_nw, helper, measure_name)
        exprs[str(helper)] = nw.col(measure_name)
    elif helper is not None:
        list_expr, element_fields = list_path(schema, helper.column)
        if isinstance(helper, ListLength):
            if element_fields:
                raise ListColumnError(helper.column)
            list_expr = list_expr.list.len()
        exprs[str(helper)] = list_expr
    for name in dict.fromkeys(names):
        path = field_path(schema, name)
        if path is not None:
            exprs[name] = field_expr(*path)
    if not exprs:
        return tbl, column, value, None, None, None

    internal = {name: f"{FIELD_COLUMN_PREFIX}{k}_" for k, name in enumerate(exprs, start=1)}
    tbl_nw = tbl_nw.with_columns(*[expr.alias(internal[name]) for name, expr in exprs.items()])

    elements_tbls = None
    if isinstance(helper, ListElements):
        tbl_nw, elements_tbls = _explode_elements(
            tbl_nw, column=internal[str(helper)], fields=element_fields
        )

    if isinstance(column, list):
        column = [internal.get(str(name), name) for name in column]
    elif isinstance(column, GeoPoint):
        column = GeoPoint(
            lon=internal.get(column.lon, column.lon), lat=internal.get(column.lat, column.lat)
        )
    elif isinstance(column, (str, ListColumn)):
        column = internal.get(str(column), column)

    return (
        tbl_nw.to_native(),
        column,
        with_column_refs(value, internal),
        internal,
        elements_tbls,
        measure_info,
    )


def _explode_elements(tbl_nw: Any, column: str, fields: list[str]) -> tuple[Any, ElementsTables]:
    """
    Explode the lists of a column (and get the fields of their elements), with the rows numbered,
    so that the step's results for the elements can be combined for each row.
    """
    from pointblank._utils import _with_row_index

    base = None
    if tbl_nw.implementation in (nw.Implementation.PYARROW, nw.Implementation.PANDAS):
        # Lists can't be exploded in pyarrow or pandas, so that's done in Polars, and the results
        # are put back on the table at the end
        base = tbl_nw.drop(column).to_native()
        tbl_nw = nw.from_native(tbl_nw.to_polars())

    indexed = _with_row_index(tbl_nw, name=ELEMENT_ROW).with_columns(
        nw.col(column).list.len().alias(ELEMENT_LEN)
    )
    exploded = indexed.explode(column)
    if fields:
        exploded = exploded.with_columns(field_expr(column, fields).alias(column))
    # (the results are a row for each row of the table, without the lists' added column)
    return exploded, ElementsTables(indexed=indexed.drop(column), base=base)


def combine_elements(
    results: Any, tables: ElementsTables, elements: ListElements, na_pass: Any
) -> Any:
    """
    Combine the results of a step for the elements of lists into a result for each row: a row
    passes if all of its elements passed (or any of them, with `how="any"`), so an empty list
    passes with `"all"` and fails with `"any"`; and a null list passes if `na_pass=` is `True`.
    The result has the rows of the table in their order, with the `pb_is_good_` column.
    """
    passed = nw.col("pb_is_good_")
    per_row = (
        nw.from_native(results)
        .with_columns(passed.fill_null(False).cast(nw.Int8))
        .group_by(ELEMENT_ROW)
        .agg(passed.min() if elements.how == "all" else passed.max())
    )

    length = nw.col(ELEMENT_LEN)
    combined = (
        tables.indexed.join(per_row, on=ELEMENT_ROW, how="left")
        .with_columns(
            nw.when(length.is_null())
            .then(nw.lit(bool(na_pass)))
            .otherwise(
                nw.when(length == 0).then(nw.lit(elements.how == "all")).otherwise(passed == 1)
            )
            .alias("pb_is_good_")
        )
        .sort(ELEMENT_ROW)
        .drop(ELEMENT_ROW, ELEMENT_LEN)
    )
    if tables.base is None:
        return combined.to_native()

    base = nw.from_native(tables.base, eager_only=True)
    is_good = nw.new_series(
        "pb_is_good_",
        combined["pb_is_good_"].to_list(),
        dtype=nw.Boolean(),
        backend=base.implementation,
    )
    return base.with_columns(is_good).to_native()


def list_len(column: str) -> ListLength:
    """
    Check the number of elements in each row's list, as the column of a validation step.

    A list column (e.g., `items`, with a list of the items of an order in each row) can't be
    compared with a value, but the lengths of its lists can. Given to the `columns=` argument of a
    validation method, `list_len("items")` makes the step check the number of elements in each
    row's list, as though it were a column of integers:
    `col_vals_between(columns=pb.list_len("items"), left=1, right=50)` checks that every order has
    between 1 and 50 items. An empty list has a length of `0`, and a null list a null length (so
    it passes or fails as `na_pass=` says).

    It works with the methods that check the values of a column: the comparisons (e.g.,
    `~~pointblank.Validate.col_vals_gt()`, also with a `pb.col()` value), the ranges, the sets, the
    null checks, and the aggregate methods (e.g., `~~pointblank.Validate.col_avg_ge()` checks the
    average length). It can't be used in `~~pointblank.Validate.col_exists()` (which takes the name
    of the list column) or in `columns_subset=`.

    The column can be a list field of a struct column, given by its path (e.g., `"order.lines"`),
    and a column with exactly the name given is used if there is one. A fixed-size list (e.g., the
    Polars `Array` type) is checked as a list. A column that isn't in the table, or that isn't a
    list, makes the step an evaluation error, with a note that says why. The lists of a pandas
    `object` column can't be read, so use `ArrowDtype` columns (or a Polars table) for them.

    The step is shown as `list_len(items)` in the reports, and the column of lengths is in its
    data extracts under that name. The helper is written out exactly by
    [`Validate.to_code()`](`pointblank.Validate.to_code`) and
    [`Validate.to_yaml()`](`pointblank.Validate.to_yaml`), so a YAML configuration can use it
    (`columns: pb.list_len("items")`) without `allow_python=True`.

    Parameters
    ----------
    column
        The name of a list column, or a path to a list field of a struct column (e.g.,
        `"order.lines"`).

    Returns
    -------
    ListLength
        The lengths of the lists, for the `columns=` argument of a validation method.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Here's a table of orders, each with a list of its items (one order has no items, and the
    items of another are missing):

    ```{python}
    import pointblank as pb
    import polars as pl

    orders = pl.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "items": [
                [{"sku": "A1", "price": 12.5}],
                [],
                [{"sku": "B2", "price": 8.0}, {"sku": "C3", "price": -3.0}],
                None,
            ],
        }
    )

    pb.preview(orders)
    ```

    Let's check that every order has between 1 and 10 items, with `list_len()` as the column of
    the step:

    ```{python}
    validation = (
        pb.Validate(data=orders)
        .col_vals_between(columns=pb.list_len("items"), left=1, right=10)
        .interrogate()
    )

    validation
    ```

    Orders `2` (an empty list) and `4` (a null list) failed the step. The data extract of the
    step has the failing rows, with the lengths of their lists in the `list_len(items)` column:

    ```{python}
    pb.preview(validation.get_data_extracts(i=1, frame=True))
    ```

    The length of order `4`'s list is null, so it would pass the step with `na_pass=True`.

    See Also
    --------
    elements : Check each element of each row's list, as the column of a validation step.
    """
    return ListLength(column)


def elements(column: str, how: Literal["all", "any"] = "all") -> ListElements:
    """
    Check each element of each row's list, as the column of a validation step.

    Given to the `columns=` argument of a validation method, `elements("tags")` makes the step
    check every element of the lists in the `tags` column:
    `col_vals_in_set(columns=pb.elements("tags"), set=["gift", "sale", "new"])` checks that each
    tag is one of those. Each row is still one test unit, and it passes when all of its elements
    pass (or, with `how="any"`, when at least one of them does). So the step's counts and its
    failing rows (in the data extracts, `~~pointblank.Validate.get_row_flags()`, and
    `~~pointblank.Validate.get_sundered_data()`) are those of the table's rows.

    An empty list passes with `how="all"` (none of its elements fail) and fails with `how="any"`
    (none of them pass). A null list passes or fails as `na_pass=` says, and a null element is
    checked as any null value is (e.g., it passes `~~pointblank.Validate.col_vals_gt()` only with
    `na_pass=True`).

    For a list of structs, the path can go on into the fields of the elements:
    `elements("items.price")` checks the `price` of each element of `items`. The list itself can
    also be a field of a struct column (e.g., `"order.lines"`), and a column with exactly the name
    given is used if there is one. A fixed-size list (e.g., the Polars `Array` type) is checked as
    a list.

    It works with the methods that check each value on its own: the comparisons
    (`~~pointblank.Validate.col_vals_gt()` and the others, also with a `pb.col()` value, which is
    the value of the element's row), `~~pointblank.Validate.col_vals_between()`,
    `~~pointblank.Validate.col_vals_outside()`, `~~pointblank.Validate.col_vals_in_set()`,
    `~~pointblank.Validate.col_vals_not_in_set()`, `~~pointblank.Validate.col_vals_null()`,
    `~~pointblank.Validate.col_vals_not_null()`, `~~pointblank.Validate.col_vals_blank()`,
    `~~pointblank.Validate.col_vals_not_blank()`, `~~pointblank.Validate.col_vals_regex()`,
    `~~pointblank.Validate.col_vals_within_spec()`, and `~~pointblank.Validate.col_vals_str_len()`.
    With any other method it's an error.

    A column that isn't in the table, one that isn't a list, or a field that the elements don't
    have makes the step an evaluation error, with a note that says why. The lists of a pandas
    `object` column can't be read, so use `ArrowDtype` columns (or a Polars table) for them. The
    lists of pyarrow and pandas tables are taken apart with Polars, so Polars needs to be
    installed for those.

    The step is shown as `elements(tags)` in the reports (`elements(tags, any)` with `how="any"`).
    The helper is written out exactly by [`Validate.to_code()`](`pointblank.Validate.to_code`) and
    [`Validate.to_yaml()`](`pointblank.Validate.to_yaml`), so a YAML configuration can use it
    (`columns: pb.elements("tags")`) without `allow_python=True`.

    Parameters
    ----------
    column
        The name of a list column, or a path to a list field of a struct column (e.g.,
        `"order.lines"`). For a list of structs, the path can end with a field of the elements
        (e.g., `"items.price"`).
    how
        Whether a row passes when all of its elements pass (`"all"`, the default) or when at least
        one of them does (`"any"`).

    Returns
    -------
    ListElements
        The elements of the lists, for the `columns=` argument of a validation method.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Here's a table of orders with a list of items (each a struct with a `sku` and a `price`) and a
    list of tags:

    ```{python}
    import pointblank as pb
    import polars as pl

    orders = pl.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "items": [
                [{"sku": "A1", "price": 12.5}],
                [],
                [{"sku": "B2", "price": 8.0}, {"sku": "C3", "price": -3.0}],
                None,
            ],
            "tags": [["gift", "sale"], ["new"], ["sale", "promo"], []],
        }
    )

    pb.preview(orders)
    ```

    Let's check that every tag is a known one, that every item has a positive price, and that each
    order has the `"sale"` tag:

    ```{python}
    validation = (
        pb.Validate(data=orders)
        .col_vals_in_set(columns=pb.elements("tags"), set=["gift", "sale", "new"])
        .col_vals_gt(columns=pb.elements("items.price"), value=0)
        .col_vals_in_set(columns=pb.elements("tags", how="any"), set=["sale"])
        .interrogate()
    )

    validation
    ```

    Each step has four test units, one for each order. In the first step, order `3` failed (its
    `"promo"` tag isn't in the set), and order `4` passed, since an empty list has no element that
    fails. The second step failed order `3`, for its item with a negative price, and order `4`, for
    its null list of items. The third step failed orders `2` and `4`, which don't have a `"sale"`
    tag. The failing rows of a step are the orders, with their lists:

    ```{python}
    pb.preview(validation.get_data_extracts(i=2, frame=True))
    ```

    Order `2` passed the second step: its list of items is empty, so none of its prices fail.

    See Also
    --------
    list_len : Check the number of elements in each row's list, as the column of a validation step.
    """
    return ListElements(column, how=how)
