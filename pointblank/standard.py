from __future__ import annotations

import glob
import inspect
import re
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, overload

from pointblank.contract import Step, _check_metadata, _version_string
from pointblank.multivalidate import (
    MultiValidate,
    _estate_overview_html,
    _run_not_applicable,
    _run_status,
)
from pointblank.steps import Steps

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from pointblank.pipeline import PipelineResult
    from pointblank.thresholds import Thresholds
    from pointblank.validate import Validate

__all__ = [
    "Standard",
    "StandardResult",
    "StandardsRegistry",
    "tbl_starts_with",
    "tbl_ends_with",
    "tbl_contains",
    "tbl_matches",
    "tbl_everything",
    "in_schema",
]


# ─── Table selectors ────────────────────────────────────────────────────────────


@dataclass
class TableSelector:
    """The base of the table selectors, which test the name and schema of a table."""

    def _matches(self, name: str, schema: str | None) -> bool:
        raise NotImplementedError  # pragma: no cover

    def _schemas(self) -> set[str]:
        # The schemas named in the selector, whose tables are listed besides those of the default
        # schema when the source is a database
        return set()

    def _code(self, prefix: str = "pb.") -> str:
        # The code that makes the selector (as written in YAML), with `prefix` before each
        # function's name
        raise NotImplementedError  # pragma: no cover

    def _operand_code(self, prefix: str) -> str:
        # The code of the selector as an operand of `&`, `|`, `-`, or `~`
        return self._code(prefix)

    def __repr__(self) -> str:
        return self._code(prefix="")

    def __and__(self, other: TableSelector) -> TableSelector:
        return _TblAnd(self, _check_selector(other))

    def __or__(self, other: TableSelector) -> TableSelector:
        return _TblOr(self, _check_selector(other))

    def __sub__(self, other: TableSelector) -> TableSelector:
        return _TblSub(self, _check_selector(other))

    def __invert__(self) -> TableSelector:
        return _TblNot(self)


def _check_selector(other: Any) -> TableSelector:
    if not isinstance(other, TableSelector):
        raise TypeError(
            "Table selectors can only be combined with other table selectors (such as "
            f"`pb.tbl_matches()` or `pb.in_schema()`), not a {type(other).__name__} object."
        )
    return other


def _call_code(prefix: str, function: str, text: str, case_sensitive: bool) -> str:
    # The code of a call to a selector function that takes some text (and `case_sensitive=`)
    case = ", case_sensitive=True" if case_sensitive else ""
    return f"{prefix}{function}({_str_code(text)}{case})"


def _str_code(text: str) -> str:
    # A string literal, raw when the text has backslashes (as a regular expression often does),
    # so that `\d` is written as `r'\d'` rather than `'\\d'`
    if "\\" in text and "'" not in text and text.isprintable() and not text.endswith("\\"):
        return f"r'{text}'"
    return repr(text)


def _check_text(text: Any, function: str, arg: str = "text") -> None:
    if not isinstance(text, str):
        raise TypeError(f"`{arg}=` of `{function}()` must be a string, not {text!r}.")


@dataclass(repr=False)
class _TblStartsWith(TableSelector):
    text: str
    case_sensitive: bool = False

    def _matches(self, name: str, schema: str | None) -> bool:
        if self.case_sensitive:
            return name.startswith(self.text)
        return name.casefold().startswith(self.text.casefold())

    def _code(self, prefix: str = "pb.") -> str:
        return _call_code(prefix, "tbl_starts_with", self.text, self.case_sensitive)


@dataclass(repr=False)
class _TblEndsWith(TableSelector):
    text: str
    case_sensitive: bool = False

    def _matches(self, name: str, schema: str | None) -> bool:
        if self.case_sensitive:
            return name.endswith(self.text)
        return name.casefold().endswith(self.text.casefold())

    def _code(self, prefix: str = "pb.") -> str:
        return _call_code(prefix, "tbl_ends_with", self.text, self.case_sensitive)


@dataclass(repr=False)
class _TblContains(TableSelector):
    text: str
    case_sensitive: bool = False

    def _matches(self, name: str, schema: str | None) -> bool:
        if self.case_sensitive:
            return self.text in name
        return self.text.casefold() in name.casefold()

    def _code(self, prefix: str = "pb.") -> str:
        return _call_code(prefix, "tbl_contains", self.text, self.case_sensitive)


@dataclass(repr=False)
class _TblMatches(TableSelector):
    pattern: str
    case_sensitive: bool = False

    def _matches(self, name: str, schema: str | None) -> bool:
        flags = 0 if self.case_sensitive else re.IGNORECASE
        return re.search(self.pattern, name, flags) is not None

    def _code(self, prefix: str = "pb.") -> str:
        return _call_code(prefix, "tbl_matches", self.pattern, self.case_sensitive)


@dataclass(repr=False)
class _TblEverything(TableSelector):
    def _matches(self, name: str, schema: str | None) -> bool:
        return True

    def _code(self, prefix: str = "pb.") -> str:
        return f"{prefix}tbl_everything()"


@dataclass(repr=False)
class _InSchema(TableSelector):
    schema: str

    def _matches(self, name: str, schema: str | None) -> bool:
        return schema == self.schema

    def _schemas(self) -> set[str]:
        return {self.schema}

    def _code(self, prefix: str = "pb.") -> str:
        return f"{prefix}in_schema({_str_code(self.schema)})"


@dataclass(repr=False)
class _TblAnd(TableSelector):
    left: TableSelector
    right: TableSelector

    def _matches(self, name: str, schema: str | None) -> bool:
        return self.left._matches(name, schema) and self.right._matches(name, schema)

    def _schemas(self) -> set[str]:
        return self.left._schemas() | self.right._schemas()

    def _code(self, prefix: str = "pb.") -> str:
        return f"{self.left._operand_code(prefix)} & {self.right._operand_code(prefix)}"

    def _operand_code(self, prefix: str) -> str:
        return f"({self._code(prefix)})"


@dataclass(repr=False)
class _TblOr(TableSelector):
    left: TableSelector
    right: TableSelector

    def _matches(self, name: str, schema: str | None) -> bool:
        return self.left._matches(name, schema) or self.right._matches(name, schema)

    def _schemas(self) -> set[str]:
        return self.left._schemas() | self.right._schemas()

    def _code(self, prefix: str = "pb.") -> str:
        return f"{self.left._operand_code(prefix)} | {self.right._operand_code(prefix)}"

    def _operand_code(self, prefix: str) -> str:
        return f"({self._code(prefix)})"


@dataclass(repr=False)
class _TblSub(TableSelector):
    left: TableSelector
    right: TableSelector

    def _matches(self, name: str, schema: str | None) -> bool:
        return self.left._matches(name, schema) and not self.right._matches(name, schema)

    def _schemas(self) -> set[str]:
        return self.left._schemas() | self.right._schemas()

    def _code(self, prefix: str = "pb.") -> str:
        return f"{self.left._operand_code(prefix)} - {self.right._operand_code(prefix)}"

    def _operand_code(self, prefix: str) -> str:
        return f"({self._code(prefix)})"


@dataclass(repr=False)
class _TblNot(TableSelector):
    selector: TableSelector

    def _matches(self, name: str, schema: str | None) -> bool:
        return not self.selector._matches(name, schema)

    def _schemas(self) -> set[str]:
        return self.selector._schemas()

    def _code(self, prefix: str = "pb.") -> str:
        return f"~{self.selector._operand_code(prefix)}"


def tbl_starts_with(text: str, case_sensitive: bool = False) -> TableSelector:
    """
    Select tables whose names start with some text.

    The table selectors choose the tables of a source that a [`Standard`](`pointblank.Standard`)
    applies to, just as the column selectors (like [`starts_with()`](`pointblank.starts_with`))
    choose the columns of a table that a validation step checks. `tbl_starts_with()` selects the
    tables whose names start with `text=`, which suits the common practice of naming tables by
    their layer or domain (e.g., `stg_orders`, `stg_customers`, and `stg_payments` for the
    staging tables).

    The name tested is the table's own name, without a schema (for a database) or a file
    extension (for a directory of files).

    Parameters
    ----------
    text
        The text that a table's name must start with.
    case_sensitive
        Whether the comparison is case-sensitive. The default is `False`.

    Returns
    -------
    TableSelector
        A table selector, for the `applies_to=` argument of `Standard` or of
        [`Standard.apply()`](`pointblank.Standard.apply`). It can be combined with other table
        selectors with `&` (and), `|` (or), `-` (difference), and `~` (not).

    Examples
    --------
    Let's say that a source has four tables, two of them staging tables. A standard that applies
    to tables whose names start with `"stg_"` finds just those two:

    ```{python}
    import pointblank as pb
    import polars as pl

    tables = {
        "stg_orders": pl.DataFrame({"id": [1, 2]}),
        "stg_customers": pl.DataFrame({"id": [1, 2]}),
        "orders": pl.DataFrame({"id": [1, 2]}),
        "customers": pl.DataFrame({"id": [1, 2]}),
    }

    staging_standard = pb.Standard(
        name="staging-keys",
        steps=[pb.Step("rows_distinct")],
        applies_to=pb.tbl_starts_with("stg_"),
    )

    staging_standard.find_tables(tables)
    ```

    [`find_tables()`](`pointblank.Standard.find_tables`) lists the tables that
    [`apply()`](`pointblank.Standard.apply`) would validate, without reading any of them.
    """
    _check_text(text, "tbl_starts_with")
    return _TblStartsWith(text=text, case_sensitive=case_sensitive)


def tbl_ends_with(text: str, case_sensitive: bool = False) -> TableSelector:
    """
    Select tables whose names end with some text.

    `tbl_ends_with()` selects the tables whose names end with `text=`, such as the tables named
    with a suffix for their kind (e.g., `orders_fact` and `sales_fact`, or `customers_dim` and
    `products_dim`). Like the other table selectors, it's used in the `applies_to=` argument of a
    [`Standard`](`pointblank.Standard`) or of [`Standard.apply()`](`pointblank.Standard.apply`).
    The name tested is the table's own name, without a schema or a file extension.

    Parameters
    ----------
    text
        The text that a table's name must end with.
    case_sensitive
        Whether the comparison is case-sensitive. The default is `False`.

    Returns
    -------
    TableSelector
        A table selector, which can be combined with other table selectors with `&` (and), `|`
        (or), `-` (difference), and `~` (not).

    Examples
    --------
    Here, a standard for the dimension tables of a warehouse applies to the tables whose names
    end with `"_dim"`:

    ```{python}
    import pointblank as pb
    import polars as pl

    tables = {
        "customers_dim": pl.DataFrame({"id": [1, 2]}),
        "products_dim": pl.DataFrame({"id": [1, 2]}),
        "orders_fact": pl.DataFrame({"id": [1, 2]}),
    }

    dim_standard = pb.Standard(
        name="dimension-keys",
        steps=[pb.Step("rows_distinct", columns_subset="id")],
        applies_to=pb.tbl_ends_with("_dim"),
    )

    dim_standard.find_tables(tables)
    ```

    The fact table is left out, so only the two dimension tables would be validated.
    """
    _check_text(text, "tbl_ends_with")
    return _TblEndsWith(text=text, case_sensitive=case_sensitive)


def tbl_contains(text: str, case_sensitive: bool = False) -> TableSelector:
    """
    Select tables whose names contain some text.

    `tbl_contains()` selects the tables whose names contain `text=` anywhere, which is useful
    when a word identifies a group of tables wherever it appears in their names (e.g., all tables
    about customers: `customers`, `stg_customer_events`, and `customer_addresses`). Like the other
    table selectors, it's used in the `applies_to=` argument of a
    [`Standard`](`pointblank.Standard`) or of [`Standard.apply()`](`pointblank.Standard.apply`).
    The name tested is the table's own name, without a schema or a file extension.

    Parameters
    ----------
    text
        The text that a table's name must contain.
    case_sensitive
        Whether the comparison is case-sensitive. The default is `False`.

    Returns
    -------
    TableSelector
        A table selector, which can be combined with other table selectors with `&` (and), `|`
        (or), `-` (difference), and `~` (not).

    Examples
    --------
    A standard for every table about customers, except the temporary ones, combines
    `tbl_contains()` with a negated [`tbl_ends_with()`](`pointblank.tbl_ends_with`):

    ```{python}
    import pointblank as pb
    import polars as pl

    tables = {
        "customers": pl.DataFrame({"id": [1]}),
        "stg_customer_events": pl.DataFrame({"id": [1]}),
        "customer_addresses_tmp": pl.DataFrame({"id": [1]}),
        "orders": pl.DataFrame({"id": [1]}),
    }

    customer_standard = pb.Standard(
        name="customer-tables",
        steps=[pb.Step("col_vals_not_null", columns="id")],
        applies_to=pb.tbl_contains("customer") & ~pb.tbl_ends_with("_tmp"),
    )

    customer_standard.find_tables(tables)
    ```

    The temporary table is excluded by the second selector, and `orders` doesn't contain the
    word at all.
    """
    _check_text(text, "tbl_contains")
    return _TblContains(text=text, case_sensitive=case_sensitive)


def tbl_matches(pattern: str, case_sensitive: bool = False) -> TableSelector:
    """
    Select tables whose names match a regular expression.

    `tbl_matches()` selects the tables whose names match the regular expression `pattern=`. As
    with the column selector [`matches()`](`pointblank.matches`), a name matches when the pattern
    is found anywhere in it (as with `re.search()`), so use `^` and `$` to match a whole name
    (e.g., `r"^(customers|orders)$"` selects exactly those two tables, while
    `"customers|orders"` would also select `customers_archive`). Like the other table selectors,
    it's used in the `applies_to=` argument of a [`Standard`](`pointblank.Standard`) or of
    [`Standard.apply()`](`pointblank.Standard.apply`). The name tested is the table's own name,
    without a schema or a file extension.

    Parameters
    ----------
    pattern
        The regular expression that a table's name must match.
    case_sensitive
        Whether the matching is case-sensitive. The default is `False`.

    Returns
    -------
    TableSelector
        A table selector, which can be combined with other table selectors with `&` (and), `|`
        (or), `-` (difference), and `~` (not).

    Raises
    ------
    ValueError
        If `pattern=` isn't a valid regular expression.

    Examples
    --------
    Monthly extracts are often named with the year and month. This selector finds the extracts
    of 2026:

    ```{python}
    import pointblank as pb
    import polars as pl

    tables = {
        "sales_2025_12": pl.DataFrame({"amount": [10.0]}),
        "sales_2026_01": pl.DataFrame({"amount": [12.5]}),
        "sales_2026_02": pl.DataFrame({"amount": [9.0]}),
        "sales_summary": pl.DataFrame({"amount": [31.5]}),
    }

    sales_standard = pb.Standard(
        name="monthly-sales",
        steps=[pb.Step("col_vals_ge", columns="amount", value=0)],
        applies_to=pb.tbl_matches(r"^sales_2026_\\d{2}$"),
    )

    sales_standard.find_tables(tables)
    ```

    The extract of December 2025 and the summary table don't match the pattern.
    """
    _check_text(pattern, "tbl_matches", arg="pattern")
    try:
        re.compile(pattern)
    except re.error as e:
        raise ValueError(
            f"`pattern=` of `tbl_matches()` isn't a valid regular expression: {e}."
        ) from e
    return _TblMatches(pattern=pattern, case_sensitive=case_sensitive)


def tbl_everything() -> TableSelector:
    """
    Select every table.

    `tbl_everything()` selects all the tables of a source. It's what a
    [`Standard`](`pointblank.Standard`) uses when neither it nor
    [`Standard.apply()`](`pointblank.Standard.apply`) has an `applies_to=` selector, so it's
    mostly useful for clarity, or as the start of a selection that leaves some tables out (e.g.,
    `pb.tbl_everything() - pb.tbl_starts_with("tmp_")`).

    Returns
    -------
    TableSelector
        A table selector, which can be combined with other table selectors with `&` (and), `|`
        (or), `-` (difference), and `~` (not).

    Examples
    --------
    A baseline standard often applies to every table but a few. Here, the scratch tables are left
    out:

    ```{python}
    import pointblank as pb
    import polars as pl

    tables = {
        "orders": pl.DataFrame({"id": [1, 2]}),
        "customers": pl.DataFrame({"id": [1, 2]}),
        "tmp_scratch": pl.DataFrame({"id": [1, 1]}),
    }

    baseline_standard = pb.Standard(
        name="baseline",
        steps=[pb.Step("rows_distinct")],
        applies_to=pb.tbl_everything() - pb.tbl_starts_with("tmp_"),
    )

    baseline_standard.find_tables(tables)
    ```

    New tables are picked up the next time the standard is applied, unless their names start
    with `"tmp_"`.
    """
    return _TblEverything()


def in_schema(schema: str) -> TableSelector:
    """
    Select the tables in a database schema.

    `in_schema()` selects the tables of a database that are in the schema `schema=` (as with
    `analytics.customers`, for the `customers` table in the `analytics` schema). When a
    [`Standard`](`pointblank.Standard`) is applied to a database, the tables of its default
    schema are listed, as well as the tables of each schema named with `in_schema()` in the
    selector. A table outside the default schema is named with its schema (e.g.,
    `"analytics.customers"`) in the results.

    The tables of a dictionary, a directory, or a list of files have no schema, so `in_schema()`
    selects none of them.

    Parameters
    ----------
    schema
        The name of the schema. It must match the database's name of the schema exactly.

    Returns
    -------
    TableSelector
        A table selector, which can be combined with other table selectors with `&` (and), `|`
        (or), `-` (difference), and `~` (not), as in
        `pb.in_schema("analytics") & pb.tbl_starts_with("dim_")`.

    Examples
    --------
    Let's make a DuckDB database with a table in its default schema (`main`) and two in an
    `analytics` schema.

    ```{python}
    import ibis
    import pointblank as pb
    import polars as pl

    con = ibis.duckdb.connect()
    con.raw_sql("CREATE SCHEMA analytics")

    con.create_table("orders", pl.DataFrame({"id": [1, 2]}))
    con.create_table("customers", pl.DataFrame({"id": [1, 2]}), database="analytics")
    con.create_table("products", pl.DataFrame({"id": [1, 2]}), database="analytics")

    analytics_standard = pb.Standard(
        name="analytics-keys",
        steps=[pb.Step("rows_distinct", columns_subset="id")],
        applies_to=pb.in_schema("analytics"),
    )

    analytics_standard.find_tables(con)
    ```

    Only the tables of the `analytics` schema are selected, and they're named with their schema.
    """
    _check_text(schema, "in_schema", arg="schema")
    return _InSchema(schema=schema)


# ─── Sources ────────────────────────────────────────────────────────────────────

# The files of a directory or a glob pattern that are read as tables
_FILE_SUFFIXES = (".csv", ".parquet")

# Database files, which are connected to with a connection string rather than read as tables
_DATABASE_FILE_SUFFIXES = {
    ".ddb": "duckdb",
    ".duckdb": "duckdb",
    ".db": "sqlite",
    ".sqlite": "sqlite",
    ".sqlite3": "sqlite",
}

# The names Ibis gives the in-memory tables it registers (e.g., `ibis_pandas_memtable_<id>`)
_IBIS_MEMTABLE_NAME = re.compile(r"^ibis_\w*memtable_[a-z0-9]+$")


@dataclass
class _TableRef:
    # A table found in a source: its own name, its schema (for a database), the name it's given
    # in the results, and a function that gets the table
    name: str
    schema: str | None
    qualified: str
    load: Callable[[], Any] = field(repr=False, compare=False)


def _discover_tables(source: Any, schemas: set[str]) -> list[_TableRef]:
    """
    Find the tables of a source, without reading them.

    `schemas` are the schemas named in the selector, whose tables are listed (besides those of
    the default schema) when the source is a database.
    """
    from pointblank.validate import _process_data

    if isinstance(source, dict):
        refs = []
        for name, table in source.items():
            if not isinstance(name, str):
                raise TypeError(
                    "The keys of a dictionary of tables must be the names of the tables (strings), "
                    f"not {name!r}."
                )
            refs.append(
                _TableRef(
                    name=name,
                    schema=None,
                    qualified=name,
                    load=lambda table=table: _process_data(table, lazy=True),
                )
            )
        return refs

    if _is_ibis_backend(source):
        return _database_tables(source, schemas)

    if isinstance(source, (list, tuple)):
        return _file_tables([Path(path) for path in source])

    if isinstance(source, (str, Path)):
        text = str(source)
        path = Path(source)
        if isinstance(source, str) and "://" in text and not path.exists():
            return _database_tables(_connect(text), schemas)
        if path.is_dir():
            files = sorted(p for p in path.iterdir() if _is_table_file(p))
            if not files:
                warnings.warn(
                    f"The directory {text!r} has no table files ({', '.join(_FILE_SUFFIXES)}).",
                    stacklevel=3,
                )
            return _file_tables(files)
        # (a file is checked for before a glob pattern, since a file's name can have `[`)
        if path.is_file():
            return _file_tables([path])
        if any(char in text for char in "*?["):
            files = [Path(p) for p in sorted(glob.glob(text)) if _is_table_file(Path(p))]
            if not files:
                warnings.warn(
                    f"The glob pattern {text!r} matches no table files "
                    f"({', '.join(_FILE_SUFFIXES)}).",
                    stacklevel=3,
                )
            return _file_tables(files)
        raise FileNotFoundError(f"No file, directory, or files matching {text!r} were found.")

    raise TypeError(
        "The source of a standard must be a dictionary of tables, an Ibis connection, a "
        "connection string, a directory, a glob pattern, or a list of files, not a "
        f"{type(source).__name__} object. To validate a single table, use `validate()`, or put "
        'the table in a dictionary (e.g., `{"orders": orders}`).'
    )


def _is_ibis_backend(source: Any) -> bool:
    try:
        from ibis.backends import BaseBackend
    except ImportError:  # pragma: no cover
        return False
    return isinstance(source, BaseBackend)


def _is_table_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in _FILE_SUFFIXES


def _connect(connection_string: str) -> Any:
    from pointblank._utils import _is_lib_present
    from pointblank.validate import _handle_connection_errors

    if "::" in connection_string:
        raise ValueError(
            "The connection string of a standard's source names the database, not a table, so "
            f"it can't have a `::table` part: {connection_string!r}. The standard's "
            "`applies_to=` selector chooses the tables."
        )
    if not _is_lib_present(lib_name="ibis"):  # pragma: no cover
        raise ImportError(
            "The Ibis library is not installed but is required for database connection strings.\n"
            "Install it with: pip install 'ibis-framework[duckdb]' (or other backend as needed)"
        )

    import ibis

    try:
        return ibis.connect(connection_string)
    except Exception as e:
        _handle_connection_errors(e, connection_string)


def _database_tables(con: Any, schemas: set[str]) -> list[_TableRef]:
    try:
        default_schema = con.current_database
    except Exception:  # pragma: no cover
        default_schema = None

    refs = [
        _TableRef(
            name=name, schema=default_schema, qualified=name, load=lambda name=name: con.table(name)
        )
        for name in con.list_tables()
        if not _IBIS_MEMTABLE_NAME.match(name)
    ]

    for schema in sorted(schemas - {default_schema}):
        try:
            names = con.list_tables(database=schema)
        except Exception as e:
            raise ValueError(
                f"The tables of the schema {schema!r} (from `in_schema()`) couldn't be listed: {e}"
            ) from e
        # Some backends list no tables for a schema that doesn't exist, rather than failing
        if not names and schema not in (_list_schemas(con) or [schema]):
            raise ValueError(f"The database has no schema {schema!r} (from `in_schema()`).")
        refs.extend(
            _TableRef(
                name=name,
                schema=schema,
                qualified=f"{schema}.{name}",
                load=lambda name=name, schema=schema: con.table(name, database=schema),
            )
            for name in names
            if not _IBIS_MEMTABLE_NAME.match(name)
        )

    return refs


def _list_schemas(con: Any) -> list[str] | None:
    try:
        return list(con.list_databases())
    except Exception:  # pragma: no cover
        # The schemas can't be listed, so the schema is taken to exist (and to be empty)
        return None


def _file_tables(paths: list[Path]) -> list[_TableRef]:
    # The same file given twice (e.g., as `orders.csv` and `./orders.csv`) is one table
    unique_paths, seen = [], set()
    for path in paths:
        if path.resolve() not in seen:
            seen.add(path.resolve())
            unique_paths.append(path)
    paths = unique_paths

    # A table is named by the file's stem, or by the file name when files share a stem (e.g.,
    # `orders.csv` and `orders.parquet`), or else by the path
    stems = [path.stem for path in paths]
    file_names = [path.name for path in paths]
    names = []
    for path, stem, file_name in zip(paths, stems, file_names):
        if stems.count(stem) == 1:
            names.append(stem)
        elif file_names.count(file_name) == 1:
            names.append(file_name)
        else:
            names.append(str(path))
    # (a name can still be shared, as the stem of `x.csv.csv` is the file name of `x.csv`, and
    # those tables are named by their paths)
    names = [str(path) if names.count(name) > 1 else name for name, path in zip(names, paths)]

    return [
        _TableRef(
            name=name,
            schema=None,
            qualified=name,
            load=lambda path=path: _load_file(path),
        )
        for name, path in zip(names, paths)
    ]


def _load_file(path: Path) -> Any:
    from pointblank.validate import _process_data

    suffix = path.suffix.lower()
    if suffix not in _FILE_SUFFIXES:
        hint = ""
        if suffix in _DATABASE_FILE_SUFFIXES:
            hint = (
                " It looks like a database file: to validate its tables, use a connection string "
                f"(e.g., '{_DATABASE_FILE_SUFFIXES[suffix]}://{path.resolve()}') or an Ibis "
                "connection as the source."
            )
        raise ValueError(
            f"The file {str(path)!r} can't be read as a table, since only "
            f"{' and '.join(_FILE_SUFFIXES)} files can.{hint}"
        )

    # The schema is read now (from the header of a CSV file or the metadata of a Parquet file), so
    # that a file that can't be read is recorded as such, rather than failing its steps
    table = _process_data(path, lazy=True)
    if hasattr(table, "collect_schema"):
        table.collect_schema()
    return table


# ─── Standards ──────────────────────────────────────────────────────────────────


def _is_validation_method(method: str) -> bool:
    # A validation method is a public method of `Validate` with an `active=` argument
    from pointblank.validate import Validate

    function = getattr(Validate, method, None) if not method.startswith("_") else None
    if not callable(function):
        return False
    try:
        return "active" in inspect.signature(function).parameters
    except (TypeError, ValueError):  # pragma: no cover
        return False


@dataclass
class Standard:
    """
    A validation plan that's written once and applied to many tables.

    A `Standard` is a reusable set of validation steps for a whole group of tables: all the
    tables in a database schema, every table whose name follows a pattern, or every file in a
    directory. Where a [`Contract`](`pointblank.Contract`) describes one particular table, a
    standard describes what *every* table of a kind should look like. "Every email column holds
    valid addresses", "every table has unique rows", or "every `*_id` column is complete" are
    typical rules of a standard.

    Calling [`apply()`](`pointblank.Standard.apply`) with a *source* (a database, a directory of
    files, or a dictionary of tables) finds the tables that the `applies_to=` selector chooses,
    validates each one separately with the steps, and collects the results in a
    [`StandardResult`](`pointblank.StandardResult`). Since the tables are found anew each time,
    applying the standard again after new tables appear validates them too, with no change to
    the standard.

    The steps can use column selectors (like [`matches()`](`pointblank.matches`) or
    [`ends_with()`](`pointblank.ends_with`)), which are resolved against the columns of each
    table. So `columns=pb.matches("email")` checks the `email` column of one table and the
    `customer_email` and `billing_email` columns of another. A step whose selector matches none of
    a table's columns doesn't apply to that table (see *Steps That Don't Apply* below).

    Parameters
    ----------
    name
        A short, unique name for the standard (e.g., `"email-fields"`). It's part of the label of
        each table's validation. It must be a non-empty string.
    steps
        The validation steps, as a list of [`Step`](`pointblank.Step`) objects (e.g.,
        `pb.Step("col_vals_not_null", columns=pb.matches("_id$"))`) or as a
        [`Steps`](`pointblank.Steps`) object. Any validation method can be used. The steps run in
        order on each table.
    applies_to
        A table selector that chooses the tables of a source to validate, such as
        [`tbl_matches()`](`pointblank.tbl_matches`),
        [`tbl_starts_with()`](`pointblank.tbl_starts_with`), or
        [`in_schema()`](`pointblank.in_schema`), possibly combined with `&`, `|`, `-`, and `~`.
        The `applies_to=` argument of [`apply()`](`pointblank.Standard.apply`) takes precedence
        over it. If neither is given, every table of the source is validated.
    version
        A version string for the standard, such as `"1.0.0"`. It's added to the label of each
        table's validation (e.g., `"Standard: email-fields v1.0.0"`) and recorded in its
        governance metadata.
    owner
        The person or team responsible for the standard. It's recorded in the governance metadata
        of each table's validation.
    consumers
        Who depends on the tables meeting the standard, as a string or a list of strings. It's
        recorded in the governance metadata of each table's validation.
    description
        An optional longer description of the standard's purpose. It's kept with the standard but
        doesn't appear in validation reports.
    thresholds
        The [`Thresholds`](`pointblank.Thresholds`) of each table's validation (or any of the
        shorthands that `Validate(thresholds=)` takes), which set when a failing step reaches the
        'warning', 'error', or 'critical' level. Steps can have thresholds of their own.

    Returns
    -------
    Standard
        A `Standard` object. Apply it to a source with
        [`apply()`](`pointblank.Standard.apply`), or to a single table with
        [`validate()`](`pointblank.Standard.validate`).

    Raises
    ------
    ValueError
        If `name=` is empty or a step names something other than a validation method.
    TypeError
        If `steps=` isn't a list of `Step` objects or a `Steps` object, `applies_to=` isn't a table
        selector, or `version=`, `owner=`, `description=`, or `consumers=` isn't a string (or, for
        `consumers=`, a list of strings).

    Sources of Tables
    -----------------
    The `source=` of [`apply()`](`pointblank.Standard.apply`) and
    [`find_tables()`](`pointblank.Standard.find_tables`) can be:

    - a dictionary of names to tables (any table that `Validate` takes, or paths to CSV and
    Parquet files)
    - an Ibis connection to a database (e.g., `ibis.duckdb.connect("warehouse.ddb")`), or a
    connection string without a `::table` part (e.g., `"duckdb:///warehouse.ddb"`)
    - a directory, whose `.csv` and `.parquet` files are the tables
    - a glob pattern (e.g., `"data/marts/*.parquet"`), a list of paths to CSV and Parquet files,
    or the path of one such file

    A table of a directory or a list of files is named by the file name without its extension
    (e.g., `orders` for `orders.parquet`), or by its file name or path when that name is shared
    (as with `orders.csv` and `orders.parquet`). Files are read lazily (as Polars `LazyFrame`s), so
    the tables of a large source aren't all held in memory at once. The tables of a database are
    those of its default schema, plus the tables of every schema named with `in_schema()` in the
    selector. A table outside the default schema is named with its schema (e.g.,
    `"analytics.customers"`).

    Steps That Don't Apply
    ----------------------
    A standard is meant for tables with different columns, so a step whose column selector
    matches none of a table's columns is *not applicable* to it, rather than an error. The step
    is kept in the table's validation as an inactive step with a "Not applicable" note, so the
    report shows that it was considered. Inactive steps don't count toward
    [`all_passed()`](`pointblank.Validate.all_passed`) or the health and dimension scores. A
    table that none of the steps apply to is listed by
    [`not_applicable_tables()`](`pointblank.StandardResult.not_applicable_tables`).

    A column named with a string is required, though: if a table doesn't have it, the step
    can't be evaluated, which counts as a failure (as it would in any validation). So use a
    selector for a column that some tables don't have, and a name for a column that every table
    must have.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Let's write a standard for every column of an email address, wherever it appears: an
    address must be present and must look like an address. The `matches()` selector finds the
    email columns of each table, whatever they're called.

    ```{python}
    import pointblank as pb
    import polars as pl

    email_standard = pb.Standard(
        name="email-fields",
        version="1.0.0",
        owner="data-governance",
        steps=[
            pb.Step("col_vals_not_null", columns=pb.matches("email")),
            pb.Step(
                "col_vals_regex", columns=pb.matches("email"), pattern=r"^[^@\\s]+@[^@\\s]+\\.\\w+$"
            ),
        ],
        thresholds=pb.Thresholds(warning=1, error=0.2),
    )

    email_standard
    ```

    Here are three tables, two with email columns. The `orders` table has a missing address and
    a malformed one, and the `products` table has no email column at all.

    ```{python}
    customers = pl.DataFrame(
        {
            "customer_id": [1, 2, 3],
            "email": ["ana@example.com", "bo@example.org", "cy@example.net"],
        }
    )

    orders = pl.DataFrame(
        {
            "order_id": [10, 11, 12, 13],
            "customer_email": ["ana@example.com", None, "bo@example", "cy@example.net"],
        }
    )

    products = pl.DataFrame({"sku": ["A-1", "B-2"], "price": [9.99, 24.50]})

    result = email_standard.apply(
        {"customers": customers, "orders": orders, "products": products}
    )

    result
    ```

    The result has a validation for each table, with all of them in one report. The `customers`
    table passes, the `orders` table has a failing test unit in each step, and the steps of the
    `products` table are inactive, since they don't apply to it. The result can also be checked
    in code:

    ```{python}
    print(result.passed)
    print(result.failing_tables())
    print(result.not_applicable_tables())
    ```

    A table's own validation is available by its name (e.g., `result["orders"]`), with all the
    methods of a [`Validate`](`pointblank.Validate`) object, such as
    [`get_step_report()`](`pointblank.Validate.get_step_report`) and
    [`get_data_extracts()`](`pointblank.Validate.get_data_extracts`).

    See Also
    --------
    StandardResult : The results of applying a standard to the tables of a source.
    Contract : A declarative contract for one particular table.
    tbl_matches : Select tables whose names match a regular expression.
    in_schema : Select the tables in a database schema.
    """

    name: str
    steps: list[Step] | Steps = field(default_factory=list)
    applies_to: TableSelector | None = None
    version: str | None = None
    owner: str | None = None
    consumers: str | list[str] | None = None
    description: str | None = None
    thresholds: int | float | bool | tuple | dict | Thresholds | None = None

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("Standard name must be a non-empty string.")

        _check_metadata("Standard", self)

        if isinstance(self.steps, Steps):
            self.steps = list(self.steps._steps)
        if not isinstance(self.steps, list):
            raise TypeError("Standard steps must be a list of Step objects or a Steps object.")
        for i, step in enumerate(self.steps):
            if not isinstance(step, Step):
                raise TypeError(
                    f"All items in steps must be Step objects, got {type(step).__name__} "
                    f"at index {i}."
                )
            if not _is_validation_method(step.method):
                raise ValueError(
                    f"The step at index {i} names {step.method!r}, which isn't a validation "
                    "method of `Validate`."
                )

        # Step thresholds are kept in the form that `Step.to_dict()` gives them (a mapping of
        # the levels), so that a standard read from YAML is equal to the one that was written
        self.steps = [_normalize_step_thresholds(step) for step in self.steps]

        if self.applies_to is not None and not isinstance(self.applies_to, TableSelector):
            raise TypeError(
                "`applies_to=` must be a table selector (such as `pb.tbl_matches()` or "
                f"`pb.in_schema()`), not a {type(self.applies_to).__name__} object."
            )

        # The thresholds are kept as a `Thresholds` object, so that a standard read from YAML is
        # equal to the one that was written
        if self.thresholds is not None:
            from pointblank.thresholds import Thresholds, _normalize_thresholds_creation

            if not isinstance(self.thresholds, Thresholds):
                self.thresholds = _normalize_thresholds_creation(cast(Any, self.thresholds))

    def _label(self) -> str:
        return f"Standard: {self.name}" + (f" v{self.version}" if self.version else "")

    def _selector(self, applies_to: TableSelector | None) -> TableSelector:
        if applies_to is not None:
            return _check_applies_to(applies_to)
        return self.applies_to if self.applies_to is not None else _TblEverything()

    def to_validate(self, data: IntoDataFrame, tbl_name: str | None = None) -> Validate:
        """
        Compile the standard into a validation plan for a table, without running it.

        This method makes the [`Validate`](`pointblank.Validate`) object that
        [`apply()`](`pointblank.Standard.apply`) makes for each table: it has the standard's
        steps, thresholds, and governance metadata (owner, consumers, and version), and a label
        of the form `"Standard: <name> v<version>"`. A step whose column selector matches none of
        the table's columns will be not applicable when the validation is interrogated (see the
        *Steps That Don't Apply* section of [`Standard`](`pointblank.Standard`)).

        Use it to add checks that only one table needs, or to set
        [`Actions`](`pointblank.Actions`), before calling
        [`interrogate()`](`pointblank.Validate.interrogate`). The standard itself isn't changed.

        Parameters
        ----------
        data
            The table to validate. Any table type that `Validate` takes can be used.
        tbl_name
            The name of the table, for the validation's `tbl_name=`.

        Returns
        -------
        Validate
            A `Validate` object with the standard's steps, not yet interrogated.

        Raises
        ------
        TypeError
            If a step's arguments don't fit its validation method (e.g., a misspelled argument
            name), since step arguments are only checked when the standard is compiled.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Let's compile a standard for one table and add a check of its own before interrogating.

        ```{python}
        import pointblank as pb
        import polars as pl

        id_standard = pb.Standard(
            name="id-columns",
            steps=[pb.Step("col_vals_not_null", columns=pb.ends_with("_id"))],
        )

        orders = pl.DataFrame(
            {"order_id": [1, 2, 3], "customer_id": [7, None, 9], "amount": [20.0, 5.5, -1.0]}
        )

        (
            id_standard.to_validate(orders, tbl_name="orders")
            .col_vals_ge(columns="amount", value=0)
            .interrogate()
        )
        ```

        The selector of the standard's step finds the two ID columns, so the step expands into
        two steps, and the missing customer ID fails the second. The third step, which only this
        table has, flags the negative amount.
        """
        from pointblank.validate import Validate

        validation = Validate(
            data=data,
            tbl_name=tbl_name,
            label=self._label(),
            thresholds=self.thresholds,
            owner=self.owner,
            consumers=self.consumers,
            version=self.version,
        )
        validation._unmatched_not_applicable = True
        steps = self.steps._steps if isinstance(self.steps, Steps) else self.steps
        if steps:
            validation.add_steps(Steps(steps=list(steps)))
        return validation

    def validate(self, data: IntoDataFrame, tbl_name: str | None = None) -> Validate:
        """
        Check a single table against the standard.

        This compiles the standard for the table (with
        [`to_validate()`](`pointblank.Standard.to_validate`)) and interrogates it. It's what
        [`apply()`](`pointblank.Standard.apply`) does for each table it finds, so it's a quick
        way to try a standard on one table, or to check a table that's not part of a source.

        Parameters
        ----------
        data
            The table to validate. Any table type that `Validate` takes can be used.
        tbl_name
            The name of the table, for the validation's `tbl_name=`.

        Returns
        -------
        Validate
            An interrogated `Validate` object.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Let's try a standard for amount columns on a table of refunds before applying it to a
        whole warehouse.

        ```{python}
        import pointblank as pb
        import polars as pl

        amount_standard = pb.Standard(
            name="amount-columns",
            steps=[
                pb.Step("col_vals_not_null", columns=pb.contains("amount")),
                pb.Step("col_vals_ge", columns=pb.contains("amount"), value=0),
            ],
        )

        refunds = pl.DataFrame({"refund_id": [1, 2, 3], "refund_amount": [15.0, 0.0, -3.5]})

        amount_standard.validate(refunds, tbl_name="refunds")
        ```

        The negative refund fails the second step. The validation is an ordinary interrogated
        `Validate` object, so a check like `all_passed()` works on it as well.
        """
        return self.to_validate(data, tbl_name=tbl_name).interrogate()

    def find_tables(self, source: Any, applies_to: TableSelector | None = None) -> list[str]:
        """
        List the tables of a source that the standard applies to.

        This method finds the tables of a source and selects those that
        [`apply()`](`pointblank.Standard.apply`) would validate, without reading or validating
        any of them. Use it to check a selector before applying a standard to a large source,
        or to see which tables a standard covers now (such as tables that were added since it
        was last applied).

        Parameters
        ----------
        source
            The tables: a dictionary of names to tables, an Ibis connection or a connection
            string, a directory, a glob pattern, or a list of files (see the *Sources of Tables*
            section of [`Standard`](`pointblank.Standard`)).
        applies_to
            A table selector that's used instead of the standard's `applies_to=`.

        Returns
        -------
        list[str]
            The names of the selected tables, in the order of the source (sorted by name for the
            files of a directory or a glob pattern).

        Examples
        --------
        Here's a directory with three files, two of them extracts of customer data.

        ```{python}
        import pointblank as pb
        import polars as pl
        import tempfile
        from pathlib import Path

        landing = Path(tempfile.mkdtemp())

        pl.DataFrame({"id": [1, 2]}).write_csv(landing / "customers_eu.csv")
        pl.DataFrame({"id": [3, 4]}).write_csv(landing / "customers_us.csv")
        pl.DataFrame({"sku": ["A"]}).write_parquet(landing / "products.parquet")

        customer_standard = pb.Standard(
            name="customer-extracts",
            steps=[pb.Step("rows_distinct")],
            applies_to=pb.tbl_starts_with("customers_"),
        )

        customer_standard.find_tables(landing)
        ```

        The tables are named by their files, without the extensions. With `applies_to=`, the
        same standard can be pointed at a different selection:

        ```{python}
        customer_standard.find_tables(landing, applies_to=pb.tbl_everything())
        ```

        All three files are tables of the directory.
        """
        selector = self._selector(applies_to)
        return [ref.qualified for ref in _select_tables(source, selector)]

    def apply(self, source: Any, applies_to: TableSelector | None = None) -> StandardResult:
        """
        Validate every table of a source that the standard applies to.

        This method finds the tables of a source, selects them with the `applies_to=` selector,
        and validates each one with the standard's steps (as
        [`validate()`](`pointblank.Standard.validate`) does). Each table gets a validation of its
        own, named with the table's name, so a table that fails doesn't stop the others from
        being validated. The results come back in a
        [`StandardResult`](`pointblank.StandardResult`), which shows all the validations in one
        report and tells which tables failed.

        The tables are found when the method is called, so applying a standard on a schedule
        validates new tables as they appear.

        Parameters
        ----------
        source
            The tables: a dictionary of names to tables, an Ibis connection or a connection
            string, a directory, a glob pattern, or a list of files (see the *Sources of Tables*
            section of [`Standard`](`pointblank.Standard`)).
        applies_to
            A table selector that's used instead of the standard's `applies_to=`. If neither is
            given, every table of the source is validated.

        Returns
        -------
        StandardResult
            The validations of the tables, in the order of the source. A table that couldn't be
            read is in its [`errors`](`pointblank.StandardResult`) instead.

        Raises
        ------
        TypeError
            If `source=` isn't one of the kinds of sources, or a step's arguments don't fit its
            validation method.
        FileNotFoundError
            If `source=` is a path that doesn't exist.

        Warns
        -----
        UserWarning
            If no table of the source is selected (the result is then empty).

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Let's set up a DuckDB database with a few tables in two schemas: the tables of the
        default schema (`main`) are raw extracts, and the `marts` schema has the tables that
        analysts use.

        ```{python}
        import ibis
        import pointblank as pb
        import polars as pl

        con = ibis.duckdb.connect()
        con.raw_sql("CREATE SCHEMA marts")

        con.create_table("raw_events", pl.DataFrame({"event_id": [1, 1, 2]}))
        con.create_table(
            "dim_customers",
            pl.DataFrame({"customer_id": [1, 2, 3], "region": ["EU", "US", None]}),
            database="marts",
        )
        con.create_table(
            "dim_products",
            pl.DataFrame({"product_id": [10, 11], "category": ["toys", "books"]}),
            database="marts",
        )
        con.create_table(
            "fct_sales",
            pl.DataFrame({"customer_id": [1, 2, 2], "product_id": [10, 10, 11]}),
            database="marts",
        )

        con.list_tables(database="marts")
        ```

        Our standard for dimension tables says that each must have unique rows and that its
        columns are complete. It applies to the tables of the `marts` schema whose names start
        with `"dim_"`.

        ```{python}
        dim_standard = pb.Standard(
            name="dimension-tables",
            version="2.1.0",
            steps=[
                pb.Step("rows_distinct"),
                pb.Step("col_vals_not_null", columns=pb.everything()),
            ],
            applies_to=pb.in_schema("marts") & pb.tbl_starts_with("dim_"),
        )

        result = dim_standard.apply(con)

        result
        ```

        The standard found the two dimension tables, and the report has a section for each. The
        `dim_customers` table has a missing region, so it fails:

        ```{python}
        result.failing_tables()
        ```

        The same standard can be applied with another selector, for instance to check the
        uniqueness of the raw tables too:

        ```{python}
        dim_standard.apply(con, applies_to=pb.tbl_starts_with("raw_")).failing_tables()
        ```

        The `raw_events` table has a duplicate row, so it fails the first step.
        """
        selector = self._selector(applies_to)
        refs = _select_tables(source, selector)
        if not refs:
            warnings.warn(
                f"No table of the source was selected by {selector!r}, so the standard "
                f"{self.name!r} validated nothing.",
                stacklevel=2,
            )

        validations = []
        errors: dict[str, Exception] = {}
        for ref in refs:
            try:
                data = ref.load()
            except Exception as e:
                errors[ref.qualified] = e
                continue
            validations.append(self.to_validate(data, tbl_name=ref.qualified).interrogate())

        return StandardResult(*validations, standard=self, errors=errors)

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the standard to a dictionary.

        This method gives the standard as plain Python data, ready to be written as JSON or
        stored in a configuration system. It's the structure that
        [`to_yaml()`](`pointblank.Standard.to_yaml`) writes, without the top-level `standard`
        key, and [`from_dict()`](`pointblank.Standard.from_dict`) turns it back into a
        `Standard`.

        The dictionary always has a `"name"` key, and the other fields are only included when
        they're set. Each step becomes a single-key mapping from the method's name to its
        arguments (as with [`Step.to_dict()`](`pointblank.Step.to_dict`)), or just the method's
        name for a step without arguments (like `"rows_distinct"`), and the thresholds
        become a mapping of the levels that are set. Column selectors (like
        [`matches()`](`pointblank.matches`)) and the `applies_to=` table selector become
        `{"python": <code>}` blocks with the code that makes them (e.g.,
        `{"python": "pb.matches('email')"}`). That code is in the subset of Python that's read
        back without `allow_python=True`, so a standard with selectors can be shared as data.

        Returns
        -------
        dict[str, Any]
            A dictionary representation of the standard.

        Examples
        --------
        Let's convert a standard for the ID columns of the staging tables.

        ```{python}
        import pointblank as pb

        id_standard = pb.Standard(
            name="staging-ids",
            version="1.2.0",
            owner="data-platform",
            steps=[pb.Step("col_vals_not_null", columns=pb.ends_with("_id"))],
            applies_to=pb.tbl_starts_with("stg_") - pb.tbl_ends_with("_tmp"),
            thresholds=pb.Thresholds(warning=1),
        )

        id_standard.to_dict()
        ```

        The selectors are written as the code that makes them, and the unset fields (like
        `consumers`) are left out. The dictionary converts directly to JSON with
        `json.dumps()`.
        """
        result: dict[str, Any] = {"name": self.name}

        if self.version is not None:
            result["version"] = self.version
        if self.owner is not None:
            result["owner"] = self.owner
        if self.consumers is not None:
            result["consumers"] = self.consumers
        if self.description is not None:
            result["description"] = self.description

        if self.applies_to is not None:
            result["applies_to"] = {"python": self.applies_to._code()}

        steps = self.steps._steps if isinstance(self.steps, Steps) else self.steps
        if steps:
            result["steps"] = [_step_to_data(step) for step in steps]

        if self.thresholds is not None:
            from pointblank.contract import _thresholds_to_dict

            thresholds = _thresholds_to_dict(cast("Thresholds", self.thresholds))
            if thresholds:
                result["thresholds"] = thresholds

        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any], allow_python: bool = False) -> Standard:
        """
        Create a standard from a dictionary.

        This is the reverse of [`to_dict()`](`pointblank.Standard.to_dict`). Use it when a
        standard comes from somewhere other than a YAML file, such as a JSON document or a
        configuration service. To read a YAML file, use
        [`from_yaml()`](`pointblank.Standard.from_yaml`).

        The keys are the standard's parameter names, and only `"name"` is required. `"steps"`
        is a list of single-key mappings from a method's name to its arguments, `"thresholds"`
        maps any of `"warning"`, `"error"`, and `"critical"` to a value (or is a number or a list
        of the levels, as with `Validate(thresholds=)`), and `"applies_to"` is a
        `{"python": <code>}` block that makes a table selector. A column selector in a step's
        arguments is a `{"python": <code>}` block too. A whole-number `"version"` is taken as a
        string.

        The code of a block is read without being run when it only calls the selector functions
        (`pb.matches()`, `pb.tbl_starts_with()`, `pb.in_schema()`, and the others) with literal
        arguments, combined with `&`, `|`, `-`, and `~`. Any other code is only run with
        `allow_python=True`, since it can do anything the Python session can.

        Parameters
        ----------
        data
            A dictionary describing a standard, in the form produced by
            [`to_dict()`](`pointblank.Standard.to_dict`).
        allow_python
            Whether to run Python code that isn't in the subset that's read without running it
            (e.g., a Polars expression in a `col_vals_expr` step). Only allow it for standards
            you trust. The default is `False`.

        Returns
        -------
        Standard
            A new `Standard` object.

        Raises
        ------
        ValueError
            If `"name"` is missing, a key isn't one of the standard's fields, or a step names
            something other than a validation method.
        TypeError
            If `"steps"` isn't a list, `"applies_to"` doesn't make a table selector, or `"version"`,
            `"owner"`, `"description"`, or `"consumers"` isn't a string (or, for `"consumers"`, a
            list of strings).
        YAMLValidationError
            If a block has Python code that isn't allowed to run, or running it fails.

        Examples
        --------
        Suppose a standard arrives as JSON from a configuration service. Once it's parsed, it's
        a dictionary that `from_dict()` turns into a `Standard`:

        ```{python}
        import json
        import pointblank as pb

        standard_json = '''
        {
          "name": "amount-columns",
          "owner": "finance",
          "applies_to": {"python": "pb.tbl_contains('payment')"},
          "steps": [
            {"col_vals_ge": {"columns": {"python": "pb.ends_with('_amount')"}, "value": 0}}
          ]
        }
        '''

        amount_standard = pb.Standard.from_dict(json.loads(standard_json))

        amount_standard
        ```

        The selectors were read from the blocks without running any code, so the standard is
        ready to be applied to the payment tables of a source.
        """
        if not isinstance(data, dict):
            raise TypeError(f"A standard must be a dictionary, not a {type(data).__name__} object.")
        unknown = [key for key in data if key not in _STANDARD_FIELDS]
        if unknown:
            raise ValueError(
                f"The standard has unknown fields: {', '.join(repr(key) for key in unknown)}. "
                f"Its fields are: {', '.join(_STANDARD_FIELDS)}."
            )
        if not data.get("name"):
            raise ValueError("A standard's dictionary must include a 'name' key.")

        applies_to = None
        if data.get("applies_to") is not None:
            applies_to = _eval_blocks(data["applies_to"], allow_python=allow_python)
            if not isinstance(applies_to, TableSelector):
                raise TypeError(
                    "The 'applies_to' of a standard must be a `python:` block that makes a table "
                    "selector, such as {'python': \"pb.tbl_starts_with('dim_')\"}, not "
                    f"{data['applies_to']!r}."
                )

        steps = []
        steps_data = data.get("steps")
        if steps_data is not None:
            if not isinstance(steps_data, list):
                raise TypeError("A standard's 'steps' must be a list.")
            for step_data in steps_data:
                # A step without arguments can be given by its method's name alone
                if isinstance(step_data, str):
                    step_data = {step_data: {}}
                if not isinstance(step_data, dict):
                    raise TypeError(
                        "Each of a standard's steps must be a mapping of a method's name to its "
                        f"arguments (or the name of a method without arguments), not {step_data!r}."
                    )
                steps.append(Step.from_dict(_eval_blocks(step_data, allow_python=allow_python)))

        # The thresholds can also be given in a shorthand of `Validate(thresholds=)`, such as a
        # number (the 'warning' level) or a list of the levels
        thresholds = data.get("thresholds")
        if isinstance(thresholds, dict):
            from pointblank.contract import _dict_to_thresholds

            thresholds = _dict_to_thresholds(thresholds)
        elif isinstance(thresholds, list):
            thresholds = tuple(thresholds)

        return cls(
            name=data["name"],
            steps=steps,
            applies_to=applies_to,
            version=_version_string(data.get("version")),
            owner=data.get("owner"),
            consumers=data.get("consumers"),
            description=data.get("description"),
            thresholds=thresholds,
        )

    @classmethod
    def from_yaml(cls, path: str | Path, allow_python: bool = False) -> Standard:
        """
        Read a standard from a YAML file.

        Keeping standards in YAML files makes them data: they can be reviewed and versioned
        like any other change, shared between teams, and collected in a directory that a
        [`StandardsRegistry`](`pointblank.StandardsRegistry`) reads. The file holds the standard
        under a top-level `standard:` key, as [`to_yaml()`](`pointblank.Standard.to_yaml`)
        writes it, or has the standard's fields at the top level. A hand-written standard might
        look like this:

        ```yaml
        standard:
          name: email-fields
          version: 1.0.0
          owner: data-governance
          applies_to:
            python: pb.in_schema("marts") & pb.tbl_matches("^(customers|orders)$")
          steps:
          - col_vals_not_null:
              columns:
                python: pb.matches("email")
          - col_vals_regex:
              columns:
                python: pb.matches("email")
              pattern: ^[^@]+@[^@]+$
          thresholds:
            warning: 1
        ```

        The `python:` blocks make the selectors. Code that only calls the selector functions
        with literal arguments (combined with `&`, `|`, `-`, and `~`) is read without being run.
        Other code is only run with `allow_python=True` (see
        [`from_dict()`](`pointblank.Standard.from_dict`)).

        Parameters
        ----------
        path
            The path to the YAML file.
        allow_python
            Whether to run Python code that isn't in the subset that's read without running it.
            Only allow it for standards you trust. The default is `False`.

        Returns
        -------
        Standard
            A new `Standard` object.

        Raises
        ------
        FileNotFoundError
            If no file exists at `path=`.
        ValueError
            If the file is empty or a field has an invalid value (see
            [`from_dict()`](`pointblank.Standard.from_dict`)).
        YAMLValidationError
            If a block has Python code that isn't allowed to run, or running it fails.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Let's write a standard for the key columns of the staging tables to a file and read it.

        ```{python}
        import pointblank as pb
        import polars as pl
        import tempfile
        from pathlib import Path

        standard_yaml = '''
        standard:
          name: staging-keys
          applies_to:
            python: pb.tbl_starts_with("stg_")
          steps:
          - col_vals_not_null:
              columns:
                python: pb.ends_with("_id")
        '''

        standard_path = Path(tempfile.mkdtemp()) / "staging-keys.yaml"
        standard_path.write_text(standard_yaml)

        keys_standard = pb.Standard.from_yaml(standard_path)

        keys_standard
        ```

        The standard works just like one written in Python:

        ```{python}
        keys_standard.apply(
            {
                "stg_orders": pl.DataFrame({"order_id": [1, 2], "customer_id": [7, None]}),
                "stg_customers": pl.DataFrame({"customer_id": [7, 8]}),
                "orders": pl.DataFrame({"order_id": [None]}),
            }
        ).failing_tables()
        ```

        The missing customer ID fails the `stg_orders` table, and the `orders` table isn't a
        staging table, so it wasn't validated.
        """
        import yaml

        yaml_path = Path(path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"YAML file not found: {path}")

        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if data is None:
            raise ValueError(f"YAML file is empty: {path}")
        if not isinstance(data, dict):
            raise ValueError(f"The YAML file {str(path)!r} doesn't hold a standard (a mapping).")

        if "standard" in data:
            data = data["standard"]

        return cls.from_dict(data, allow_python=allow_python)

    def to_yaml(self, path: str | Path | None = None) -> str:
        """
        Write the standard as YAML.

        YAML is the natural way to keep a standard: it can sit in version control, so changes
        to the rules go through review, and other teams can read it without running Python. This
        method writes the standard under a top-level `standard:` key, with the fields in a fixed
        order (the name and metadata first, then `applies_to`, the steps, and the thresholds).
        [`from_yaml()`](`pointblank.Standard.from_yaml`) reads the file back into an equal
        `Standard`, and a [`StandardsRegistry`](`pointblank.StandardsRegistry`) reads a whole
        directory of them.

        Column selectors and the `applies_to=` table selector are written as `python:` blocks
        with the code that makes them, which is read back without `allow_python=True` (see
        [`to_dict()`](`pointblank.Standard.to_dict`)). Other step arguments must be plain data
        (strings, numbers, booleans, dates, lists, and dictionaries), so expressions and
        functions can't be written.

        Parameters
        ----------
        path
            An optional path to write the YAML to. Any missing parent directories are created,
            and an existing file is overwritten. If `None` (the default), nothing is written.

        Returns
        -------
        str
            The YAML text. It's returned whether or not `path=` is given.

        Raises
        ------
        ValueError
            If a step argument can't be represented in YAML (for example, a Polars expression).
            Nothing is written to `path=` in this case.

        Examples
        --------
        Let's write a standard for the email columns of the tables in a `marts` schema.

        ```{python}
        import pointblank as pb

        email_standard = pb.Standard(
            name="email-fields",
            version="1.0.0",
            owner="data-governance",
            steps=[
                pb.Step("col_vals_not_null", columns=pb.matches("email")),
                pb.Step("col_vals_regex", columns=pb.matches("email"), pattern="^[^@]+@[^@]+$"),
            ],
            applies_to=pb.in_schema("marts"),
            thresholds=pb.Thresholds(warning=1, error=0.1),
        )

        print(email_standard.to_yaml())
        ```

        The selectors are written as `python:` blocks. With a path, the file is written too,
        and reading it back gives a standard equal to the original:

        ```{python}
        import tempfile
        from pathlib import Path

        standard_path = Path(tempfile.mkdtemp()) / "standards" / "email-fields.yaml"

        _ = email_standard.to_yaml(standard_path)

        pb.Standard.from_yaml(standard_path) == email_standard
        ```

        A directory of such files is a registry of standards, which
        [`StandardsRegistry`](`pointblank.StandardsRegistry`) applies all at once.
        """
        import yaml

        from pointblank.contract import _to_yaml_data

        data = _to_yaml_data({"standard": self.to_dict()}, what=f"Standard '{self.name}'")
        yaml_str = yaml.safe_dump(data, default_flow_style=False, sort_keys=False)

        if path is not None:
            yaml_path = Path(path)
            yaml_path.parent.mkdir(parents=True, exist_ok=True)
            with open(yaml_path, "w", encoding="utf-8") as f:
                f.write(yaml_str)

        return yaml_str

    def __repr__(self) -> str:
        parts = [f"Standard(name={self.name!r}"]
        if self.version:
            parts.append(f"version={self.version!r}")
        parts.append(f"steps={len(self.steps)}")
        parts.append(
            f"applies_to={self.applies_to if self.applies_to is not None else 'tbl_everything()'}"
        )
        return ", ".join(parts) + ")"


def _normalize_step_thresholds(step: Step) -> Step:
    from pointblank.thresholds import Thresholds

    if not isinstance(step.kwargs.get("thresholds"), (Thresholds, tuple)):
        return step
    return Step.from_dict(step.to_dict())


def _check_applies_to(applies_to: Any) -> TableSelector:
    if not isinstance(applies_to, TableSelector):
        raise TypeError(
            "`applies_to=` must be a table selector (such as `pb.tbl_matches()` or "
            f"`pb.in_schema()`), not a {type(applies_to).__name__} object."
        )
    return applies_to


def _select_tables(source: Any, selector: TableSelector) -> list[_TableRef]:
    refs = _discover_tables(source, selector._schemas())
    return [ref for ref in refs if selector._matches(ref.name, ref.schema)]


# ─── Serialization ──────────────────────────────────────────────────────────────

# The fields of a standard's dictionary (and of its YAML), in the order they're written
_STANDARD_FIELDS = (
    "name",
    "version",
    "owner",
    "consumers",
    "description",
    "applies_to",
    "steps",
    "thresholds",
)


def _step_to_data(step: Step) -> Any:
    # A step as a mapping of its method's name to its arguments, or as the method's name alone
    # when it has no arguments
    data = _selectors_to_python(step.to_dict())
    ((method, kwargs),) = data.items()
    return method if not kwargs else data


def _selectors_to_python(value: Any) -> Any:
    """
    Replace the column and table selectors (and `pb.where()` filters, and the `pb.list_len()` and
    `pb.elements()` columns) in step arguments with `python:` blocks.
    """
    from pointblank._nested import ListColumn
    from pointblank.preprocessing import _SqlFilter

    if isinstance(value, TableSelector):
        return {"python": value._code()}
    if isinstance(value, (_SqlFilter, ListColumn)):
        return {"python": value._to_code()}
    code = _column_code(value)
    if code is not None:
        return {"python": code}
    if isinstance(value, dict):
        return {k: _selectors_to_python(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_selectors_to_python(v) for v in value]
    return value


def _eval_blocks(value: Any, allow_python: bool) -> Any:
    """Evaluate the `python:` blocks of a standard's dictionary (as YAML configs do)."""
    from pointblank.yaml import (
        YAMLValidationError,
        _eval_declarative_code,
        _eval_python_code,
        _NotDeclarative,
    )

    if isinstance(value, dict):
        if "python" in value and len(value) == 1:
            code = value["python"]
            if not allow_python and isinstance(code, str):
                try:
                    _eval_declarative_code(code)
                except _NotDeclarative:
                    snippet = " ".join(code.split())
                    snippet = snippet if len(snippet) <= 80 else snippet[:77] + "..."
                    raise YAMLValidationError(
                        f"This standard contains Python code, which isn't run unless you allow "
                        f"it: `{snippet}`. Only the selector functions (such as `pb.matches()` "
                        "and `pb.tbl_starts_with()`) with literal arguments are read without "
                        "running code. Other code can do anything your Python session can (read "
                        "and write files, run commands), so only allow it for standards you "
                        "trust: use `allow_python=True` or `pb standard apply --allow-python`."
                    ) from None
                except Exception:
                    # The error is raised (with the code) by `_eval_python_code()`
                    pass
            return _eval_python_code(code, python_mode="allow" if allow_python else "deny")
        return {k: _eval_blocks(v, allow_python) for k, v in value.items()}
    if isinstance(value, list):
        return [_eval_blocks(v, allow_python) for v in value]
    return value


def _column_code(value: Any) -> str | None:
    """The code that makes a column selector or column reference, or `None` for other values."""
    from pointblank.column import (
        AndSelector,
        Column,
        ColumnLiteral,
        Contains,
        EndsWith,
        Everything,
        FirstN,
        LastN,
        Matches,
        NotSelector,
        OrSelector,
        ReferenceColumn,
        StartsWith,
        SubSelector,
    )

    def operand(selector: Any) -> str | None:
        code = _column_code(selector)
        if code is not None and isinstance(selector, (AndSelector, OrSelector, SubSelector)):
            return f"({code})"
        return code

    if isinstance(value, (StartsWith, EndsWith, Contains)):
        name = {StartsWith: "starts_with", EndsWith: "ends_with", Contains: "contains"}
        return _call_code("pb.", name[type(value)], value.text, value.case_sensitive)
    if isinstance(value, Matches):
        return _call_code("pb.", "matches", value.pattern, value.case_sensitive)
    if isinstance(value, Everything):
        return "pb.everything()"
    if isinstance(value, (FirstN, LastN)):
        name = "first_n" if isinstance(value, FirstN) else "last_n"
        offset = f", offset={value.offset!r}" if value.offset else ""
        return f"pb.{name}({value.n!r}{offset})"
    if isinstance(value, (AndSelector, OrSelector, SubSelector)):
        op = {AndSelector: "&", OrSelector: "|", SubSelector: "-"}[type(value)]
        left, right = operand(value.left), operand(value.right)
        return None if left is None or right is None else f"{left} {op} {right}"
    if isinstance(value, NotSelector):
        inner = operand(value.selector)
        return None if inner is None else f"~{inner}"
    if isinstance(value, ColumnLiteral):
        return f"pb.col({_str_code(value.exprs)})"
    if isinstance(value, Column):
        inner = _column_code(value.exprs)
        return None if inner is None else f"pb.col({inner})"
    if isinstance(value, ReferenceColumn):
        return f"pb.ref({_str_code(value.column_name)})"
    return None


# ─── Results ────────────────────────────────────────────────────────────────────


class StandardResult(MultiValidate):
    """
    The results of applying a standard to the tables of a source.

    A `StandardResult` is what [`Standard.apply()`](`pointblank.Standard.apply`) returns. It
    holds an interrogated [`Validate`](`pointblank.Validate`) object for each table that the
    standard was applied to, and answers the questions asked of a whole group of tables: did
    every table pass ([`passed`](`pointblank.StandardResult.passed`)), which ones failed
    ([`failing_tables()`](`pointblank.StandardResult.failing_tables`)), and which ones the
    standard didn't apply to
    ([`not_applicable_tables()`](`pointblank.StandardResult.not_applicable_tables`)).

    It's a kind of [`MultiValidate`](`pointblank.MultiValidate`) object, with a run for each
    table (in the order of the source), so all of its reports and roll-ups work too. Displaying
    the result shows every table's validation report on one page,
    [`get_health_score(by="tbl_name")`](`pointblank.MultiValidate.get_health_score`) and
    [`get_dimension_scores(by="tbl_name")`](`pointblank.MultiValidate.get_dimension_scores`)
    score each table, [`get_scorecard()`](`pointblank.MultiValidate.get_scorecard`) gives the
    dimension scores of each table, and
    [`get_dataframe()`](`pointblank.MultiValidate.get_dataframe`) gives all the results as one
    DataFrame. The validations can be saved with [`write_results()`](`pointblank.write_results`)
    to follow the tables over time.

    You don't normally create a `StandardResult` yourself.

    Attributes
    ----------
    standard
        The [`Standard`](`pointblank.Standard`) that was applied.
    tables
        A dictionary of the validation of each table, by the table's name (in the order of the
        source). `result.tables["orders"]` is the same as `result["orders"]`.
    passed
        Whether every table passed: `True` when every test unit of every applicable step passed
        in each table's validation (as with [`all_passed()`](`pointblank.MultiValidate.all_passed`))
        and every table could be read. Steps that don't apply to a table don't count.
    errors
        A dictionary of the tables that couldn't be read (such as a database view whose query
        fails), with the exception raised for each. These tables have no validation, and they
        count as failing.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Let's apply a standard for ID columns to three tables. Every column whose name ends with
    `"_id"` must be complete.

    ```{python}
    import pointblank as pb
    import polars as pl

    id_standard = pb.Standard(
        name="id-columns",
        steps=[pb.Step("col_vals_not_null", columns=pb.ends_with("_id"))],
    )

    result = id_standard.apply(
        {
            "orders": pl.DataFrame({"order_id": [1, 2], "customer_id": [5, None]}),
            "customers": pl.DataFrame({"customer_id": [5, 6], "name": ["Ann", "Bo"]}),
            "countries": pl.DataFrame({"code": ["FR", "JP"], "name": ["France", "Japan"]}),
        }
    )

    result
    ```

    Printing the result lists the tables and their status:

    ```{python}
    print(result)
    ```

    The `orders` table has a missing customer ID, and the `countries` table has no ID column, so
    the standard doesn't apply to it. The health score of each table shows how far each one is
    from meeting the standard:

    ```{python}
    result.get_health_score(by="tbl_name")
    ```

    A table with no applicable steps has no score, so `countries` isn't in the dictionary.
    """

    def __init__(
        self,
        *validations: Validate | PipelineResult,
        standard: Standard | None = None,
        errors: dict[str, Exception] | None = None,
        order: Literal["time", "given"] = "given",
    ):
        super().__init__(*validations, order=order)
        self.standard = standard
        self.errors: dict[str, Exception] = dict(errors or {})

    def _default_title(self, lang: str) -> str:
        # The reports are titled with the standard's name and version
        if self.standard is None:
            return super()._default_title(lang)
        return self.standard._label()

    def _overview_html(self, lang: str) -> str:
        # The band at the top of the report says whether every table passed
        return _estate_overview_html(
            runs=self._runs, errors=self.errors, passed=self.passed, lang=lang
        )

    @property
    def tables(self) -> dict[str, Validate]:
        """
        The validation of each table, by the table's name.

        The dictionary is in the order of the source, and it doesn't have the tables that
        couldn't be read (those are in `errors`). `result.tables["orders"]` is the same as
        `result["orders"]`.
        """
        return {_table_name(validation.tbl_name): validation for validation in self._runs}

    @property
    def passed(self) -> bool:
        """
        Whether every table passed.

        This is `True` when every test unit of every applicable step passed in every table's
        validation (the test of [`Validate.all_passed()`](`pointblank.Validate.all_passed`)), and
        every table could be read. Thresholds don't affect it. Steps that don't apply to a table
        don't count, so a table that the standard doesn't apply to at all passes.
        """
        return not self.errors and self.all_passed()

    def failing_tables(self) -> list[str]:
        """
        Get the names of the tables that didn't pass.

        A table fails when a test unit of one of its applicable steps failed, when a step
        couldn't be evaluated (as when a column named in a step is missing), or when the table
        couldn't be read at all (those tables are at the end of the list, and their errors are in
        `errors`). Thresholds don't affect it. To find the tables whose failures reached a
        threshold level, use the validations, e.g.,
        `[name for name, v in result.tables.items() if v.above_threshold(level="error")]`.

        Returns
        -------
        list[str]
            The names of the failing tables.

        Examples
        --------
        A standard that every table has a complete `id` column finds two failing tables:

        ```{python}
        import pointblank as pb
        import polars as pl

        id_standard = pb.Standard(name="ids", steps=[pb.Step("col_vals_not_null", columns="id")])

        result = id_standard.apply(
            {
                "orders": pl.DataFrame({"id": [1, 2]}),
                "returns": pl.DataFrame({"id": [None, 3]}),
                "refunds": pl.DataFrame({"refund": [1]}),
            }
        )

        result.failing_tables()
        ```

        The `returns` table has a missing ID, and the `refunds` table has no `id` column. Since
        the column is named with a string rather than a selector, the standard requires it, and
        the step can't be evaluated.
        """
        failing = [
            _table_name(validation.tbl_name)
            for validation in self._runs
            if not validation.all_passed()
        ]
        return failing + [name for name in self.errors if name not in failing]

    def not_applicable_tables(self) -> list[str]:
        """
        Get the names of the tables that none of the standard's steps apply to.

        A step doesn't apply to a table when its column selector matches none of the table's
        columns (see the *Steps That Don't Apply* section of [`Standard`](`pointblank.Standard`)).
        A table is listed here when that's true of every one of its steps, so the standard
        checked nothing in it. Such a table passes, so it's useful to look at these tables to be
        sure that the selectors of the standard (and its `applies_to=`) are what was intended.

        Returns
        -------
        list[str]
            The names of the tables that the standard didn't apply to.

        Examples
        --------
        A standard for date columns doesn't apply to a table without one:

        ```{python}
        import pointblank as pb
        import polars as pl
        import datetime

        date_standard = pb.Standard(
            name="dates",
            steps=[pb.Step("col_vals_not_null", columns=pb.ends_with("_date"))],
        )

        result = date_standard.apply(
            {
                "orders": pl.DataFrame({"order_date": [datetime.date(2026, 11, 2)]}),
                "regions": pl.DataFrame({"region": ["EU"]}),
            }
        )

        result.not_applicable_tables()
        ```

        The `regions` table has no column ending with `"_date"`, so the standard checked nothing
        in it.
        """
        return [
            _table_name(validation.tbl_name)
            for validation in self._runs
            if _run_not_applicable(validation)
        ]

    @overload
    def __getitem__(self, index: int) -> Validate: ...

    @overload
    def __getitem__(self, index: slice) -> list[Validate]: ...

    @overload
    def __getitem__(self, index: str) -> Validate: ...

    def __getitem__(self, index: int | slice | str) -> Validate | list[Validate]:
        if isinstance(index, str):
            tables = self.tables
            if index not in tables:
                detail = (
                    f" (it couldn't be read: {self.errors[index]})" if index in self.errors else ""
                )
                raise KeyError(
                    f"There's no validation of a table named {index!r}{detail}. The tables are: "
                    f"{', '.join(repr(name) for name in tables) or 'none'}."
                )
            return tables[index]
        return super().__getitem__(index)

    def __repr__(self) -> str:
        n = len(self._runs) + len(self.errors)
        if self.standard is not None:
            title = f"StandardResult: {self.standard._label().removeprefix('Standard: ')}"
        else:
            title = "StandardResult"
        lines = [f"{title} ({n} table{'' if n == 1 else 's'})"]

        names = [_table_name(validation.tbl_name) for validation in self._runs] + list(self.errors)
        width = max((len(name) for name in names), default=0)
        for validation in self._runs:
            name = _table_name(validation.tbl_name)
            if _run_not_applicable(validation):
                status = "not applicable"
            else:
                n_steps = sum(
                    1 for step in validation.validation_info if step.active or step.eval_error
                )
                status = f"{n_steps} step{'' if n_steps == 1 else 's'}  {_run_status(validation)}"
            lines.append(f"  {name.ljust(width)}  {status}")
        for name, error in self.errors.items():
            lines.append(
                f"  {name.ljust(width)}  couldn't be read ({type(error).__name__}: {error})"
            )
        if self.standard is not None:
            n_passed = sum(1 for validation in self._runs if validation.all_passed())
            lines.append(
                f"All passed: {'yes' if self.passed else 'no'} ({n_passed} of {n} tables passed)"
            )
        return "\n".join(lines)


def _table_name(value: Any) -> str:
    return "" if value is None else str(value)


# ─── Registry ───────────────────────────────────────────────────────────────────

# The files of a registry's directory that are read as standards
_STANDARD_FILE_SUFFIXES = (".yaml", ".yml")


class StandardsRegistry:
    """
    A directory of standards, kept as YAML files.

    A `StandardsRegistry` reads every standard in a directory (the `.yaml` and `.yml` files
    written by [`Standard.to_yaml()`](`pointblank.Standard.to_yaml`), or written by hand) and
    applies them all to a source at once. Keeping an organization's standards in one directory
    under version control makes them the shared, reviewed definition of what its tables should
    look like, and a scheduled job can apply the whole registry with
    [`apply_all()`](`pointblank.StandardsRegistry.apply_all`) (or with
    `pb standard apply <directory> --source <source>` on the command line).

    The files of subdirectories are read too, so standards can be grouped by domain or team.
    Files and directories whose names start with a dot are skipped. Each file holds one
    standard, and the names of the standards must be unique within the registry. A file that
    holds another kind of YAML (such as a contract, a validation or a Hydra config), with neither
    a top-level `standard` key nor a standard's `name`, is skipped with a warning.

    Parameters
    ----------
    path
        The directory of the standards.
    allow_python
        Whether to run Python code in the standards that isn't in the subset that's read
        without running it (see [`Standard.from_yaml()`](`pointblank.Standard.from_yaml`)).
        Only allow it for standards you trust. The default is `False`.

    Returns
    -------
    StandardsRegistry
        A registry of the standards of the directory, read when it's created.

    Raises
    ------
    FileNotFoundError
        If the directory doesn't exist.
    NotADirectoryError
        If `path=` isn't a directory.
    ValueError
        If a file can't be read as a standard (the message names the file), or two files have
        standards of the same name.

    Warns
    -----
    UserWarning
        If a file holds another kind of YAML, or the directory has no standards.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Let's write two standards to a directory: one for email columns and one for the uniqueness
    of the dimension tables.

    ```{python}
    import pointblank as pb
    import polars as pl
    import tempfile
    from pathlib import Path

    standards_dir = Path(tempfile.mkdtemp())

    pb.Standard(
        name="email-fields",
        steps=[pb.Step("col_vals_regex", columns=pb.matches("email"), pattern="^[^@]+@[^@]+$")],
    ).to_yaml(standards_dir / "email-fields.yaml")

    pb.Standard(
        name="dimension-keys",
        steps=[pb.Step("rows_distinct")],
        applies_to=pb.tbl_starts_with("dim_"),
    ).to_yaml(standards_dir / "dimensions" / "dimension-keys.yaml")

    registry = pb.StandardsRegistry(standards_dir)

    registry
    ```

    The standard in the subdirectory was read too. Applying the registry to a source applies
    each standard to the tables it selects:

    ```{python}
    tables = {
        "dim_customers": pl.DataFrame({"id": [1, 1], "email": ["a@x.com", "a@x.com"]}),
        "orders": pl.DataFrame({"id": [7], "contact_email": ["not-an-address"]}),
    }

    results = registry.apply_all(tables)

    {name: result.failing_tables() for name, result in results.items()}
    ```

    The duplicate row fails `dim_customers` against the dimension standard, and the malformed
    address fails `orders` against the email standard.
    """

    def __init__(self, path: str | Path, allow_python: bool = False):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"The directory of standards {str(path)!r} doesn't exist.")
        if not self.path.is_dir():
            raise NotADirectoryError(
                f"{str(path)!r} isn't a directory. A registry reads a directory of standards; to "
                "read one standard, use `Standard.from_yaml()`."
            )

        self._standards: dict[str, Standard] = {}
        self._files: dict[str, Path] = {}
        for file in _standard_files(self.path):
            if _holds_other_yaml(file):
                warnings.warn(
                    f"The file {str(file)!r} was skipped: it doesn't hold a standard (it has "
                    "neither a top-level 'standard' key nor a standard's 'name').",
                    stacklevel=2,
                )
                continue
            try:
                standard = Standard.from_yaml(file, allow_python=allow_python)
            except Exception as e:
                raise ValueError(f"The standard in {str(file)!r} couldn't be read: {e}") from e
            if standard.name in self._standards:
                raise ValueError(
                    f"Two standards are named {standard.name!r}: in "
                    f"{str(self._files[standard.name])!r} and in {str(file)!r}. The names of "
                    "the standards of a registry must be unique."
                )
            self._standards[standard.name] = standard
            self._files[standard.name] = file

        if not self._standards:
            warnings.warn(
                f"The directory {str(path)!r} has no standards "
                f"({', '.join(_STANDARD_FILE_SUFFIXES)} files).",
                stacklevel=2,
            )

    @property
    def standards(self) -> dict[str, Standard]:
        """The standards of the registry, by name (in the order of their files)."""
        return dict(self._standards)

    def list_standards(self) -> list[str]:
        """
        Get the names of the standards in the registry.

        Returns
        -------
        list[str]
            The names of the standards, in the order of their files (sorted by path, with the
            files of a directory before those of its subdirectories).

        Examples
        --------
        Here's a registry of two standards, written with
        [`Standard.to_yaml()`](`pointblank.Standard.to_yaml`):

        ```{python}
        import pointblank as pb
        import tempfile
        from pathlib import Path

        standards_dir = Path(tempfile.mkdtemp())

        pb.Standard(name="baseline", steps=[pb.Step("rows_distinct")]).to_yaml(
            standards_dir / "baseline.yaml"
        )
        pb.Standard(
            name="id-columns", steps=[pb.Step("col_vals_not_null", columns=pb.ends_with("_id"))]
        ).to_yaml(standards_dir / "id-columns.yaml")

        pb.StandardsRegistry(standards_dir).list_standards()
        ```

        A standard is then available by name, as with `registry["baseline"]`.
        """
        return list(self._standards)

    def find_tables(self, source: Any) -> dict[str, list[str]]:
        """
        List the tables of a source that each standard of the registry applies to.

        This is [`Standard.find_tables()`](`pointblank.Standard.find_tables`) for every
        standard of the registry: it finds the tables of a source and selects those that each
        standard would validate, without reading or validating any of them.

        Parameters
        ----------
        source
            The tables: a dictionary of names to tables, an Ibis connection or a connection
            string, a directory, a glob pattern, or a list of files (see the *Sources of Tables*
            section of [`Standard`](`pointblank.Standard`)).

        Returns
        -------
        dict[str, list[str]]
            The names of the selected tables, by the name of each standard.

        Examples
        --------
        A registry with a standard for the staging tables and one for every table:

        ```{python}
        import pointblank as pb
        import polars as pl
        import tempfile
        from pathlib import Path

        standards_dir = Path(tempfile.mkdtemp())

        pb.Standard(
            name="staging", steps=[pb.Step("rows_distinct")], applies_to=pb.tbl_starts_with("stg_")
        ).to_yaml(standards_dir / "staging.yaml")
        pb.Standard(name="baseline", steps=[pb.Step("rows_complete")]).to_yaml(
            standards_dir / "baseline.yaml"
        )

        tables = {"stg_orders": pl.DataFrame({"id": [1]}), "orders": pl.DataFrame({"id": [1]})}

        pb.StandardsRegistry(standards_dir).find_tables(tables)
        ```

        Both tables get the baseline standard, and only `stg_orders` gets the staging standard.
        """
        source = _connect_once(source)
        return {name: standard.find_tables(source) for name, standard in self._standards.items()}

    def apply_all(self, source: Any) -> dict[str, StandardResult]:
        """
        Apply every standard of the registry to the tables of a source.

        Each standard is applied with [`Standard.apply()`](`pointblank.Standard.apply`), so it
        validates the tables of the source that its `applies_to=` selector chooses, each table
        separately. A connection string is connected to once, for all the standards.

        Parameters
        ----------
        source
            The tables: a dictionary of names to tables, an Ibis connection or a connection
            string, a directory, a glob pattern, or a list of files (see the *Sources of Tables*
            section of [`Standard`](`pointblank.Standard`)).

        Returns
        -------
        dict[str, StandardResult]
            The [`StandardResult`](`pointblank.StandardResult`) of each standard, by the
            standard's name (in the order of
            [`list_standards()`](`pointblank.StandardsRegistry.list_standards`)).

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Let's make a registry with a standard for amount columns and one for ID columns, and
        apply both to three tables.

        ```{python}
        import pointblank as pb
        import polars as pl
        import tempfile
        from pathlib import Path

        standards_dir = Path(tempfile.mkdtemp())

        pb.Standard(
            name="amounts",
            steps=[pb.Step("col_vals_ge", columns=pb.ends_with("_amount"), value=0)],
        ).to_yaml(standards_dir / "amounts.yaml")
        pb.Standard(
            name="ids",
            steps=[pb.Step("col_vals_not_null", columns=pb.ends_with("_id"))],
        ).to_yaml(standards_dir / "ids.yaml")

        tables = {
            "orders": pl.DataFrame({"order_id": [1, 2], "order_amount": [20.0, -5.0]}),
            "refunds": pl.DataFrame({"refund_id": [1, None], "refund_amount": [3.0, 4.0]}),
            "regions": pl.DataFrame({"region": ["EU", "US"]}),
        }

        results = pb.StandardsRegistry(standards_dir).apply_all(tables)

        results["amounts"]
        ```

        Each standard has its own result, with its own report. The verdicts of all the
        standards can be gathered in code:

        ```{python}
        {name: result.failing_tables() for name, result in results.items()}
        ```

        The negative amount fails `orders` against the amounts standard, and the missing ID
        fails `refunds` against the ID standard. The `regions` table has neither kind of
        column, so neither standard applies to it.
        """
        source = _connect_once(source)
        return {name: standard.apply(source) for name, standard in self._standards.items()}

    def __getitem__(self, name: str) -> Standard:
        if name not in self._standards:
            raise KeyError(
                f"The registry has no standard named {name!r}. Its standards are: "
                f"{', '.join(repr(n) for n in self._standards) or 'none'}."
            )
        return self._standards[name]

    def __contains__(self, name: object) -> bool:
        return name in self._standards

    def __iter__(self) -> Iterator[Standard]:
        return iter(list(self._standards.values()))

    def __len__(self) -> int:
        return len(self._standards)

    def __repr__(self) -> str:
        n = len(self._standards)
        lines = [f"StandardsRegistry: {self.path} ({n} standard{'' if n == 1 else 's'})"]
        width = max((len(name) for name in self._standards), default=0)
        for name, standard in self._standards.items():
            file = self._files[name].relative_to(self.path)
            details = [f"v{standard.version}"] if standard.version else []
            details.append(f"{len(standard.steps)} step{'' if len(standard.steps) == 1 else 's'}")
            details.append(
                f"applies to {standard.applies_to!r}"
                if standard.applies_to is not None
                else "applies to every table"
            )
            lines.append(f"  {name.ljust(width)}  {', '.join(details)}  [{file}]")
        return "\n".join(lines)


def _standard_files(directory: Path) -> list[Path]:
    # The standard files of a directory and its subdirectories (without hidden ones), with the
    # files of a directory before those of its subdirectories
    files = []
    for path in sorted(directory.rglob("*")):
        parts = path.relative_to(directory).parts
        if any(part.startswith(".") for part in parts):
            continue
        if path.is_file() and path.suffix.lower() in _STANDARD_FILE_SUFFIXES:
            files.append(path)
    return sorted(files, key=lambda path: (len(path.relative_to(directory).parts), path))


def _holds_other_yaml(file: Path) -> bool:
    # Whether a file holds another kind of YAML (such as a contract, a validation or a Hydra
    # config): a mapping with neither a top-level `standard` key nor a standard's `name` (a file
    # that can't be parsed is left for `Standard.from_yaml()` to report)
    import yaml

    try:
        with open(file, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except Exception:
        return False
    return isinstance(data, dict) and "standard" not in data and "name" not in data


def _connect_once(source: Any) -> Any:
    # A connection string is connected to once, for all the standards of a registry
    if isinstance(source, str) and "://" in source and not Path(source).exists():
        return _connect(source)
    return source
