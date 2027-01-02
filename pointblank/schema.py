from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import narwhals as nw

from pointblank._utils import _get_tbl_type, _is_lazy_frame, _is_lib_present, _is_narwhals_table

if TYPE_CHECKING:
    from typing import Any

    from pointblank.field import Field

__all__ = ["Schema", "generate_dataset", "schema_from_tbl", "_check_schema_match"]


def _read_tbl(tbl: Any) -> Any:
    """Read a table given as a path, a GitHub URL or a connection string, as `Validate` does."""
    # Imported here since `pointblank.validate` imports this module
    from pointblank.validate import _check_data_was_read, _process_data

    tbl = _process_data(tbl)
    _check_data_was_read(tbl, param="tbl")
    return tbl


@dataclass
class Schema:
    """Definition of a schema object.

    The schema object defines the structure of a table. Once it is defined, the object can be used
    in a validation workflow, using `Validate` and its methods, to ensure that the structure of a
    table matches the expected schema. The validation method that works with the schema object is
    called [`col_schema_match()`](`pointblank.Validate.col_schema_match`).

    A schema for a table can be constructed with the `Schema` class in a number of ways:

    1. providing a list of column names to `columns=` (to check only the column names)
    2. using a list of one- or two-element tuples in `columns=` (to check both column names and
    optionally dtypes, should be in the form of `[(column_name, dtype), ...]`)
    3. providing a dictionary to `columns=`, where the keys are column names and the values are
    dtypes
    4. providing individual column arguments in the form of keyword arguments (constructed as
    `column_name=dtype`)

    The schema object can also be constructed by providing a DataFrame or Ibis table object (using
    the `tbl=` parameter) and the schema will be collected from either type of object. The schema
    object can be printed to display the column names and dtypes. Note that if `tbl=` is provided
    then there shouldn't be any other inputs provided through either `columns=` or `**kwargs`.

    Parameters
    ----------
    columns
        A list of strings (representing column names), a list of tuples (for column names and column
        dtypes), or a dictionary containing column and dtype information. If any of these inputs are
        provided here, it will take precedence over any column arguments provided via `**kwargs`.
    tbl
        A DataFrame (Polars or Pandas), a PyArrow table, or an Ibis table object from which the
        schema will be collected. This can also be the path of a CSV or Parquet file, a GitHub URL
        of one, or a database connection string. Read the *Supported Input Table Types* section for
        details on the supported table types.
    **kwargs
        Individual column arguments that are in the form of `column=dtype` or
        `column=[dtype1, dtype2, ...]`. These will be ignored if the `columns=` parameter is not
        `None`.

    Returns
    -------
    Schema
        A schema object.

    Supported Input Table Types
    ---------------------------
    The `tbl=` parameter, if used, can be given any of the following table types:

    - Polars DataFrame (`"polars"`)
    - Pandas DataFrame (`"pandas"`)
    - PyArrow table (`"pyarrow"`)
    - PySpark table (`"pyspark"`)
    - DuckDB table (`"duckdb"`)*
    - MySQL table (`"mysql"`)*
    - PostgreSQL table (`"postgresql"`)*
    - SQLite table (`"sqlite"`)*
    - Microsoft SQL Server table (`"mssql"`)*
    - Snowflake table (`"snowflake"`)*
    - Databricks table (`"databricks"`)*
    - BigQuery table (`"bigquery"`)*
    - Parquet table (`"parquet"`)*
    - CSV files (string path or `pathlib.Path` object with `.csv` extension)
    - Parquet files (string path, `pathlib.Path` object, glob pattern, directory with `.parquet`
    extension, or partitioned dataset)
    - GitHub URLs of CSV or Parquet files
    - Database connection strings (e.g., `"duckdb:///path/to/file.ddb::table_name"`)

    Files are read in the same way as in [`Validate`](`pointblank.Validate`), so a file's dtypes
    are those of the DataFrame it's read into (Polars if available, otherwise Pandas).

    The table types marked with an asterisk need to be prepared as Ibis tables (with type of
    `ibis.expr.types.relations.Table`). Furthermore, using `Schema(tbl=)` with these types of tables
    requires the Ibis library (`v9.5.0` or above) to be installed. If the input table is a Polars or
    Pandas DataFrame or a PyArrow table, the availability of Ibis is not needed.

    An Ibis table's dtypes have Ibis's names (e.g., `"string"`, `"int64"`, `"array<string>"`)
    whichever backend holds the table, so a schema for an Ibis table on one backend (e.g., DuckDB)
    also works with the same table on another (e.g., PySpark). Polars, Pandas and PySpark
    DataFrames have their own dtype names (e.g., `"String"`, `"Int64"`, `"List(String)"`). Ibis
    still gives a few dtypes differently on different backends, such as a timestamp column's
    precision (`"timestamp(6)"` on DuckDB but `"timestamp"` on PySpark); with
    `full_match_dtypes=False` in [`col_schema_match()`](`pointblank.Validate.col_schema_match`), a
    dtype of `"timestamp"` matches both.

    A PyArrow table's dtypes have the same names as in Polars (e.g., `"Int64"` and `"String"`
    rather than PyArrow's own `"int64"` and `"string"`), so a schema for a PyArrow table also works
    with the same data in a Polars DataFrame. PyArrow names that differ only in case (like
    `"int64"` and `"string"`) still match with `case_sensitive_dtypes=False` in
    [`col_schema_match()`](`pointblank.Validate.col_schema_match`).

    Additional Notes on Schema Construction
    ---------------------------------------
    While there is flexibility in how a schema can be constructed, there is the potential for some
    confusion. So let's go through each of the methods of constructing a schema in more detail and
    single out some important points.

    When providing a list of column names to `columns=`, a
    [`col_schema_match()`](`pointblank.Validate.col_schema_match`) validation step will only check
    the column names. Any arguments pertaining to dtypes will be ignored.

    When using a list of tuples in `columns=`, the tuples could contain the column name and dtype
    or just the column name. This construction allows for more flexibility in constructing the
    schema as some columns will be checked for dtypes and others will not. This method is the only
    way to have mixed checks of column names and dtypes in
    [`col_schema_match()`](`pointblank.Validate.col_schema_match`).

    When providing a dictionary to `columns=`, the keys are the column names and the values are the
    dtypes. This method of input is useful in those cases where you might already have a dictionary
    of column names and dtypes that you want to use as the schema.

    If using individual column arguments in the form of keyword arguments, the column names are the
    keyword arguments and the dtypes are the values. This method emphasizes readability and is
    perhaps more convenient when manually constructing a schema with a small number of columns.

    Finally, multiple dtypes can be provided for a single column by providing a list or tuple of
    dtypes in place of a scalar string value. Having multiple dtypes for a column allows for the
    dtype check via [`col_schema_match()`](`pointblank.Validate.col_schema_match`) to make multiple
    attempts at matching the column dtype. Should any of the dtypes match the column dtype, that
    part of the schema check will pass. Here are some examples of how you could provide single and
    multiple dtypes for a column:

    ```python
    # list of tuples
    schema_1 = pb.Schema(columns=[("name", "String"), ("age", ["Float64", "Int64"])])

    # dictionary
    schema_2 = pb.Schema(columns={"name": "String", "age": ["Float64", "Int64"]})

    # keyword arguments
    schema_3 = pb.Schema(name="String", age=["Float64", "Int64"])
    ```

    All of the above examples will construct the same schema object.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False, preview_incl_header=False)
    ```
    A schema can be constructed via the `Schema` class in multiple ways. Let's use the following
    Polars DataFrame as a basis for constructing a schema:

    ```{python}
    import pointblank as pb
    import polars as pl

    df = pl.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "age": [25, 30, 35],
        "height": [5.6, 6.0, 5.8]
    })
    ```

    You could provide `Schema(columns=)` a list of tuples containing column names and data types:

    ```{python}
    schema = pb.Schema(columns=[("name", "String"), ("age", "Int64"), ("height", "Float64")])
    ```

    Alternatively, a dictionary containing column names and dtypes also works:

    ```{python}
    schema = pb.Schema(columns={"name": "String", "age": "Int64", "height": "Float64"})
    ```

    Another input method involves using individual column arguments in the form of keyword
    arguments:

    ```{python}
    schema = pb.Schema(name="String", age="Int64", height="Float64")
    ```

    Finally, could also provide a DataFrame (Polars and Pandas) or an Ibis table object to `tbl=`
    and the schema will be collected:

    ```python
    schema = pb.Schema(tbl=df)
    ```

    Whichever method you choose, you can verify the schema inputs by printing the `schema` object:

    ```{python}
    print(schema)
    ```

    The `Schema` object can be used to validate the structure of a table against the schema. The
    relevant `Validate` method for this is
    [`col_schema_match()`](`pointblank.Validate.col_schema_match`). In a validation workflow, you'll
    have a target table (defined at the beginning of the workflow) and you might want to ensure that
    your expectations of the table structure are met. The
    [`col_schema_match()`](`pointblank.Validate.col_schema_match`) method works with a `Schema`
    object to validate the structure of the table. Here's an example of how you could use
    [`col_schema_match()`](`pointblank.Validate.col_schema_match`) in a validation workflow:

    ```{python}
    # Define the schema
    schema = pb.Schema(name="String", age="Int64", height="Float64")

    # Define a validation that checks the schema against the table (`df`)
    validation = (
        pb.Validate(data=df)
        .col_schema_match(schema=schema)
        .interrogate()
    )

    # Display the validation results
    validation
    ```

    The [`col_schema_match()`](`pointblank.Validate.col_schema_match`) validation method will
    validate the structure of the table against the schema during interrogation. If the structure of
    the table does not match the schema, the single test unit will fail. In this case, the defined
    schema matched the structure of the table, so the validation passed.

    We can also choose to check only the column names of the target table. This can be done by
    providing a simplified `Schema` object, which is given a list of column names:

    ```{python}
    schema = pb.Schema(columns=["name", "age", "height"])

    validation = (
        pb.Validate(data=df)
        .col_schema_match(schema=schema)
        .interrogate()
    )

    validation
    ```

    In this case, the schema only checks the column names of the table against the schema during
    interrogation. If the column names of the table do not match the schema, the single test unit
    will fail. In this case, the defined schema matched the column names of the table, so the
    validation passed.

    If you wanted to check column names and dtypes only for a subset of columns (and just the column
    names for the rest), you could use a list of mixed one- or two-item tuples in `columns=`:

    ```{python}
    schema = pb.Schema(columns=[("name", "String"), ("age", ), ("height", )])

    validation = (
        pb.Validate(data=df)
        .col_schema_match(schema=schema)
        .interrogate()
    )

    validation
    ```

    Not specifying a dtype for a column (as is the case for the `age` and `height` columns in the
    above example) will only check the column name.

    There may also be the case where you want to check the column names and specify multiple dtypes
    for a column to have several attempts at matching the dtype. This can be done by providing a
    list of dtypes where there would normally be a single dtype:

    ```{python}
    schema = pb.Schema(
      columns=[("name", "String"), ("age", ["Float64", "Int64"]), ("height", "Float64")]
    )

    validation = (
        pb.Validate(data=df)
        .col_schema_match(schema=schema)
        .interrogate()
    )

    validation
    ```

    For the `age` column, the schema will check for both `Float64` and `Int64` dtypes. If either of
    these dtypes is found in the column, the portion of the schema check will succeed.

    See Also
    --------
    Validate.col_schema_match : The validation step that checks a table against a `Schema`.
    """

    columns: list[tuple[str, ...]] | None = None
    tbl: Any | None = None

    def __init__(
        self,
        columns: (
            str
            | list[str]
            | list[tuple[str, str]]
            | list[tuple[str]]
            | list[tuple[str] | tuple[str, Any]]
            | dict[str, str]
            | None
        ) = None,
        tbl: Any | None = None,
        **kwargs,
    ) -> None:
        if tbl is None and columns is None and not kwargs:
            raise ValueError(
                "Either `columns`, `tbl`, or individual column arguments must be provided."
            )

        if tbl is not None and (columns is not None or kwargs):
            raise ValueError(
                "Only one of `columns`, `tbl`, or individual column arguments can be provided."
            )

        if tbl is not None:
            tbl = _read_tbl(tbl)

        self.tbl = tbl
        if columns is not None or kwargs:
            self.columns = _process_columns(columns=columns, **kwargs)
        else:
            self.columns = None

        self.__post_init__()

    def __post_init__(self) -> None:
        if self.columns is not None:
            self._validate_schema_inputs()
        if self.tbl is not None:
            self._collect_schema_from_table()

        # Get the table type and store as an attribute (only if a table is provided)
        if self.tbl is not None:
            self.tbl_type = _get_tbl_type(self.tbl)

    @classmethod
    def from_table(
        cls,
        tbl: Any,
        *,
        infer_constraints: bool = True,
        categorical_threshold: int | float = 20,
        detect_presets: bool = True,
        sample_size: int | None = None,
    ) -> "Schema":
        """
        Create a Schema from an existing table with inferred Field constraints.

        Unlike `Schema(tbl=df)` which only captures column names and dtypes, this method
        inspects the actual values in the table to infer rich constraints suitable for
        synthetic data generation via `schema.generate()`.

        Integer and float columns keep their dtypes (e.g., `Int32`).

        A numeric latitude or longitude column (matched by its name and the bounds of its values)
        gets the `"latitude"` or `"longitude"` preset of `float_field()`, so its coordinates stay
        numbers. A geometry column (a GeoPandas or Ibis geometry column, or a column of shapely
        geometries or of WKB bytes) gets a `geo_field()` of WKB with its geometry types and the
        number of vertices of its lines and polygons, and, for geometries in longitude and
        latitude, a bounding box around them and their typical size. Reading a geometry column
        needs shapely; without it, and for WKT text, the column is inferred as usual.

        Parameters
        ----------
        tbl
            A Polars DataFrame or LazyFrame, Pandas DataFrame, PyArrow table, PySpark DataFrame, or
            Ibis table (DuckDB, SQLite, etc.). This can also be the path of a CSV or Parquet file, a
            GitHub URL of one, or a database connection string, as in `Schema(tbl=...)`.
        infer_constraints
            When `True` (default), inspect values to infer min/max, uniqueness, null rates, etc.
            When `False`, behave like `Schema(tbl=df)` (dtype only).
        categorical_threshold
            If a column has <= this many unique values (int) or this fraction of total rows (float
            between 0 and 1), treat it as categorical and populate `allowed=`. Default is `20`.
        detect_presets
            Attempt to match string columns to known generation presets (e.g., email, url,
            phone_number) based on column name heuristics and value validation. Default is `True`.
            A column whose name matches a place or organization preset (`state`, `city`, `country`,
            `company`, etc.) but holds a small set of repeated values is treated as categorical
            instead, keeping its values in `allowed=`.
        sample_size
            If set, sample this many rows before analysis (useful for very large tables).
            `None` means use all rows. Polars and Pandas tables are sampled at random; other tables
            use their first `sample_size` rows.

        Returns
        -------
        Schema
            A Schema populated with Field objects containing inferred constraints, ready for use
            with `schema.generate()` or `generate_dataset()`.

        Examples
        --------
        ```python
        import pointblank as pb
        import polars as pl

        df = pl.DataFrame({
            "user_id": [1, 2, 3, 4, 5],
            "email": ["a@b.com", "c@d.com", "e@f.com", "g@h.com", "i@j.com"],
            "age": [25, 30, 35, 40, 45],
            "status": ["active", "active", "pending", "inactive", "active"],
        })

        schema = pb.Schema.from_table(df)

        # Generate synthetic data matching the original's characteristics
        synthetic = schema.generate(n=100, seed=23)
        ```
        """
        tbl = _read_tbl(tbl)

        if not infer_constraints:
            return cls(tbl=tbl)

        from pointblank.generate.inference import infer_fields_from_table

        field_tuples = infer_fields_from_table(
            tbl,
            categorical_threshold=categorical_threshold,
            detect_presets=detect_presets,
            sample_size=sample_size,
        )

        # Build Schema with Field objects as column values
        instance = cls.__new__(cls)
        instance.tbl = None
        instance.columns = cast("Any", [(name, field_obj) for name, field_obj in field_tuples])
        return instance

    def _validate_schema_inputs(self) -> None:
        if not isinstance(self.columns, list):
            raise ValueError("`columns` must be a list.")

        if not all(isinstance(col, tuple) for col in self.columns):
            raise ValueError("All elements of `columns` must be tuples.")

    def _collect_schema_from_table(self) -> None:
        # Determine if this table can be converted to a Narwhals DataFrame
        table_type = _get_tbl_type(self.tbl)

        # Collect column names and dtypes from the DataFrame and store as a list of tuples; an Ibis
        # table gets Ibis's dtype names on every backend (including PySpark and Polars, which
        # would otherwise take the branches for their own DataFrames), so the same schema works
        # whichever backend holds the table
        if "ibis.expr.types.relations.Table" in str(type(self.tbl)):
            schema_dict = dict(cast("Any", self.tbl).schema().items())
            schema_dict = {k: str(v) for k, v in schema_dict.items()}
            self.columns = list(schema_dict.items())

        elif _is_narwhals_table(self.tbl):
            if _is_lazy_frame(data=self.tbl):
                schema_dict = dict(cast("Any", self.tbl).collect_schema())
            else:
                schema_dict = dict(cast("Any", self.tbl).schema.items())
            schema_dict = {k: str(v) for k, v in schema_dict.items()}
            self.columns = list(schema_dict.items())

        elif table_type == "pandas":
            schema_dict = dict(cast("Any", self.tbl).dtypes)
            schema_dict = {k: str(v) for k, v in schema_dict.items()}
            self.columns = list(schema_dict.items())

        elif table_type == "polars":
            if _is_lazy_frame(data=self.tbl):
                schema_dict = dict(cast("Any", self.tbl).collect_schema())
            else:
                schema_dict = dict(cast("Any", self.tbl).schema.items())
            schema_dict = {k: str(v) for k, v in schema_dict.items()}
            self.columns = list(schema_dict.items())

        elif table_type == "pyarrow":
            # A PyArrow table gets Narwhals's dtype names (the same as for a Polars DataFrame)
            schema_dict = dict(nw.from_native(cast("Any", self.tbl)).schema.items())
            schema_dict = {k: str(v) for k, v in schema_dict.items()}
            self.columns = list(schema_dict.items())

        else:
            # Any other table that Narwhals reads (e.g., a PySpark DataFrame or a DuckDB relation,
            # which are lazy) gets Narwhals's dtype names; `_get_tbl_type()` has already raised for
            # one that it can't read
            nw_df = nw.from_native(cast("Any", self.tbl))
            if _is_lazy_frame(data=nw_df):
                schema_dict = dict(nw_df.collect_schema())
            else:
                schema_dict = dict(nw_df.schema.items())
            schema_dict = {k: str(v) for k, v in schema_dict.items()}
            self.columns = list(schema_dict.items())

        # Geometry columns get the same short dtype names on every backend (e.g.,
        # `geometry[EPSG:4326]`, rather than an extension type with the whole CRS in it)
        from pointblank._geo import geometry_dtype_names

        geometry = geometry_dtype_names(self.tbl)
        if geometry:
            self.columns = [(name, geometry.get(name, dtype)) for name, dtype in self.columns]

    def get_tbl_type(self) -> str:
        """
        Get the type of table from which the schema was collected.

        Returns
        -------
        str
            The type of table.
        """
        return self.tbl_type

    def get_column_list(self) -> list[str]:
        """
        Return a list of column names from the schema.

        Returns
        -------
        list[str]
            A list of column names.
        """
        if self.columns is None:
            return []
        return [col[0] for col in self.columns]

    def get_dtype_list(self) -> list[str]:
        """
        Return a list of data types from the schema.

        Returns
        -------
        list[str]
            A list of data types.
        """
        if self.columns is None:
            return []
        return [col[1] for col in self.columns]

    def get_schema_coerced(self, to: str | None = None) -> Schema:
        # If a table isn't provided, we cannot use this method
        if self.tbl is None:
            raise ValueError(
                "A table object must be provided to use the `get_schema_coerced()` method."
            )

        # Pandas coercions
        if self.tbl_type == "pandas":
            if to == "polars":
                # Check if Polars is available
                if not _is_lib_present("polars"):
                    raise ImportError(
                        "Performing Pandas -> Polars schema conversion requires the Polars library."
                    )

                import polars as pl

                # Convert the DataFrame to a Polars DataFrame
                new_schema = copy.deepcopy(Schema(tbl=pl.from_pandas(self.tbl)))
                return new_schema

        if self.tbl_type == "polars":
            if to == "pandas":
                # Check if Pandas is available
                if not _is_lib_present("pandas"):
                    raise ImportError(
                        "Performing Polars -> Pandas schema conversion requires the Pandas library."
                    )

                # Check if Arrow is available
                if not _is_lib_present("pyarrow"):
                    raise ImportError(
                        "Performing Polars -> Pandas schema conversion requires the pyarrow library."
                    )

                # Convert the DataFrame to a Pandas DataFrame
                new_schema = copy.deepcopy(Schema(tbl=(self.tbl.to_pandas())))
                return new_schema

        raise ValueError(
            f"Cannot coerce schema from '{self.tbl_type}' to '{to}'. "
            "Supported conversions: pandas->polars, polars->pandas."
        )

    def __str__(self) -> str:
        formatted_columns = []
        if self.columns is None:
            return "Pointblank Schema (empty)"
        for col in self.columns:
            if len(col) == 1:  # Only column name provided (no data type)
                formatted_columns.append(f"  {col[0]}: <ANY>")
            else:  # Both column name and data type provided
                formatted_columns.append(f"  {col[0]}: {col[1]}")

        return "Pointblank Schema\n" + "\n".join(formatted_columns)

    def __repr__(self) -> str:
        return f"Schema(columns={self.columns})"

    def generate(
        self,
        n: int = 100,
        seed: int | None = None,
        output: Literal["polars", "pandas", "dict"] = "polars",
        country: str | list[str] | dict[str, float] = "US",
        shuffle: bool = True,
        weighted: bool = True,
    ) -> Any:
        """
        Generate synthetic test data conforming to this schema.

        This method generates random data that matches the schema's column definitions. When the
        schema is defined using `Field` objects with constraints (e.g., `min_val`, `max_val`,
        `pattern`, `preset`), the generated data will respect those constraints.

        Parameters
        ----------
        n
            Number of rows to generate. Default is `100`.
        seed
            Random seed for reproducibility. If provided, the same seed will produce the same data
            (in any Python session). Each column draws from its own random sequence, derived from
            the seed and the column name, so two columns with the same field get different values
            and have their missing values in different rows. Default is `None`
            (non-deterministic).
        output
            Output format for the generated data. Options are: (1) `"polars"` (default) returns a
            Polars DataFrame, (2) `"pandas"` returns a Pandas DataFrame, and (3) `"dict"` returns
            a dictionary of lists.
        country
            Country code(s) for realistic data generation when using presets. Accepts a single ISO
            3166-1 alpha-2 or alpha-3 code (e.g., `"US"`, `"DEU"`), a list of codes for uniform
            mixing (e.g., `["US", "DE", "JP"]`), or a dict mapping codes to positive weights (e.g.,
            `{"US": 60, "DE": 25, "JP": 15}`). See the *Locale Mixing* section below for details.
            Default is `"US"`.
        shuffle
            When `country=` specifies multiple countries, controls whether the output rows are
            randomly interleaved (`True`, the default) or grouped in contiguous country blocks
            (`False`). The shuffle is deterministic with the seed. Has no effect when `country` is
            a single string. Default is `True`.
        weighted
            When `True`, names and locations are sampled according to real-world frequency tiers.
            Common names like "James" and "Smith" appear far more often than rare names. Large
            cities like New York and Los Angeles dominate over small towns. Only affects data files
            that have been migrated to the tiered format; flat-list data always uses uniform
            sampling. Default is `True`.

        Returns
        -------
        DataFrame or dict
            Generated data in the requested format. In a DataFrame, each numeric column has its
            field's dtype (e.g., `int_field(dtype="Int32")` gives an `Int32` column), and a
            `time_field()` column holds `datetime.time` values.

        Raises
        ------
        ValueError
            If the schema has no columns, if constraints cannot be satisfied, or if a custom
            `generator=` of a numeric field returns a value that doesn't fit the field's dtype
            (such as `1.5` for an integer field, or `300` for a `"UInt8"` one).
        ImportError
            If required optional dependencies are not installed.

        Locale Mixing
        -------------
        The `country=` parameter accepts three input forms for flexible locale control:

        (1) a **single string** (the default), such as `"US"` or `"DEU"`, which generates all rows
        from one locale; (2) a **list of strings**, such as `["US", "DE", "JP"]`, which splits rows
        equally across the listed countries; and (3) a **dict of weights**, such as
        `{"US": 0.6, "DE": 0.3, "FR": 0.1}`, which allocates rows proportionally (weights are
        auto-normalized, so `{"US": 6, "DE": 3, "FR": 1}` is equivalent).

        Row counts are distributed using largest-remainder apportionment so they always sum to
        exactly `n=`. Each country's rows are generated as an independent batch (preserving all
        cross-column coherence within each batch), then either interleaved randomly (`shuffle=True`,
        the default) or left in contiguous country blocks (`shuffle=False`).

        Supported Countries
        -------------------
        The `country=` parameter controls the country used for generating realistic data with
        presets (e.g., `preset="email"`, `preset="address"`). This affects location-specific formats
        like addresses, phone numbers, and postal codes. Currently, **100 countries** are supported
        with full locale data:

        **Europe (38 countries):** Armenia (`"AM"`), Austria (`"AT"`), Azerbaijan (`"AZ"`),
        Belgium (`"BE"`), Bulgaria (`"BG"`), Croatia (`"HR"`), Cyprus (`"CY"`),
        Czech Republic (`"CZ"`), Denmark (`"DK"`), Estonia (`"EE"`), Finland (`"FI"`),
        France (`"FR"`), Georgia (`"GE"`), Germany (`"DE"`), Greece (`"GR"`),
        Hungary (`"HU"`), Iceland (`"IS"`), Ireland (`"IE"`), Italy (`"IT"`),
        Latvia (`"LV"`), Lithuania (`"LT"`), Luxembourg (`"LU"`), Malta (`"MT"`),
        Moldova (`"MD"`), Netherlands (`"NL"`), Norway (`"NO"`), Poland (`"PL"`),
        Portugal (`"PT"`), Romania (`"RO"`), Russia (`"RU"`), Serbia (`"RS"`),
        Slovakia (`"SK"`), Slovenia (`"SI"`), Spain (`"ES"`), Sweden (`"SE"`),
        Switzerland (`"CH"`), Ukraine (`"UA"`), United Kingdom (`"GB"`)

        **Americas (19 countries):** Argentina (`"AR"`), Bolivia (`"BO"`), Brazil (`"BR"`),
        Canada (`"CA"`), Chile (`"CL"`), Colombia (`"CO"`), Costa Rica (`"CR"`),
        Dominican Republic (`"DO"`), Ecuador (`"EC"`), El Salvador (`"SV"`),
        Guatemala (`"GT"`), Honduras (`"HN"`), Jamaica (`"JM"`), Mexico (`"MX"`),
        Panama (`"PA"`), Paraguay (`"PY"`), Peru (`"PE"`), United States (`"US"`),
        Uruguay (`"UY"`)

        **Asia-Pacific (22 countries):** Australia (`"AU"`), Bangladesh (`"BD"`),
        Cambodia (`"KH"`), China (`"CN"`), Hong Kong (`"HK"`), India (`"IN"`),
        Indonesia (`"ID"`), Japan (`"JP"`), Kazakhstan (`"KZ"`), Malaysia (`"MY"`),
        Myanmar (`"MM"`), Nepal (`"NP"`), New Zealand (`"NZ"`), Pakistan (`"PK"`),
        Philippines (`"PH"`), Singapore (`"SG"`), South Korea (`"KR"`),
        Sri Lanka (`"LK"`), Taiwan (`"TW"`), Thailand (`"TH"`), Uzbekistan (`"UZ"`),
        Vietnam (`"VN"`)

        **Middle East & Africa (21 countries):** Algeria (`"DZ"`), Cameroon (`"CM"`),
        Egypt (`"EG"`), Ethiopia (`"ET"`), Ghana (`"GH"`), Israel (`"IL"`), Jordan (`"JO"`),
        Kenya (`"KE"`), Lebanon (`"LB"`), Morocco (`"MA"`), Mozambique (`"MZ"`),
        Nigeria (`"NG"`), Rwanda (`"RW"`), Saudi Arabia (`"SA"`), Senegal (`"SN"`),
        South Africa (`"ZA"`), Tanzania (`"TZ"`), Tunisia (`"TN"`), Turkey (`"TR"`),
        Uganda (`"UG"`), United Arab Emirates (`"AE"`)

        Examples
        --------
        Using `pb.Schema` we first put together a schema with field constraints:

        ```{python}
        import pointblank as pb

        schema = pb.Schema(
            user_id=pb.int_field(min_val=1, unique=True),
            email=pb.string_field(preset="email"),
            age=pb.int_field(min_val=18, max_val=100),
            status=pb.string_field(allowed=["active", "pending", "inactive"]),
        )
        ```

        With the `generate()` method, we can obtain a set number of rows of generated data:

        ```{python}
        # Generate 100 rows of test data
        pb.preview(schema.generate(n=100, seed=23))
        ```

        It's possible to generate data from a simple dtype-only schema:

        ```{python}
        schema = pb.Schema(name="String", age="Int64", active="Boolean")

        pb.preview(schema.generate(n=50, seed=123, output="pandas"))
        ```

        We can obtain synthetic data with German addresses using presets for person name and city of
        residence. Note the use of `country="DE"` in the `generate()` call:

        ```{python}
        schema = pb.Schema(
            name=pb.string_field(preset="name"),
            city=pb.string_field(preset="city"),
        )

        pb.preview(schema.generate(n=20, seed=23, country="DE"))
        ```
        """
        from pointblank.field import Field
        from pointblank.generate import GeneratorConfig, generate_dataframe

        if self.columns is None or len(self.columns) == 0:
            raise ValueError("Cannot generate data from an empty schema.")

        # Convert schema columns to Field objects
        fields: dict[str, Field] = {}

        for col_tuple in self.columns:
            col_name = col_tuple[0]

            # Check if the value is already a Field object
            if len(col_tuple) > 1 and isinstance(col_tuple[1], Field):
                fields[col_name] = col_tuple[1]
            elif len(col_tuple) > 1:
                # Simple dtype string - convert to basic Field
                dtype_str = col_tuple[1]
                fields[col_name] = _dtype_string_to_field(dtype_str)
            else:
                # No dtype specified - default to String
                fields[col_name] = Field(dtype="String")

        # Create generator config
        config = GeneratorConfig(
            n=n,
            seed=seed,
            output=output,
            country=country,
            shuffle=shuffle,
            weighted=weighted,
        )

        return generate_dataframe(fields, config)


def _decimal_field(args: str | None) -> "Field":
    """A float field for a decimal dtype, with values that fit its precision and scale.

    The arguments are those in the parentheses of the dtype (e.g., `"10, 2"` or
    `"precision=10, scale=2"`). Without a precision, the values aren't bounded.
    """
    from pointblank.field import FloatField

    numbers = [None if n == "none" else int(n) for n in re.findall(r"-?\d+|none", args or "")]
    precision, scale = (numbers + [None, None])[:2]
    if precision is None:
        return FloatField(dtype="Float64")

    # (a decimal with no scale, such as SQL's `DECIMAL(10)`, holds whole numbers)
    scale = scale or 0
    bound = 10.0 ** (precision - scale) - 10.0**-scale
    # A negative scale (in PyArrow) rounds to tens, hundreds, etc., which a float field can't do
    places = max(scale, 0)
    if bound >= 1e10:
        # (the values of a float field without bounds are already within +/-1e10)
        return FloatField(precision=places, dtype="Float64")
    return FloatField(min_val=-bound, max_val=bound, precision=places, dtype="Float64")


def _dtype_string_to_field(dtype_str: str) -> "Field":
    """
    Convert a dtype string to a basic Field object.

    This handles the mapping from various dtype string formats to
    standardized Field dtypes.
    """
    from pointblank.field import (
        BoolField,
        DateField,
        DatetimeField,
        DurationField,
        FloatField,
        IntField,
        StringField,
        TimeField,
    )

    # Normalize dtype string
    dtype_lower = dtype_str.lower()

    # Map common dtype strings to Field classes and dtypes
    dtype_mapping = {
        # Integer types
        "int8": ("int", "Int8"),
        "int16": ("int", "Int16"),
        "int32": ("int", "Int32"),
        "int64": ("int", "Int64"),
        "int": ("int", "Int64"),
        "integer": ("int", "Int64"),
        "uint8": ("int", "UInt8"),
        "uint16": ("int", "UInt16"),
        "uint32": ("int", "UInt32"),
        "uint64": ("int", "UInt64"),
        # Float types
        "float32": ("float", "Float32"),
        "float64": ("float", "Float64"),
        "float": ("float", "Float64"),
        "double": ("float", "Float64"),
        # String types
        "string": ("string", "String"),
        "str": ("string", "String"),
        "utf8": ("string", "String"),
        "object": ("string", "String"),
        # Boolean
        "bool": ("bool", "Boolean"),
        "boolean": ("bool", "Boolean"),
        # Date/time types
        "date": ("date", "Date"),
        "datetime": ("datetime", "Datetime"),
        "timestamp": ("datetime", "Datetime"),
        "time": ("time", "Time"),
        "duration": ("duration", "Duration"),
        "timedelta": ("duration", "Duration"),
    }

    # Field class mapping
    field_classes = {
        "int": IntField,
        "float": FloatField,
        "string": StringField,
        "bool": BoolField,
        "date": DateField,
        "datetime": DatetimeField,
        "time": TimeField,
        "duration": DurationField,
    }

    # Try direct mapping first
    if dtype_lower in dtype_mapping:
        field_type, dtype = dtype_mapping[dtype_lower]
        field_class = field_classes[field_type]
        return field_class(dtype=dtype)

    # Match only whole decimal dtypes (e.g., "Decimal(precision=10, scale=2)"), since a nested dtype
    # or another name can contain "decimal" or "numeric" (Ibis starts non-nullable dtypes with "!")
    decimal = re.fullmatch(
        r"!?(?:decimal(?:32|64|128|256)?|numeric)(?:\(([^()]*)\))?(?:\[pyarrow\])?",
        dtype_lower.strip(),
    )
    if decimal:
        return _decimal_field(decimal.group(1))

    # The categories of an enum are part of its dtype's name, and can contain the name of another
    # type (as "candidate" does)
    if re.match(r"!?(?:enum|categorical)\(", dtype_lower):
        return StringField()

    # Ibis names a duration by its unit (e.g., "interval('s')"), and "interval" contains "int"
    if re.fullmatch(r"!?interval(?:\([^()]*\))?", dtype_lower):
        return DurationField(dtype="Duration")

    # Try to match partial strings (e.g., "datetime64[ns]" -> "Datetime"), longest names first
    # since some names contain others ("datetime" has "date", and "uint8" has "int8")
    for key, (field_type, dtype) in sorted(dtype_mapping.items(), key=lambda x: -len(x[0])):
        if key in dtype_lower:
            field_class = field_classes[field_type]
            return field_class(dtype=dtype)

    # Default to StringField for unknown types
    return StringField()


def _process_columns(
    *,
    columns: str
    | list[str]
    | list[tuple[str, str]]
    | list[tuple[str]]
    | list[tuple[str] | tuple[str, Any]]
    | dict[str, str]
    | None = None,
    **kwargs,
) -> list[tuple[str, ...]]:
    """
    Process column information provided as individual arguments or as a list of
    tuples/dictionary.

    Parameters
    ----------
    columns
        A list of tuples or a dictionary containing column information.
    **kwargs
        Individual column arguments.

    Returns
    -------
    list[tuple[str, ...]]
        A list of tuples containing column information (name only or name and dtype).
    """
    if columns is not None:
        if isinstance(columns, list):
            if all(isinstance(col, str) for col in columns):
                # Type narrowing: after the all() check, columns contains only strings
                str_columns: list[str] = columns  # type: ignore[assignment]
                return [(col,) for col in str_columns]
            else:
                # Type narrowing: columns contains tuples
                return columns  # type: ignore[return-value]

        if isinstance(columns, str):
            return [(columns,)]

        if isinstance(columns, dict):
            return list(columns.items())
        return columns

    return list(kwargs.items())


def _schema_info_generate_colname_dict(
    colname_matched: bool,
    index_matched: bool,
    matched_to: str | None,
    dtype_present: bool,
    dtype_input: str | list[str] | None,
    dtype_matched: bool,
    dtype_multiple: bool,
    dtype_matched_pos: int | None,
) -> dict[str, Any]:
    return {
        "colname_matched": colname_matched,
        "index_matched": index_matched,
        "matched_to": matched_to,
        "dtype_present": dtype_present,
        "dtype_input": dtype_input,
        "dtype_matched": dtype_matched,
        "dtype_multiple": dtype_multiple,
        "dtype_matched_pos": dtype_matched_pos,
    }


def _schema_info_generate_columns_dict(
    colnames: list[str] | None,
    colname_dict: list[dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """
    Generate the columns dictionary for the schema information dictionary.

    Parameters
    ----------
    colnames
        A list of column names. The columns included are those of the user-supplied schema.
    colname_dict
        A list of dictionaries containing column name information. The columns included are
        those of the user-supplied schema.

    Returns
    -------
    dict[str, dict[str, any]]
        The columns dictionary.
    """
    assert colnames is not None and colname_dict is not None
    return {colnames[i]: colname_dict[i] for i in range(len(colnames))}


def _schema_info_generate_params_dict(
    complete: bool,
    in_order: bool,
    case_sensitive_colnames: bool,
    case_sensitive_dtypes: bool,
    full_match_dtypes: bool,
) -> dict[str, Any]:
    """
    Generate the parameters dictionary for the schema information dictionary.

    Parameters
    ----------
    complete
        Whether the schema is complete.
    in_order
        Whether the schema is in order.
    case_sensitive_colnames
        Whether column names are case-sensitive.
    case_sensitive_dtypes
        Whether data types are case-sensitive.
    full_match_dtypes
        Whether data types must match exactly.

    Returns
    -------
    dict[str, any]
        The parameters dictionary.
    """

    return {
        "complete": complete,
        "in_order": in_order,
        "case_sensitive_colnames": case_sensitive_colnames,
        "case_sensitive_dtypes": case_sensitive_dtypes,
        "full_match_dtypes": full_match_dtypes,
    }


def _get_schema_validation_info(
    data_tbl: Any,
    schema: Schema,
    passed: bool,
    complete: bool,
    in_order: bool,
    case_sensitive_colnames: bool,
    case_sensitive_dtypes: bool,
    full_match_dtypes: bool,
) -> dict[str, Any]:
    """
    Get the schema validation information dictionary.

    Parameters
    ----------
    schema_exp
        The expected schema.
    schema_tgt
        The target schema.

    Returns
    -------
    dict[str, any]
        The schema validation information dictionary.

    Explanation of the schema validation information dictionary
    ----------------------------------------------------------

    This is how the schema validation information dictionary is structured:

    - passed: bool                          # Whether the schema validation passed
    - params: dict[str, any]                # Parameters used in the schema validation
      - complete: bool                      # Whether the schema should be complete
      - in_order: bool                      # Whether the schema should be in order
      - case_sensitive_colnames: bool       # Whether column names are case-sensitive
      - case_sensitive_dtypes: bool         # Whether data types are case-sensitive
      - full_match_dtypes: bool             # Whether data types must match exactly or partially
    - target_schema: list(tuple[str, str])  # Target schema (column names and dtypes)
    - expect_schema: list(tuple[str, str])  # Expected schema (column names and optional dtypes)
    - columns_found: list[str]              # Columns in the target table found in the schema
    - columns_not_found: list[str]          # Columns not found in the target table (from schema)
    - columns_unmatched: list[str]          # Columns in the schema unmatched in the target table
    - columns_duplicated: list[str]         # Columns in the schema repeating an earlier column
    - columns_full_set: bool                # Full set of columns is matched (w/ no extra columns)
    - columns_subset: bool                  # Subset of columns is matched (w/ no extra columns)
    - columns_matched_in_order: bool        # Whether columns are matched in order
    - columns_matched_any_order: bool       # Whether columns are matched in any order
    - columns: dict[str, dict[str, any]]    # Column information dictionary
        - {colname}: str                    # Column name in the expected schema
            - colname_matched: bool         # Whether the column name is matched to the target table
            - index_matched: bool           # If the column index is matched in the target table
            - matched_to: str               # Column name in the target table
            - dtype_present: bool           # Whether a dtype is present in the expected schema
            - dtype_input: [dtype]          # dtypes provided in the expected schema
            - dtype_matched: bool           # Is there a dtype match to the target table column?
            - dtype_multiple: bool          # Are there multiple dtypes in the expected schema?
            - dtype_matched_pos: int        # Position of the matched dtype in the expected schema
    """

    schema_exp = schema
    schema_tgt = Schema(tbl=data_tbl)

    # Both schemas must have columns for validation
    assert schema_exp.columns is not None, "Expected schema must have columns"
    assert schema_tgt.columns is not None, "Target schema must have columns"

    # Initialize the schema information dictionary
    schema_info = {
        "passed": passed,
        "params": {},
        "target_schema": schema_tgt.columns,
        "expect_schema": schema_exp.columns,
        "columns_found": [],
        "columns_not_found": [],
        "columns_unmatched": [],
        "columns_duplicated": [],
        "columns_full_set": False,
        "columns_subset": False,
        "columns_matched_in_order": False,
        "columns_matched_any_order": False,
    }

    # Generate the parameters dictionary
    schema_info["params"] = _schema_info_generate_params_dict(
        complete=complete,
        in_order=in_order,
        case_sensitive_colnames=case_sensitive_colnames,
        case_sensitive_dtypes=case_sensitive_dtypes,
        full_match_dtypes=full_match_dtypes,
    )

    # Match each column of the expected schema to a column of the target table
    matches = _match_schema_columns(
        target_schema=schema_tgt.columns,
        expect_schema=schema_exp.columns,
        case_sensitive_colnames=case_sensitive_colnames,
        case_sensitive_dtypes=case_sensitive_dtypes,
        full_match_dtypes=full_match_dtypes,
    )

    tgt_colnames = schema_tgt.get_column_list()
    matched_target_indices = {m["target_index"] for m in matches if m["target_index"] is not None}

    # Which target columns are matched by the expected schema (in the order of the target table)?
    columns_found = [col for i, col in enumerate(tgt_colnames) if i in matched_target_indices]

    # Which columns from the expected schema aren't in the target table?
    columns_unmatched = [
        m["colname"] for m in matches if m["target_index"] is None and not m["duplicate"]
    ]

    # Which columns in the expected schema repeat an earlier one?
    columns_duplicated = [m["colname"] for m in matches if m["duplicate"]]

    # Which columns are in the target table but not in the expected schema?
    columns_not_found = [
        col for i, col in enumerate(tgt_colnames) if i not in matched_target_indices
    ]

    schema_info["columns_found"] = columns_found
    schema_info["columns_not_found"] = columns_not_found
    schema_info["columns_unmatched"] = columns_unmatched
    schema_info["columns_duplicated"] = columns_duplicated

    # If every expected column is matched, determine whether they are the full set of target
    # columns or a subset of them, and whether they follow the order of the target columns
    if len(columns_found) > 0 and not columns_unmatched and not columns_duplicated:
        if not columns_not_found:
            schema_info["columns_full_set"] = True
        else:
            schema_info["columns_subset"] = True

        if _schema_columns_out_of_order(matches):
            schema_info["columns_matched_any_order"] = True
        else:
            schema_info["columns_matched_in_order"] = True

    # Collect the information for each column in the expected schema; a duplicated column name
    # keeps the information of its first occurrence
    colnames = []
    colname_dict = []

    for i, m in enumerate(matches):
        if m["duplicate"]:
            continue

        dtype_present = m["dtype_input"] is not None

        colnames.append(m["colname"])
        colname_dict.append(
            _schema_info_generate_colname_dict(
                colname_matched=m["target_index"] is not None,
                index_matched=m["target_index"] == i,
                matched_to=m["matched_to"],
                dtype_present=dtype_present,
                dtype_input=m["dtype_input"],
                dtype_matched=m["dtype_matched"],
                dtype_multiple=dtype_present and len(m["dtype_input"]) > 1,
                dtype_matched_pos=m["dtype_matched_pos"],
            )
        )

    # Generate the columns dictionary
    schema_info["columns"] = _schema_info_generate_columns_dict(
        colnames=colnames, colname_dict=colname_dict
    )

    return schema_info


def _dtype_candidates(dtype: Any) -> list[str]:
    """
    Normalize a schema column's dtype specification to a list of dtype strings.

    A specification can be a single dtype or a list (or tuple) of alternatives. Each dtype can
    be a string, a `Field` (its `dtype` is used), or a library dtype object such as Polars'
    `pl.Float64` or `pl.Datetime("us")`, which is converted with `str()`.
    """
    from pointblank.field import Field

    candidates = list(dtype) if isinstance(dtype, (list, tuple)) else [dtype]

    return [
        x if isinstance(x, str) else x.dtype if isinstance(x, Field) else str(x) for x in candidates
    ]


def _match_schema_columns(
    target_schema: list[tuple],
    expect_schema: list[tuple],
    case_sensitive_colnames: bool,
    case_sensitive_dtypes: bool,
    full_match_dtypes: bool,
) -> list[dict[str, Any]]:
    """
    Match each column of a supplied schema to a column of the target table.

    A schema column matches the target column of the same name (ignoring case if
    `case_sensitive_colnames=False`, though an exact-case match is preferred). A schema column
    whose name repeats an earlier one is a duplicate and is never matched, since a table can't
    have two columns of the same name. The dtypes of a matched column are then compared with the
    dtype of the target column. None of the inputs are modified.

    Returns
    -------
    list[dict[str, any]]
        One dictionary per schema column, in schema order, with these keys:

        - colname: str                  # Column name as supplied in the schema
        - matched_to: str | None        # Name of the matched target column
        - target_index: int | None      # Position (0-based) of the matched target column
        - duplicate: bool               # Whether the name repeats an earlier schema column
        - dtype_input: list[str] | None # dtypes supplied for the column (as strings)
        - dtype_matched: bool           # Whether any supplied dtype matches the target dtype
        - dtype_matched_pos: int | None # Position of the first matching supplied dtype
    """

    from pointblank._geo import geometry_dtype_matches

    def norm_name(x: str) -> str:
        return x if case_sensitive_colnames else x.lower()

    def norm_dtype(x: Any) -> str:
        return str(x) if case_sensitive_dtypes else str(x).lower()

    tgt_colnames = [col[0] for col in target_schema]

    matches = []
    seen_names = set()

    for col in expect_schema:
        colname = col[0]

        duplicate = norm_name(colname) in seen_names
        seen_names.add(norm_name(colname))

        # Prefer an exact-case match, then fall back to the first case-insensitive match
        target_index = None
        if not duplicate:
            if colname in tgt_colnames:
                target_index = tgt_colnames.index(colname)
            elif not case_sensitive_colnames:
                target_index = next(
                    (i for i, x in enumerate(tgt_colnames) if x.lower() == colname.lower()), None
                )

        dtype_input = None
        if len(col) > 1 and col[1] is not None:
            dtype_input = _dtype_candidates(col[1])

        dtype_matched_pos = None
        if target_index is not None and dtype_input is not None:
            dtype_tgt = norm_dtype(target_schema[target_index][1])

            for i, dtype in enumerate(dtype_input):
                dtype = norm_dtype(dtype)
                # `geometry` matches a geometry column of any kind and CRS
                matched = geometry_dtype_matches(dtype, dtype_tgt)
                if matched is None:
                    matched = (dtype == dtype_tgt) if full_match_dtypes else (dtype in dtype_tgt)
                if matched:
                    dtype_matched_pos = i
                    break

        matches.append(
            {
                "colname": colname,
                "matched_to": tgt_colnames[target_index] if target_index is not None else None,
                "target_index": target_index,
                "duplicate": duplicate,
                "dtype_input": dtype_input,
                "dtype_matched": dtype_matched_pos is not None,
                "dtype_matched_pos": dtype_matched_pos,
            }
        )

    return matches


def _schema_columns_out_of_order(matches: list[dict[str, Any]], packed: bool = False) -> set[int]:
    """
    Get the positions (in the schema) of matched columns that are out of order.

    The matched columns, taken in schema order, should match the same columns taken in target
    order. A column is out of order if it isn't in the place that the target order gives it (so
    two swapped columns are both out of order). With `packed=True` (used when the schema should
    be complete as well as in order), the place of each column is instead the target column at
    the same position as the column has in the schema.
    """

    matched = [
        (i, m["target_index"]) for i, m in enumerate(matches) if m["target_index"] is not None
    ]
    if packed:
        return {i for i, target_index in matched if target_index != i}

    slots = sorted(target_index for _, target_index in matched)

    return {i for (i, target_index), slot in zip(matched, slots) if target_index != slot}


def _check_schema_match(
    data_tbl,
    schema,
    complete: bool = True,
    in_order: bool = True,
    case_sensitive_colnames: bool = True,
    case_sensitive_dtypes: bool = True,
    full_match_dtypes: bool = True,
):
    """
    Check if the schema of a table matches a supplied schema.

    Every column of the schema must be in the table (and only once), with a matching dtype where
    one is supplied. With `complete=True` the schema must also cover every column of the table,
    and with `in_order=True` the schema columns must follow the order of the table columns.

    Parameters
    ----------
    data_tbl
        A data table.
    schema
        A schema to check against.
    complete
        `True` to check if the schema is complete, `False` otherwise.
    in_order
        `True` to check if the schema is in order, `False` otherwise.
    case_sensitive_colnames
        `True` to perform column-name matching in a case-sensitive manner, `False` otherwise.
    case_sensitive_dtypes
        `True` to perform data-type matching in a case-sensitive manner, `False` otherwise.
    full_match_dtypes
        `True` to perform a full match of data types, `False` otherwise.

    Returns
    -------
    bool
        `True` when schema matches, `False` otherwise.
    """
    schema_expect = schema
    schema_actual = Schema(tbl=data_tbl)

    if schema_expect.columns is None or schema_actual.columns is None:
        return schema_expect.columns is None and schema_actual.columns is None

    matches = _match_schema_columns(
        target_schema=schema_actual.columns,
        expect_schema=schema_expect.columns,
        case_sensitive_colnames=case_sensitive_colnames,
        case_sensitive_dtypes=case_sensitive_dtypes,
        full_match_dtypes=full_match_dtypes,
    )

    # Every schema column must match a target column (duplicates never do) with a matching dtype
    for m in matches:
        if m["target_index"] is None:
            return False
        if m["dtype_input"] is not None and not m["dtype_matched"]:
            return False

    # A complete schema must account for every column of the target table
    if complete and len(matches) != len(schema_actual.columns):
        return False

    # The schema columns must follow the order of the target table columns
    if in_order and _schema_columns_out_of_order(matches):
        return False

    return True


def generate_dataset(
    schema: Schema,
    n: int = 100,
    seed: int | None = None,
    output: Literal["polars", "pandas", "dict"] = "polars",
    country: str | list[str] | dict[str, float] = "US",
    shuffle: bool = True,
    weighted: bool = True,
) -> Any:
    """
    Generate synthetic test data from a schema.

    This function generates random data that conforms to a schema's column definitions. When the
    schema is defined using `Field` objects with constraints (e.g., `min_val=`, `max_val=`,
    `pattern=`, `preset=`), the generated data will respect those constraints.

    Synthetic data is useful when the real data can't be shared or doesn't exist yet. It lets you
    develop and try out a validation plan before the data arrives, build test fixtures, and create
    example tables for documentation and bug reports. Give a `seed=` to get the same data on every
    run. The schema's columns usually come from field functions such as
    [`int_field()`](`pointblank.int_field`) and [`string_field()`](`pointblank.string_field`), or
    from [`profile_fields()`](`pointblank.profile_fields`) for coherent personal details (names,
    emails, addresses), and [`schema_from_tbl()`](`pointblank.schema_from_tbl`) can start a schema
    from an existing table. In a pytest suite, the `generate_dataset` fixture works the same way
    and seeds each test automatically.

    Parameters
    ----------
    schema
        The schema object defining the structure and constraints of the data to generate. Each
        column can be specified using a field helper function (e.g., `int_field()`,
        `string_field()`) for fine-grained control, or as a simple dtype string (e.g.,
        `"Int64"`, `"String"`) for unconstrained generation.
    n
        Number of rows to generate. The default is `100`.
    seed
        Random seed for reproducibility. If provided, the same seed will produce the same data (in
        any Python session). Each column draws from its own random sequence, derived from the seed
        and the column name, so two columns with the same field get different values and have
        their missing values in different rows. Default is `None` (non-deterministic).
    output
        Output format for the generated data. Options are: (1) `"polars"` (the default) returns a
        Polars DataFrame, (2) `"pandas"` returns a Pandas DataFrame, and (3) `"dict"` returns
        a dictionary of lists.
    country
        Country code(s) for locale-aware generation when using presets. Accepts a single
        ISO 3166-1 alpha-2 or alpha-3 code (e.g., `"US"`, `"DEU"`), a list of codes for
        uniform mixing (e.g., `["US", "DE", "JP"]`), or a dict mapping codes to positive
        weights (e.g., `{"US": 60, "DE": 25, "JP": 15}`). See the *Locale Mixing* section
        below for details. The default is `"US"`.
    shuffle
        When `country=` is a list or dict (multi-country mixing), controls whether rows from
        different countries are interleaved randomly (`True`, the default) or grouped by country
        in the order the countries are specified (`False`). Ignored when `country=` is a single
        string.
    weighted
        When `True`, names and locations are sampled according to real-world frequency tiers.
        Common names like "James" and "Smith" appear far more often than rare names. Large
        cities like New York and Los Angeles dominate over small towns. Only affects data files
        that have been migrated to the tiered format; flat-list data always uses uniform
        sampling. Default is `True`.

    Returns
    -------
    DataFrame or dict
        Generated data in the requested format. In a DataFrame, each numeric column has its
        field's dtype (e.g., `int_field(dtype="Int32")` gives an `Int32` column), and a
        `time_field()` column holds `datetime.time` values.

    Raises
    ------
    ValueError
        If the schema has no columns, if constraints cannot be satisfied, or if a custom
        `generator=` of a numeric field returns a value that doesn't fit the field's dtype (such
        as `1.5` for an integer field, or `300` for a `"UInt8"` one).
    ImportError
        If required optional dependencies are not installed.

    Presets and the `country=` Parameter
    ------------------------------------
    Several `string_field()` presets produce locale-aware data that varies depending on the
    `country=` parameter. The following presets are particularly affected:

    - **Address-related presets** (`"address"`, `"city"`, `"state"`, `"postcode"`,
      `"phone_number"`, `"latitude"`, `"longitude"`, `"license_plate"`): produce addresses,
      cities, postal codes, phone numbers, and license plates formatted for the specified
      country. For example, `country="DE"` yields German street names and PLZ postal codes,
      while `country="JP"` yields Japanese addresses. License plates for CA, US, DE, AU, and
      GB use province/state-specific formats when location fields are present. The
      `"latitude"` and `"longitude"` presets of `float_field()` give the same coordinates as
      numbers, and a `geo_field()` with no `region=` places its geometries in the bounds of the
      row's city.
    - **Person-related presets** (`"name"`, `"name_full"`, `"first_name"`, `"last_name"`,
      `"email"`, `"user_name"`) produce culturally appropriate names for the specified country.
      For example, `country="FR"` produces French names, while `country="KR"` produces Korean
      names.
    - **Business-related presets** (`"job"`, `"company"`): when both are present, the job and
      company are drawn from the same industry for realism. The `"name_full"` preset will also
      add profession-matched titles (e.g., "Dr." for doctors, "Prof." for professors), and
      integer columns named `age` are automatically constrained to working-age range (22--65).
    - **Financial presets** (`"iban"`, `"ssn"`, `"license_plate"`): produce identifiers in the
      format used by the specified country.
    - **Locale preset** (`"locale_code"`): returns a locale identifier (e.g., `"en_US"`,
      `"de_DE"`) derived from the country. Multilingual countries randomly select among their
      official locale codes (e.g., `"CH"` yields `"de_CH"`, `"fr_CH"`, or `"it_CH"`).

    When multiple columns in the same schema use related presets, the generated data is
    automatically coherent across those columns within each row. Person-related presets will share
    the same identity (e.g., the email is derived from the name), address-related presets will
    share the same location (e.g., the city and postcode match the address), and business-related
    presets will share the same industry context. Profiles made by `profile_fields()` with different
    `prefix=` values (e.g., `"customer_"` and `"seller_"`) are coherent separately, so each one is a
    different person with its own location and employer.

    Locale Mixing
    -------------
    The `country=` parameter accepts three input forms for flexible locale control:

    (1) a **single string** (the default), such as `"US"` or `"DEU"`, which generates
    all rows from one locale; (2) a **list of strings**, such as `["US", "DE", "JP"]`,
    which splits rows equally across the listed countries; and (3) a **dict of weights**,
    such as `{"US": 0.6, "DE": 0.3, "FR": 0.1}`, which allocates rows proportionally
    (weights are auto-normalized, so `{"US": 6, "DE": 3, "FR": 1}` is equivalent).

    Row counts are distributed using largest-remainder apportionment so they always sum
    to exactly `n=`. Each country's rows are generated as an independent batch (preserving
    all cross-column coherence within each batch), then either interleaved randomly
    (`shuffle=True`, the default) or left in contiguous country blocks
    (`shuffle=False`).

    Supported Countries
    -------------------
    The `country=` parameter currently supports 100 countries with full locale data:

    **Europe (38 countries):** Armenia (`"AM"`), Austria (`"AT"`), Azerbaijan (`"AZ"`),
    Belgium (`"BE"`), Bulgaria (`"BG"`), Croatia (`"HR"`), Cyprus (`"CY"`),
    Czech Republic (`"CZ"`), Denmark (`"DK"`), Estonia (`"EE"`), Finland (`"FI"`),
    France (`"FR"`), Georgia (`"GE"`), Germany (`"DE"`), Greece (`"GR"`),
    Hungary (`"HU"`), Iceland (`"IS"`), Ireland (`"IE"`), Italy (`"IT"`),
    Latvia (`"LV"`), Lithuania (`"LT"`), Luxembourg (`"LU"`), Malta (`"MT"`),
    Moldova (`"MD"`), Netherlands (`"NL"`), Norway (`"NO"`), Poland (`"PL"`),
    Portugal (`"PT"`), Romania (`"RO"`), Russia (`"RU"`), Serbia (`"RS"`),
    Slovakia (`"SK"`), Slovenia (`"SI"`), Spain (`"ES"`), Sweden (`"SE"`),
    Switzerland (`"CH"`), Ukraine (`"UA"`), United Kingdom (`"GB"`)

    **Americas (19 countries):** Argentina (`"AR"`), Bolivia (`"BO"`), Brazil (`"BR"`),
    Canada (`"CA"`), Chile (`"CL"`), Colombia (`"CO"`), Costa Rica (`"CR"`),
    Dominican Republic (`"DO"`), Ecuador (`"EC"`), El Salvador (`"SV"`),
    Guatemala (`"GT"`), Honduras (`"HN"`), Jamaica (`"JM"`), Mexico (`"MX"`),
    Panama (`"PA"`), Paraguay (`"PY"`), Peru (`"PE"`), United States (`"US"`),
    Uruguay (`"UY"`)

    **Asia-Pacific (22 countries):** Australia (`"AU"`), Bangladesh (`"BD"`),
    Cambodia (`"KH"`), China (`"CN"`), Hong Kong (`"HK"`), India (`"IN"`),
    Indonesia (`"ID"`), Japan (`"JP"`), Kazakhstan (`"KZ"`), Malaysia (`"MY"`),
    Myanmar (`"MM"`), Nepal (`"NP"`), New Zealand (`"NZ"`), Pakistan (`"PK"`),
    Philippines (`"PH"`), Singapore (`"SG"`), South Korea (`"KR"`),
    Sri Lanka (`"LK"`), Taiwan (`"TW"`), Thailand (`"TH"`), Uzbekistan (`"UZ"`),
    Vietnam (`"VN"`)

    **Middle East & Africa (21 countries):** Algeria (`"DZ"`), Cameroon (`"CM"`),
    Egypt (`"EG"`), Ethiopia (`"ET"`), Ghana (`"GH"`), Israel (`"IL"`),
    Jordan (`"JO"`), Kenya (`"KE"`), Lebanon (`"LB"`), Morocco (`"MA"`),
    Mozambique (`"MZ"`), Nigeria (`"NG"`), Rwanda (`"RW"`), Saudi Arabia (`"SA"`),
    Senegal (`"SN"`), South Africa (`"ZA"`), Tanzania (`"TZ"`), Tunisia (`"TN"`),
    Turkey (`"TR"`), Uganda (`"UG"`), United Arab Emirates (`"AE"`)

    Pytest Fixture
    --------------
    When Pointblank is installed, a `generate_dataset` pytest fixture is automatically
    available in all test files: no imports or `conftest.py` setup required. The fixture
    behaves identically to this function, but derives a deterministic seed from the test's
    fully-qualified name when `seed=` is not provided.

    This means:

    - the **same test** always produces the **same data**, with no manual seed management.
    - **different tests** get different seeds, so they exercise different data.
    - **you** can still pass an explicit `seed=` to override the automatic seed.
    - **calling** the fixture **multiple times** within one test produces different (but still
    deterministic) data on each call.
    - the fixture exposes `.default_seed` and `.last_seed` attributes for debugging.

    ```python
    def test_my_pipeline(generate_dataset):
        import pointblank as pb

        schema = pb.Schema(
            user_id=pb.int_field(unique=True),
            email=pb.string_field(preset="email"),
            age=pb.int_field(min_val=18, max_val=100),
        )
        df = generate_dataset(schema, n=500, country="DE")
        # seed is derived from "test_my_pipeline" — same data every run
        result = my_pipeline(df)
        assert result.shape[0] == 500
    ```

    Multiple datasets can be generated within the same test, each with its own
    deterministic seed:

    ```python
    def test_merge(generate_dataset):
        customers = generate_dataset(customer_schema, n=1000, country="US")
        orders = generate_dataset(order_schema, n=5000)
        # Both DataFrames are deterministic; each call gets a unique seed
    ```

    When a test fails, include the seed in the assertion message so the failure is easy to
    reproduce:

    ```python
    def test_age_range(generate_dataset):
        df = generate_dataset(schema, n=100)
        assert df["age"].min() >= 18, f"Failed with seed {generate_dataset.last_seed}"
    ```

    Seed Stability
    --------------
    A given seed (whether explicit or auto-derived) is guaranteed to produce identical output
    **within the same Pointblank version**. Across versions, changes to country data files or
    generator logic may alter the output for a given seed.

    For CI pipelines that require bit-exact data across library upgrades, save generated
    DataFrames as Parquet or CSV snapshot files rather than relying on cross-version seed
    stability. This is the same approach used by snapshot-testing tools like `pytest-snapshot`
    and `syrupy`.

    Examples
    --------
    Here we define a schema with field constraints and generate test data from it:

    ```{python}
    import pointblank as pb

    schema = pb.Schema(
        user_id=pb.int_field(min_val=1, unique=True),
        email=pb.string_field(preset="email"),
        age=pb.int_field(min_val=18, max_val=100),
        status=pb.string_field(allowed=["active", "pending", "inactive"]),
    )

    pb.preview(pb.generate_dataset(schema, n=100, seed=23))
    ```

    It's also possible to generate data from a simple, dtype-only schema. Setting
    `output="pandas"` returns a Pandas DataFrame:

    ```{python}
    schema = pb.Schema(name="String", age="Int64", active="Boolean")

    pb.preview(pb.generate_dataset(schema, n=50, seed=23, output="pandas"))
    ```

    When using presets, the `country=` parameter controls the locale. Here, `country="DE"`
    produces German names and addresses:

    ```{python}
    schema = pb.Schema(
        name=pb.string_field(preset="name"),
        address=pb.string_field(preset="address"),
        city=pb.string_field(preset="city"),
    )

    pb.preview(pb.generate_dataset(schema, n=20, seed=23, country="DE"))
    ```

    We can combine several field types with nullable columns in a mixed-type dataset:

    ```{python}
    from datetime import date, timedelta

    schema = pb.Schema(
        id=pb.int_field(min_val=1, max_val=1000, unique=True),
        name=pb.string_field(preset="name"),
        score=pb.float_field(min_val=0.0, max_val=100.0),
        is_active=pb.bool_field(p_true=0.75),
        joined=pb.date_field(min_date=date(2020, 1, 1), max_date=date(2024, 12, 31)),
        session_time=pb.duration_field(
            min_duration=timedelta(minutes=1),
            max_duration=timedelta(hours=3),
            nullable=True, null_probability=0.2,
        ),
    )

    pb.preview(pb.generate_dataset(schema, n=50, seed=23))
    ```

    Each column gets the dtype of its field: `Int64`, `String`, `Float64`, `Boolean`, `Date` and
    `Duration`. The `session_time` column has 12 missing values out of 50, close to the
    `null_probability=` of `0.2`, and the same `seed=` gives the same table on every run.
    """
    return schema.generate(
        n=n, seed=seed, output=output, country=country, shuffle=shuffle, weighted=weighted
    )


def schema_from_tbl(
    tbl: Any,
    *,
    infer_constraints: bool = True,
    categorical_threshold: int | float = 20,
    detect_presets: bool = True,
    sample_size: int | None = None,
) -> Schema:
    """
    Create a Schema from an existing table with inferred Field constraints.

    This is the functional form of `Schema.from_table()`. It inspects the actual values in the
    table to infer rich constraints (min/max, uniqueness, null rates, allowed values, presets)
    suitable for synthetic data generation via `schema.generate()` or `generate_dataset()`.

    Integer and float columns keep their dtypes (e.g., `Int32`).

    A numeric latitude or longitude column (matched by its name and the bounds of its values) gets
    the `"latitude"` or `"longitude"` preset of `float_field()`, so its coordinates stay numbers. A
    geometry column (a GeoPandas or Ibis geometry column, or a column of shapely geometries or of
    WKB bytes) gets a `geo_field()` of WKB with its geometry types and the number of vertices of its
    lines and polygons, and, for geometries in longitude and latitude, a bounding box around them
    and their typical size. Reading a geometry column needs shapely; without it, and for WKT text,
    the column is inferred as usual.

    Parameters
    ----------
    tbl
        A Polars DataFrame or LazyFrame, Pandas DataFrame, PyArrow table, PySpark DataFrame, or Ibis
        table (DuckDB, SQLite, etc.). This can also be the path of a CSV or Parquet file, a GitHub
        URL of one, or a database connection string, as in `Schema(tbl=...)`.
    infer_constraints
        When `True` (default), inspect values to infer min/max, uniqueness, null rates, etc. When
        `False`, behave like `Schema(tbl=df)` (dtype only).
    categorical_threshold
        If a column has <= this many unique values (int) or this fraction of total rows (float
        between `0` and `1`), treat it as categorical and populate `allowed=`. Default is `20`.
    detect_presets
        Attempt to match string columns to known generation presets (e.g., email, url, phone_number)
        based on column name heuristics and value validation. Default is `True`. A column whose name
        matches a place or organization preset (`state`, `city`, `country`, `company`, etc.) but
        holds a small set of repeated values is treated as categorical instead, keeping its values
        in `allowed=`.
    sample_size
        If set, sample this many rows before analysis (useful for very large tables). `None` means
        use all rows. Polars and Pandas tables are sampled at random; other tables use their first
        `sample_size` rows.

    Returns
    -------
    Schema
        A Schema populated with Field objects containing inferred constraints, ready for use with
        `schema.generate()` or `generate_dataset()`.

    Examples
    --------
    ```{python}
    import pointblank as pb
    import polars as pl

    df = pl.DataFrame({
        "user_id": list(range(1, 51)),
        "email": [f"user{i}@example.com" for i in range(50)],
        "age": [20 + i % 50 for i in range(50)],
        "status": ["active", "pending", "inactive"] * 16 + ["active", "pending"],
    })

    schema = pb.schema_from_tbl(df)
    print(schema)
    ```

    The inferred schema has a field for each column. The `user_id` and `age` fields take their
    ranges from the data and are marked unique (every value in those columns is distinct), the
    `email` column is matched to the `"email"` preset by its name and values, and `status` has
    few enough distinct values to become a categorical field with an `allowed=` list.

    Let's generate synthetic data matching the original's characteristics:

    ```{python}
    pb.preview(schema.generate(n=10, seed=23))
    ```

    The new rows follow the inferred constraints: the IDs lie between 1 and 50, the ages between
    20 and 69, and every `status` is one of the three original values. The emails are new,
    realistic addresses from the preset rather than copies of the original `user{i}@example.com`
    values.
    """
    return Schema.from_table(
        tbl,
        infer_constraints=infer_constraints,
        categorical_threshold=categorical_threshold,
        detect_presets=detect_presets,
        sample_size=sample_size,
    )
