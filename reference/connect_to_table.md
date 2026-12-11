# connect\_to\_table()

Connect to a database table using a connection string.

Usage

[Source](https://github.com/posit-dev/pointblank/blob/main/pointblank/validate.py#L6191-L6376)

```python
connect_to_table(connection_string)
```

This utility function tests whether a connection string leads to a valid table and returns
the table object if successful. It provides helpful error messages when no table is specified
or when backend dependencies are missing.

## Parameters

::: {.definition-list}

* `connection_string: str`
  - A database connection string with a required table specification using the `::table_name`
    suffix. Supported formats are outlined in the *Supported Connection String Formats* section.

:::

## Returns

::: {.definition-list}

* `Any`
  - An Ibis table object for the specified database table.

:::

## Supported Connection String Formats

The `connection_string` parameter must include a valid connection string with a table name
specified using the `::` syntax. Here are some examples on how to format connection strings
for various backends:

```
DuckDB:     "duckdb:///path/to/database.ddb::table_name"
SQLite:     "sqlite:///path/to/database.db::table_name"
PostgreSQL: "postgresql://user:password@localhost:5432/database::table_name"
MySQL:      "mysql://user:password@localhost:3306/database::table_name"
BigQuery:   "bigquery://project/dataset::table_name"
Snowflake:  "snowflake://user:password@account/database/schema::table_name"
```

If the connection string does not include a table name, the function will attempt to connect to
the database and list available tables, providing guidance on how to specify a table.

## Examples

Connect to a DuckDB table:

```{.python .cell-code}
import pointblank as pb

# Get path to a DuckDB database file from package data
duckdb_path = pb.get_data_path("game_revenue", "duckdb")

# Connect to the `game_revenue` table in the DuckDB database
game_revenue = pb.connect_to_table(f"duckdb:///{duckdb_path}::game_revenue")

# Use with the `preview()` function
pb.preview(game_revenue)
```

*\[Rich HTML output --- view on the documentation site\]*

The result is an Ibis table that stays in the database, and [preview()](preview.md#pointblank.preview) shows the first and
last five of its 2,000 rows. The same table object can be passed to `Validate(data=)`, and
the validation then runs inside DuckDB.

Here are some backend-specific connection examples:

```python
# PostgreSQL
pg_table = pb.connect_to_table(
    "postgresql://user:password@localhost:5432/warehouse::customer_data"
)

# SQLite
sqlite_table = pb.connect_to_table("sqlite:///local_data.db::products")

# BigQuery
bq_table = pb.connect_to_table("bigquery://my-project/analytics::daily_metrics")
```

This function requires the Ibis library with appropriate backend drivers:

```bash
# You can install a set of common backends:
pip install 'ibis-framework[duckdb,postgres,mysql,sqlite]'

# ...or specific backends as needed:
pip install 'ibis-framework[duckdb]'    # for DuckDB
pip install 'ibis-framework[postgres]'  # for PostgreSQL
```

The connection string's backend name (e.g., `postgresql://`) determines which Ibis backend is
needed. If it isn't installed, [connect\_to\_table()](connect_to_table.md#pointblank.connect_to_table) raises a `ConnectionError` that shows the
`pip install` command for it.
See Also

---

print\_database\_tables : List all available tables in a database for discovery
