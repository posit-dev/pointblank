from __future__ import annotations

import datetime
import html
import math
import os
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast, Literal

import click
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

import pointblank as pb
from pointblank._constants import DATASET_NAMES, DATASETS
from pointblank._utils import _get_tbl_type, _is_lib_present
from pointblank._utils_html import _page_in_language

console = Console()


class OrderedGroup(click.Group):
    """A Click Group that displays commands in a custom order."""

    def list_commands(self, ctx) -> list[str]:
        """Return commands in the desired logical order."""
        # Define the desired order
        desired_order = [
            # Data Discovery/Exploration
            "info",
            "preview",
            "scan",
            "missing",
            # Validation
            "validate",
            "run",
            "report",
            "compose",
            "standard",
            "compare",
            "make-template",
            # Data Manipulation
            "pl",
            # Utilities
            "datasets",
            "requirements",
        ]

        # Get all available commands
        available_commands = super().list_commands(ctx)

        # Return commands in desired order, followed by any not in the list
        ordered = []
        for cmd in desired_order:
            if cmd in available_commands:
                ordered.append(cmd)

        # Add any commands not in our desired order (safety fallback)
        for cmd in available_commands:
            if cmd not in ordered:
                ordered.append(cmd)

        return ordered


def _load_data_source(data_source: str) -> Any:
    """
    Centralized data loading function for CLI that handles all supported data source types.

    This function provides a consistent way to load data across all CLI commands by leveraging
    the _process_data() utility function and adding support for pointblank dataset names.

    Parameters
    ----------
    data_source : str
        The data source which could be:
        - A pointblank dataset name (small_table, game_revenue, nycflights, global_sales, training_runs)
        - A GitHub URL pointing to a CSV or Parquet file
        - A database connection string (e.g., "duckdb:///path/to/file.ddb::table_name")
        - A CSV file path (string or Path object with .csv extension)
        - A Parquet file path, glob pattern, directory, or partitioned dataset

    Returns
    -------
    Any
        Loaded data as a DataFrame or other data object

    Raises
    ------
    ValueError
        If the pointblank dataset name is not recognized
    """
    # Check if it's a pointblank dataset name first
    if data_source in DATASET_NAMES:
        return pb.load_dataset(cast(Any, data_source))

    # Otherwise, use the centralized _process_data() function for all other data sources
    from pointblank.validate import _process_data

    return _process_data(data_source)


def _is_piped_data_source(data_source: str) -> bool:
    """Check if the data source is from a piped pb command."""
    return bool(
        data_source
        and ("pb_pipe_" in data_source)
        and (data_source.startswith("/var/folders/") or data_source.startswith("/tmp/"))
    )


def _format_cell_value(
    value: Any, is_row_number: bool = False, max_width: int = 50, num_columns: int = 10
) -> str:
    """Format a cell value for Rich table display, highlighting None/NA values in red.

    Args:
        value: The raw cell value from the dataframe
        is_row_number: Whether this is a row number column value
        max_width: Maximum character width for text truncation
        num_columns: Number of columns in the table (affects truncation aggressiveness)

    Returns:
        Formatted string with Rich markup for None/NA values or row numbers
    """
    # Special formatting for row numbers: never truncate them
    if is_row_number:
        return f"[dim]{value}[/dim]"

    # Check for actual None/null values (not string representations)
    if value is None:
        return "[red]None[/red]"

    # Check for pandas/numpy specific NA values
    try:
        import numpy as np
        import pandas as pd

        # Check for pandas NA
        if pd.isna(value):
            # If it's specifically numpy.nan, show as NaN
            if isinstance(value, float) and np.isnan(value):
                return "[red]NaN[/red]"
            # If it's pandas NA, show as NA
            elif str(type(value)).find("pandas") != -1:
                return "[red]NA[/red]"
            # Generic NA for other pandas missing values
            else:
                return "[red]NA[/red]"

    except (ImportError, TypeError, ValueError):  # pragma: no cover
        # If pandas/numpy not available, value not compatible, or ambiguous array
        pass

    # Check for empty strings (but only actual empty strings, not whitespace)
    if isinstance(value, str) and value == "":
        return "[red][/red]"  # Empty string shown as red empty space

    # Convert to string and apply intelligent truncation
    str_value = str(value)

    # Adjust max_width based on number of columns to prevent overly wide tables
    if num_columns > 15:
        adjusted_max_width = min(max_width, 30)  # Be more aggressive with many columns
    elif num_columns > 10:
        adjusted_max_width = min(max_width, 40)
    else:
        adjusted_max_width = max_width

    # Apply truncation if the string is too long
    if len(str_value) > adjusted_max_width:
        # For very long text, truncate more aggressively
        if len(str_value) > adjusted_max_width * 2:
            # For extremely long text, use a shorter truncation
            truncated = str_value[: adjusted_max_width // 2] + "…"
        else:
            # For moderately long text, use a more generous truncation
            truncated = str_value[: adjusted_max_width - 1] + "…"

        return escape(truncated)

    # (the value is escaped, so that brackets in it are shown rather than read as markup)
    return escape(str_value)


def _get_column_dtypes(df: Any, columns: list[str]) -> dict[str, str]:
    """Extract data types for columns and format them in a compact way.

    Args:
        df: The dataframe object
        columns: List of column names

    Returns:
        Dictionary mapping column names to formatted data type strings
    """
    dtypes_dict = {}

    try:
        if hasattr(df, "dtypes"):
            # Polars/Pandas style
            if hasattr(df.dtypes, "to_dict"):
                # Polars DataFrame dtypes
                raw_dtypes = df.dtypes.to_dict() if hasattr(df.dtypes, "to_dict") else {}
                for col in columns:
                    if col in raw_dtypes:
                        dtype_str = str(raw_dtypes[col])
                        # Convert to compact format similar to Polars glimpse()
                        dtypes_dict[col] = _format_dtype_compact(dtype_str)
                    else:
                        dtypes_dict[col] = "?"
            else:
                # Pandas DataFrame dtypes (Series-like)
                for i, col in enumerate(columns):
                    if i < len(df.dtypes):
                        dtype_str = str(
                            df.dtypes.iloc[i] if hasattr(df.dtypes, "iloc") else df.dtypes[i]
                        )
                        dtypes_dict[col] = _format_dtype_compact(dtype_str)
                    else:
                        dtypes_dict[col] = "?"
        elif hasattr(df, "schema"):
            # Other schema-based systems (e.g., Ibis)
            schema = df.schema
            if hasattr(schema, "to_dict"):  # pragma: no cover
                raw_dtypes = schema.to_dict()
                for col in columns:
                    if col in raw_dtypes:
                        dtypes_dict[col] = _format_dtype_compact(str(raw_dtypes[col]))
                    else:  # pragma: no cover
                        dtypes_dict[col] = "?"
            else:  # pragma: no cover
                for col in columns:
                    try:
                        dtype_str = str(getattr(schema, col, "Unknown"))
                        dtypes_dict[col] = _format_dtype_compact(dtype_str)
                    except Exception:  # pragma: no cover
                        dtypes_dict[col] = "?"
        else:
            # Fallback: no type information available
            for col in columns:
                dtypes_dict[col] = "?"

    except Exception:  # pragma: no cover
        # If any error occurs, fall back to unknown types
        for col in columns:
            dtypes_dict[col] = "?"

    return dtypes_dict


def _format_dtype_compact(dtype_str: str) -> str:
    """Format a data type string to a compact representation.

    Args:
        dtype_str: The raw data type string

    Returns:
        Compact formatted data type string
    """
    # Remove common prefixes and make compact
    dtype_str = dtype_str.lower()

    # Polars types
    if "utf8" in dtype_str or "string" in dtype_str:
        return "str"
    elif "int64" in dtype_str:
        return "i64"
    elif "int32" in dtype_str:
        return "i32"
    elif "float64" in dtype_str:
        return "f64"
    elif "float32" in dtype_str:
        return "f32"
    elif "boolean" in dtype_str or "bool" in dtype_str:
        return "bool"
    elif "datetime" in dtype_str:
        return "datetime"
    elif "date" in dtype_str and "datetime" not in dtype_str:
        return "date"
    elif "time" in dtype_str:
        return "time"

    # Pandas types
    elif "object" in dtype_str:
        return "obj"
    elif "category" in dtype_str:
        return "cat"

    # Generic fallbacks
    elif "int" in dtype_str:
        return "int"
    elif "float" in dtype_str:
        return "float"
    elif "str" in dtype_str:
        return "str"

    # Unknown or complex types: truncate if too long
    elif len(dtype_str) > 8:
        return dtype_str[:8] + "…"
    else:
        return dtype_str


def _format_units(n: int) -> str:
    """Format large numbers with K, M, B abbreviations for values above 10,000."""
    if n is None:
        return "—"
    if n >= 1000000000:  # Billions
        return f"{n / 1000000000:.1f}B"
    elif n >= 1000000:  # Millions
        return f"{n / 1000000:.1f}M"
    elif n >= 10000:  # Use K for 10,000 and above
        return f"{n / 1000:.0f}K"
    else:
        return str(n)


def _format_pass_fail(passed: int, total: int) -> str:
    """Format pass/fail counts with abbreviated numbers and fractions."""
    if passed is None or total is None or total == 0:
        return "—/—"

    # Calculate fraction
    fraction = passed / total

    # Format fraction with special handling for very small and very large values
    if fraction == 0.0:
        fraction_str = "0.00"
    elif fraction == 1.0:
        fraction_str = "1.00"
    elif fraction < 0.005:  # Less than 0.005 rounds to 0.00
        fraction_str = "<0.01"
    elif fraction > 0.995:  # Greater than 0.995 rounds to 1.00
        fraction_str = ">0.99"
    else:
        fraction_str = f"{fraction:.2f}"

    # Format absolute number with abbreviations
    absolute_str = _format_units(passed)

    return f"{absolute_str}/{fraction_str}"


def _rich_print_scan_table(
    scan_result: Any,
    data_source: str,
    source_type: str,
    table_type: str,
    total_rows: int | None = None,
    total_columns: int | None = None,
) -> None:
    """
    Display scan results as a Rich table in the terminal with statistical measures.

    Args:
        scan_result: The GT object from col_summary_tbl()
        data_source: Name of the data source being scanned
        source_type: Type of data source (e.g., "Pointblank dataset: small_table")
        table_type: Type of table (e.g., "polars.LazyFrame")
        total_rows: Total number of rows in the dataset
        total_columns: Total number of columns in the dataset
    """
    try:  # pragma: no cover
        import re

        import narwhals as nw
        from rich.box import SIMPLE_HEAD

        # Extract the underlying DataFrame from the GT object
        # The GT object has a _tbl_data attribute that contains the DataFrame
        gt_data = scan_result._tbl_data

        # Convert to Narwhals DataFrame for consistent handling
        nw_data = nw.from_native(gt_data)

        # Convert to dictionary for easier access
        data_dict = nw_data.to_dict(as_series=False)

        # Create main scan table with missing data table styling
        # Create a comprehensive title with data source, source type, and table type
        title_text = f"Column Summary / {source_type} / {table_type}"

        # Add dimensions subtitle in gray if available
        if total_rows is not None and total_columns is not None:
            title_text += f"\n[dim]{total_rows:,} rows / {total_columns} columns[/dim]"

        scan_table = Table(
            title=title_text,
            show_header=True,
            header_style="bold magenta",
            box=SIMPLE_HEAD,
            title_style="bold cyan",
            title_justify="left",
        )

        # Add columns with specific styling and appropriate widths
        scan_table.add_column("Column", style="cyan", no_wrap=True, width=20)
        scan_table.add_column("Type", style="yellow", no_wrap=True, width=10)
        scan_table.add_column(
            "NA", style="red", width=6, justify="right"
        )  # Adjusted for better formatting
        scan_table.add_column(
            "UQ", style="green", width=8, justify="right"
        )  # Adjusted for boolean values

        # Add statistical columns if they exist with appropriate widths
        stat_columns = []
        column_mapping = {
            "mean": ("Mean", "blue", 9),
            "std": ("SD", "blue", 9),
            "min": ("Min", "yellow", 9),
            "median": ("Med", "yellow", 9),
            "max": ("Max", "yellow", 9),
            "q_1": ("Q₁", "magenta", 8),
            "q_3": ("Q₃", "magenta", 9),
            "iqr": ("IQR", "magenta", 8),
        }

        for col_key, (display_name, color, width) in column_mapping.items():
            if col_key in data_dict:
                scan_table.add_column(display_name, style=color, width=width, justify="right")
                stat_columns.append(col_key)

        # Helper function to extract column name and type from HTML
        def extract_column_info(html_content: str) -> tuple[str, str]:
            """Extract column name and type from HTML formatted content."""
            # Extract column name from first div
            name_match = re.search(r"<div[^>]*>([^<]+)</div>", html_content)
            # (the name is HTML-escaped there, and is shown here as literal text, not Rich markup)
            column_name = escape(html.unescape(name_match.group(1))) if name_match else "Unknown"

            # Extract data type from second div (with gray color)
            type_match = re.search(r"<div[^>]*color: gray[^>]*>([^<]+)</div>", html_content)
            if type_match:
                data_type = type_match.group(1)
                # Convert to compact format using the existing function
                compact_type = _format_dtype_compact(data_type)
                data_type = compact_type
            else:
                data_type = "unknown"

            return column_name, data_type

        # Helper function to format values with improved number formatting
        def format_value(
            value: Any, is_missing: bool = False, is_unique: bool = False, max_width: int = 8
        ) -> str:
            """Format values for display with smart number formatting and HTML cleanup."""
            if value is None or (isinstance(value, str) and value.strip() == ""):
                return "[dim]—[/dim]"

            # Handle missing values indicator
            if is_missing and str(value) == "0":
                return "[green]●[/green]"  # No missing values

            # Clean up HTML formatting from the raw data
            str_val = str(value)

            # Handle multi-line values with <br> tags FIRST: take the first line (absolute number)
            if "<br>" in str_val:
                str_val = str_val.split("<br>")[0].strip()
                # For unique values, we want just the integer part
                if is_unique:
                    try:
                        # Try to extract just the integer part for unique counts
                        num_val = float(str_val)
                        return str(int(num_val))
                    except (ValueError, TypeError):
                        pass

            # Now handle HTML content (especially from boolean unique values)
            if "<" in str_val and ">" in str_val:
                # Remove HTML tags completely for cleaner display
                str_val = re.sub(r"<[^>]+>", "", str_val).strip()
                # Clean up extra whitespace
                str_val = re.sub(r"\s+", " ", str_val).strip()

            # Handle values like "2<.01": extract the first number
            if "<" in str_val and not (str_val.startswith("<") and str_val.endswith(">")):
                # Extract number before the < symbol
                before_lt = str_val.split("<")[0].strip()
                if before_lt and before_lt.replace(".", "").replace("-", "").isdigit():
                    str_val = before_lt

            # Handle boolean unique values like "T0.62F0.38": extract the more readable format
            if re.match(r"^[TF]\d+\.\d+[TF]\d+\.\d+$", str_val):
                # Extract T and F values
                t_match = re.search(r"T(\d+\.\d+)", str_val)
                f_match = re.search(r"F(\d+\.\d+)", str_val)
                if t_match and f_match:
                    t_val = float(t_match.group(1))
                    f_val = float(f_match.group(1))
                    # Show as "T0.62F0.38" but truncated if needed
                    formatted = f"T{t_val:.2f}F{f_val:.2f}"
                    if len(formatted) > max_width:
                        # Truncate to fit, showing dominant value
                        if t_val > f_val:
                            return f"T{t_val:.1f}"
                        else:
                            return f"F{f_val:.1f}"
                    return formatted

            # Try to parse as a number for better formatting
            try:
                # Try to convert to float first
                num_val = float(str_val)

                # Handle special cases
                if not math.isfinite(num_val):
                    # NaN and infinite values can't be rounded or scaled, so show them as they are
                    return str_val
                elif num_val == 0:
                    return "0"
                elif abs(num_val) == int(abs(num_val)) and abs(num_val) < 10000:
                    # Simple integers under 10000
                    return str(int(num_val))
                elif abs(num_val) >= 10000000 and abs(num_val) < 100000000:
                    # Likely dates in YYYYMMDD format: format as date-like
                    int_val = int(num_val)
                    if 19000101 <= int_val <= 29991231:  # Reasonable date range
                        str_date = str(int_val)
                        if len(str_date) == 8:
                            return (
                                f"{str_date[:4]}-{str_date[4:6]}-{str_date[6:]}"[: max_width - 1]
                                + "…"
                            )
                    # Otherwise treat as large number
                    return f"{num_val / 1000000:.1f}M"
                elif abs(num_val) >= 1000000:
                    # Large numbers: use scientific notation or M/k notation

                    if abs(num_val) >= 1000000000:
                        return f"{num_val:.1e}"
                    else:
                        return f"{num_val / 1000000:.1f}M"
                elif abs(num_val) >= 10000:
                    # Numbers >= 10k: use compact notation
                    return f"{num_val / 1000:.1f}k"
                elif abs(num_val) >= 100:
                    # Numbers 100-9999: show with minimal decimals
                    return f"{num_val:.1f}"
                elif abs(num_val) >= 10:
                    # Numbers 10-99: show with one decimal
                    return f"{num_val:.1f}"
                elif abs(num_val) >= 1:
                    # Numbers 1-9: show with two decimals
                    return f"{num_val:.2f}"
                elif abs(num_val) >= 0.01:
                    # Small numbers: show with appropriate precision
                    return f"{num_val:.2f}"
                else:
                    # Very small numbers: use scientific notation

                    return f"{num_val:.1e}"

            except (ValueError, TypeError):
                # Not a number, handle as string
                pass

            # Handle date/datetime strings: show abbreviated format
            if len(str_val) > 10 and any(char in str_val for char in ["-", "/", ":"]):
                # Likely a date/datetime, show abbreviated
                if len(str_val) > max_width:
                    return str_val[: max_width - 1] + "…"

            # General string truncation with ellipsis
            if len(str_val) > max_width:
                return str_val[: max_width - 1] + "…"

            return str_val

        # Populate table rows
        num_rows = len(data_dict["colname"])
        for i in range(num_rows):
            row_data = []

            # Column name and type from HTML content
            colname_html = data_dict["colname"][i]
            column_name, data_type = extract_column_info(colname_html)
            row_data.append(column_name)
            row_data.append(data_type)

            # Missing values (NA)
            missing_val = data_dict.get("n_missing", [None] * num_rows)[i]
            row_data.append(format_value(missing_val, is_missing=True, max_width=6))

            # Unique values (UQ)
            unique_val = data_dict.get("n_unique", [None] * num_rows)[i]
            row_data.append(format_value(unique_val, is_unique=True, max_width=8))

            # Statistical columns
            for stat_col in stat_columns:
                stat_val = data_dict.get(stat_col, [None] * num_rows)[i]
                # Use appropriate width based on column type
                if stat_col in ["q_1", "iqr"]:
                    width = 8
                elif stat_col in ["mean", "std", "min", "median", "max", "q_3"]:
                    width = 9
                else:
                    width = 8
                row_data.append(format_value(stat_val, max_width=width))

            scan_table.add_row(*row_data)

        # Display the results
        console.print()
        console.print(scan_table)

    except Exception as e:  # pragma: no cover
        # Fallback to simple message if table creation fails
        console.print(f"[yellow]Scan results available for {data_source}[/yellow]")
        console.print(f"[red]Error displaying table: {str(e)}[/red]")


def _rich_print_gt_table(
    gt_table: Any, preview_info: dict | None = None, show_summary: bool = True
) -> None:
    """Convert a GT table to Rich table and display it in the terminal.

    Args:
        gt_table: The GT table object to display
        preview_info: Optional dict with preview context info:
            - total_rows: Total rows in the dataset
            - total_columns: Total columns in the dataset
            - head_rows: Number of head rows shown
            - tail_rows: Number of tail rows shown
            - is_complete: Whether the entire dataset is shown
            - source_type: Type of data source (e.g., "External source: worldcities_new.csv")
            - table_type: Type of table (e.g., "polars")
        show_summary: Whether to show the row count summary at the bottom
    """
    try:
        # Try to extract the underlying data from the GT table
        df = None

        # Great Tables stores the original data in different places depending on how it was created
        # Let's try multiple approaches to get the data
        if hasattr(gt_table, "_tbl_data") and gt_table._tbl_data is not None:
            df = gt_table._tbl_data
        elif (
            hasattr(gt_table, "_body")
            and hasattr(gt_table._body, "body")
            and gt_table._body.body is not None
        ):
            df = gt_table._body.body
        elif hasattr(gt_table, "_data") and gt_table._data is not None:
            df = gt_table._data
        elif hasattr(gt_table, "data") and gt_table.data is not None:
            df = gt_table.data

        if df is not None:
            # Create a Rich table with horizontal lines
            from rich.box import SIMPLE_HEAD

            # Create enhanced title if preview_info contains metadata
            table_title = None
            if preview_info and "source_type" in preview_info and "table_type" in preview_info:
                source_type = preview_info["source_type"]
                table_type = preview_info["table_type"]
                table_title = f"Data Preview / {source_type} / {table_type}"

                # Add dimensions subtitle in gray if available
                total_rows = preview_info.get("total_rows")
                total_columns = preview_info.get("total_columns")
                if total_rows is not None and total_columns is not None:
                    table_title += f"\n[dim]{total_rows:,} rows / {total_columns} columns[/dim]"

            rich_table = Table(
                title=table_title,
                show_header=True,
                header_style="bold magenta",
                box=SIMPLE_HEAD,
                title_style="bold cyan",
                title_justify="left",
            )

            # Get column names
            columns = []
            if hasattr(df, "columns"):
                columns = list(df.columns)
            elif hasattr(df, "schema"):  # pragma: no cover
                columns = list(df.schema.names)
            elif hasattr(df, "column_names"):  # pragma: no cover
                columns = list(df.column_names)

            if not columns:  # pragma: no cover
                # Fallback: try to determine columns from first row
                try:
                    if hasattr(df, "to_dicts") and len(df) > 0:
                        first_dict = df.to_dicts()[0]
                        columns = list(first_dict.keys())
                    elif hasattr(df, "to_dict") and len(df) > 0:
                        first_dict = df.to_dict("records")[0]
                        columns = list(first_dict.keys())
                except Exception:  # pragma: no cover
                    columns = [f"Column {i + 1}" for i in range(10)]  # Default fallback

            # Add columns to Rich table
            # Handle wide tables by limiting columns displayed
            max_terminal_cols = 15  # Reasonable limit for terminal display

            # Get terminal width to adjust column behavior
            try:
                terminal_width = console.size.width
                # Estimate max column width based on terminal size and number of columns
                if len(columns) <= 5:
                    max_col_width = min(60, terminal_width // 4)
                elif len(columns) <= 10:
                    max_col_width = min(40, terminal_width // 6)
                else:
                    max_col_width = min(30, terminal_width // 8)
            except Exception:  # pragma: no cover
                # Fallback if we can't get terminal width
                max_col_width = 40 if len(columns) <= 10 else 25

            if len(columns) > max_terminal_cols:
                # For wide tables, show first few, middle indicator, and last few columns
                first_cols = 7
                last_cols = 7

                display_columns = columns[:first_cols] + ["...more..."] + columns[-last_cols:]

                console.print(
                    f"\n[yellow]⚠ Table has {len(columns)} columns. Showing first {first_cols} and last {last_cols} columns.[/yellow]"
                )
                console.print("[dim]Use --columns to specify which columns to display.[/dim]")
                console.print(
                    f"[dim]Full column list: {', '.join(columns[:5])}...{', '.join(columns[-5:])}[/dim]\n"
                )
            else:
                display_columns = columns

            # Get data types for columns
            dtypes_dict = _get_column_dtypes(df, columns)

            # Calculate row number column width if needed
            row_num_width = 6  # Default width
            if "_row_num_" in columns:
                try:
                    # Get the maximum row number to calculate appropriate width
                    if hasattr(df, "to_dicts"):
                        data_dict = df.to_dicts()
                        if data_dict:
                            row_nums = [row.get("_row_num_", 0) for row in data_dict]
                            max_row_num = max(row_nums) if row_nums else 0
                            row_num_width = max(len(str(max_row_num)) + 1, 6)  # +1 for padding
                    elif hasattr(df, "to_dict"):
                        data_dict = df.to_dict("records")
                        if data_dict:
                            row_nums = [row.get("_row_num_", 0) for row in data_dict]
                            max_row_num = max(row_nums) if row_nums else 0
                            row_num_width = max(len(str(max_row_num)) + 1, 6)  # +1 for padding
                except Exception:  # pragma: no cover
                    # If we can't determine max row number, use default
                    row_num_width = 8  # Slightly larger default for safety

            for i, col in enumerate(display_columns):
                if col == "...more...":
                    # Add a special indicator column
                    rich_table.add_column("···", style="dim", width=3, no_wrap=True)
                else:
                    # Handle row number column specially
                    if col == "_row_num_":
                        # Row numbers get no header, right alignment, and dim gray style
                        # Use dynamic width to prevent truncation
                        rich_table.add_column(
                            "", style="dim", justify="right", no_wrap=True, width=row_num_width
                        )
                    else:
                        # (names and dtypes are escaped, so that brackets in them aren't markup)
                        display_col = escape(str(col))

                        # Get data type for this column (if available)
                        if col in dtypes_dict:
                            dtype_display = escape(f"<{dtypes_dict[col]}>")
                            # Create header with column name and data type
                            header_text = f"{display_col}\n[dim yellow]{dtype_display}[/dim yellow]"
                        else:
                            header_text = display_col  # pragma: no cover

                        rich_table.add_column(
                            header_text,
                            style="cyan",
                            no_wrap=False,
                            overflow="ellipsis",
                            max_width=max_col_width,
                        )

            # Convert data to list of rows
            rows = []
            try:
                if hasattr(df, "to_dicts"):
                    # Polars interface
                    data_dict = df.to_dicts()
                    if len(columns) > max_terminal_cols:
                        # For wide tables, extract only the displayed columns
                        display_data_columns = (
                            columns[:7] + columns[-7:]
                        )  # Skip the "...more..." placeholder
                        rows = [
                            [
                                _format_cell_value(
                                    row.get(col, ""),
                                    is_row_number=(col == "_row_num_"),
                                    max_width=max_col_width,
                                    num_columns=len(columns),
                                )
                                for col in display_data_columns
                            ]
                            for row in data_dict
                        ]
                        # Add the "..." column in the middle
                        for i, row in enumerate(rows):
                            rows[i] = row[:7] + ["···"] + row[7:]
                    else:
                        rows = [
                            [
                                _format_cell_value(
                                    row.get(col, ""),
                                    is_row_number=(col == "_row_num_"),
                                    max_width=max_col_width,
                                    num_columns=len(columns),
                                )
                                for col in columns
                            ]
                            for row in data_dict
                        ]
                elif hasattr(df, "to_dict"):  # pragma: no cover
                    # Pandas-like interface
                    data_dict = df.to_dict("records")
                    if len(columns) > max_terminal_cols:
                        # For wide tables, extract only the displayed columns
                        display_data_columns = columns[:7] + columns[-7:]
                        rows = [
                            [
                                _format_cell_value(
                                    row.get(col, ""),
                                    is_row_number=(col == "_row_num_"),
                                    max_width=max_col_width,
                                    num_columns=len(columns),
                                )
                                for col in display_data_columns
                            ]
                            for row in data_dict
                        ]
                        # Add the "..." column in the middle
                        for i, row in enumerate(rows):
                            rows[i] = row[:7] + ["···"] + row[7:]
                    else:
                        rows = [
                            [
                                _format_cell_value(
                                    row.get(col, ""),
                                    is_row_number=(col == "_row_num_"),
                                    max_width=max_col_width,
                                    num_columns=len(columns),
                                )
                                for col in columns
                            ]
                            for row in data_dict
                        ]
                elif hasattr(df, "iter_rows"):  # pragma: no cover
                    # Polars lazy frame
                    rows = [
                        [
                            _format_cell_value(
                                val,
                                is_row_number=(i == 0 and columns[0] == "_row_num_"),
                                max_width=max_col_width,
                                num_columns=len(columns),
                            )
                            for i, val in enumerate(row)
                        ]
                        for row in df.iter_rows()
                    ]
                elif hasattr(df, "__iter__"):  # pragma: no cover
                    # Try to iterate directly
                    rows = [
                        [
                            _format_cell_value(
                                val,
                                is_row_number=(i == 0 and columns[0] == "_row_num_"),
                                max_width=max_col_width,
                                num_columns=len(columns),
                            )
                            for i, val in enumerate(row)
                        ]
                        for row in df
                    ]
                else:
                    rows = [["Could not extract data from this format"]]  # pragma: no cover
            except Exception as e:
                rows = [[f"Error extracting data: {e}"]]  # pragma: no cover

            # Add rows to Rich table with separator between head and tail
            max_rows = 50  # Reasonable limit for terminal display

            # Get preview info to determine head/tail separation
            head_rows_count = 0
            tail_rows_count = 0
            total_dataset_rows = 0

            if preview_info:
                head_rows_count = preview_info.get("head_rows", 0)
                tail_rows_count = preview_info.get("tail_rows", 0)
                total_dataset_rows = preview_info.get("total_rows", len(rows))
                is_complete = preview_info.get("is_complete", False)
            else:
                # Fallback: assume all rows are shown
                is_complete = True

            # Add rows with optional separator
            for i, row in enumerate(rows[:max_rows]):
                try:
                    # Add separator between head and tail rows
                    if (
                        not is_complete
                        and head_rows_count > 0
                        and tail_rows_count > 0
                        and i == head_rows_count
                    ):
                        # Add a visual separator row with dashes
                        separator_row = [
                            "─" * 3 if col != "_row_num_" else "⋮"
                            for col in (
                                display_columns if "display_columns" in locals() else columns
                            )
                        ]
                        rich_table.add_row(*separator_row, style="dim")

                    rich_table.add_row(*row)
                except Exception as e:  # pragma: no cover
                    # If there's an issue with row data, show error
                    rich_table.add_row(*[f"Error: {e}" for _ in columns])  # pragma: no cover
                    break  # pragma: no cover

            # Show the table
            console.print()
            console.print(rich_table)

            # Show summary info (conditionally)
            if show_summary:
                total_rows = len(rows)

                # Use preview info if available, otherwise fall back to old logic
                if preview_info:
                    total_dataset_rows = preview_info.get("total_rows", total_rows)
                    head_rows = preview_info.get("head_rows", 0)
                    tail_rows = preview_info.get("tail_rows", 0)
                    is_complete = preview_info.get("is_complete", False)

                    if is_complete:
                        console.print(f"\n[dim]Showing all {total_rows} rows.[/dim]")
                    elif head_rows > 0 and tail_rows > 0:
                        console.print(
                            f"\n[dim]Showing first {head_rows} and last {tail_rows} rows from {total_dataset_rows:,} total rows.[/dim]"
                        )
                    elif head_rows > 0:
                        console.print(
                            f"\n[dim]Showing first {head_rows} rows from {total_dataset_rows:,} total rows.[/dim]"
                        )
                    elif tail_rows > 0:
                        console.print(
                            f"\n[dim]Showing last {tail_rows} rows from {total_dataset_rows:,} total rows.[/dim]"
                        )
                    else:
                        # Fallback for other cases
                        console.print(
                            f"\n[dim]Showing {total_rows} rows from {total_dataset_rows:,} total rows.[/dim]"
                        )
                else:
                    # Original logic as fallback
                    max_rows = 50  # This should match the limit used above
                    if total_rows > max_rows:
                        console.print(
                            f"\n[dim]Showing first {max_rows} of {total_rows} rows. Use --output-html to see all data.[/dim]"
                        )
                    else:
                        console.print(f"\n[dim]Showing all {total_rows} rows.[/dim]")

        else:
            # If we can't extract data, show the success message
            console.print(
                Panel(
                    "[green]✓[/green] Table rendered successfully. "
                    "Use --output-html to save the full interactive report.",
                    title="Table Preview",
                    border_style="green",
                )
            )

    except Exception as e:  # pragma: no cover
        console.print(f"[red]Error rendering table:[/red] {e}")
        console.print(
            f"[dim]GT table type: {type(gt_table) if 'gt_table' in locals() else 'undefined'}[/dim]"
        )

        # Fallback: show the success message
        console.print(
            Panel(
                "[green]✓[/green] Table rendered successfully. "
                "Use --output-html to save the full interactive report.",
                title="Table Preview",
                border_style="green",
            )
        )


def _step_note_text(step: Any) -> str | None:
    """Return the plain-text form of a step's first note, or None if it has no notes."""
    notes = getattr(step, "notes", None)
    if not isinstance(notes, dict):
        return None
    for note in notes.values():
        if isinstance(note, dict) and note.get("text"):
            return note["text"]
    return None


def _level_is_set(thresholds: Any, level: str) -> bool:
    # A level is set by a fixed threshold or by a rise in the thresholds' `trend()`
    if getattr(thresholds, level, None) is not None:
        return True
    trend = getattr(thresholds, "trend", None)
    return trend is not None and getattr(trend, level, None) is not None


def _display_validation_summary(validation: Any) -> None:
    """Display a validation summary in a compact Rich table format."""
    try:
        # Try to get the summary from the validation report
        if hasattr(validation, "validation_info") and validation.validation_info is not None:
            # Use the validation_info to create a summary
            info = validation.validation_info
            n_steps = len(info)

            # Steps that couldn't be evaluated and inactive steps have no test units, so
            # they're counted separately rather than as passing
            eval_error_steps = [step for step in info if step.eval_error]
            n_eval_error = len(eval_error_steps)
            n_inactive = sum(1 for step in info if not step.eval_error and not step.active)
            evaluated = [step for step in info if step.active and not step.eval_error]
            n_evaluated = len(evaluated)

            # Count steps based on their threshold status
            n_passed = sum(
                1 for step in evaluated if not step.warning and not step.error and not step.critical
            )
            n_all_passed = sum(1 for step in evaluated if step.all_passed)

            # Calculate severity counts
            n_warning = sum(1 for step in info if step.warning)
            n_error = sum(1 for step in info if step.error)
            n_critical = sum(1 for step in info if step.critical)

            # Determine highest severity and its color
            if n_critical > 0:
                highest_severity = "critical"
                severity_color = "red"
            elif n_error > 0:
                highest_severity = "error"
                severity_color = "yellow"
            elif n_warning > 0:
                highest_severity = "warning"
                severity_color = "bright_black"  # gray
            elif n_eval_error > 0:
                # No threshold was exceeded, but some steps couldn't be checked at all
                highest_severity = "incomplete"
                severity_color = "red"
            elif n_all_passed == n_evaluated:
                # All steps passed AND all steps had 100% pass rate
                highest_severity = "all passed"
                severity_color = "bold green"
            else:
                # Steps passed (no threshold exceedances) but some had failing test units
                highest_severity = "passed"
                severity_color = "green"

            # Create compact summary header
            # Format: Steps: 6 / P: 3 (3 AP) / W: 3 / E: 0 / C: 0 / warning
            # (with "/ Not evaluated: k" and "/ Inactive: m" added only when nonzero)
            summary_header = (
                f"Steps: {n_steps} / P: {n_passed} ({n_all_passed} AP) / "
                f"W: {n_warning} / E: {n_error} / C: {n_critical} / "
            )
            if n_eval_error > 0:
                summary_header += f"Not evaluated: {n_eval_error} / "
            if n_inactive > 0:
                summary_header += f"Inactive: {n_inactive} / "
            summary_header += f"[{severity_color}]{highest_severity}[/{severity_color}]"

            # Print the report title and summary
            console.print()
            console.print("[blue]Validation Report[/blue]")
            console.print(f"[white]{summary_header}[/white]")

            # Display step details
            if n_steps > 0:
                from rich.box import SIMPLE_HEAD

                steps_table = Table(
                    show_header=True,
                    header_style="bold cyan",
                    box=SIMPLE_HEAD,
                )
                steps_table.add_column("", style="dim")
                steps_table.add_column("Step", style="white")
                steps_table.add_column("Column", style="cyan")
                steps_table.add_column("Values", style="yellow")
                steps_table.add_column("Units", style="blue")
                steps_table.add_column("Pass", style="green")
                steps_table.add_column("Fail", style="red")
                steps_table.add_column("W", style="bright_black")
                steps_table.add_column("E", style="yellow")
                steps_table.add_column("C", style="red")
                steps_table.add_column("Ext", style="blue", justify="center")

                for step in info:
                    # Extract values information for the Values column
                    values_str = "—"  # Default to em dash if no values

                    # Handle different validation types
                    if step.assertion_type == "col_schema_match":
                        values_str = "—"  # pragma: no cover
                    elif step.assertion_type == "col_vals_between":
                        # For between validations, try to get left and right bounds
                        if (
                            hasattr(step, "left")
                            and hasattr(step, "right")
                            and step.left is not None
                            and step.right is not None
                        ):
                            values_str = f"[{step.left}, {step.right}]"
                        elif hasattr(step, "values") and step.values is not None:
                            if isinstance(step.values, (list, tuple)) and len(step.values) >= 2:
                                values_str = f"[{step.values[0]}, {step.values[1]}]"
                            else:
                                values_str = str(step.values)
                    elif step.assertion_type in [
                        "row_count_match",
                        "col_count_match",
                    ]:  # pragma: no cover
                        # For count match validations, extract the 'count' value from the dictionary
                        if hasattr(step, "values") and step.values is not None:  # pragma: no cover
                            if (
                                isinstance(step.values, dict) and "count" in step.values
                            ):  # pragma: no cover
                                values_str = str(step.values["count"])  # pragma: no cover
                            else:  # pragma: no cover
                                values_str = str(step.values)  # pragma: no cover
                        else:  # pragma: no cover
                            values_str = "—"  # pragma: no cover
                    elif step.assertion_type in ["col_vals_expr", "conjointly"]:
                        values_str = "COLUMN EXPR"  # pragma: no cover
                    elif step.assertion_type == "col_vals_sql":
                        # The condition on one line (escaped, as `[` starts Rich markup)
                        from rich.markup import escape as escape_markup

                        from pointblank._interrogation import _sql_on_one_line

                        values_str = escape_markup(_sql_on_one_line(str(step.values)))
                    elif step.assertion_type == "specially":
                        values_str = "EXPR"  # pragma: no cover
                    elif hasattr(step, "values") and step.values is not None:
                        if isinstance(step.values, (list, tuple)):
                            if len(step.values) <= 3:
                                values_str = ", ".join(str(v) for v in step.values)
                            else:  # pragma: no cover
                                values_str = f"{', '.join(str(v) for v in step.values[:3])}..."  # pragma: no cover
                        else:
                            values_str = str(step.values)
                    elif hasattr(step, "value") and step.value is not None:
                        values_str = str(step.value)
                    elif hasattr(step, "set") and step.set is not None:  # pragma: no cover
                        if isinstance(step.set, (list, tuple)):  # pragma: no cover
                            if len(step.set) <= 3:  # pragma: no cover
                                values_str = ", ".join(str(v) for v in step.set)  # pragma: no cover
                            else:  # pragma: no cover
                                values_str = f"{', '.join(str(v) for v in step.set[:3])}..."  # pragma: no cover
                        else:  # pragma: no cover
                            values_str = str(step.set)  # pragma: no cover

                    # Determine threshold status for W, E, C columns
                    # Check if thresholds are set and whether they were exceeded

                    # Warning threshold
                    if (
                        hasattr(step, "thresholds")
                        and step.thresholds
                        and hasattr(step.thresholds, "warning")
                        and _level_is_set(step.thresholds, "warning")
                    ):
                        w_status = (  # pragma: no cover
                            "[bright_black]●[/bright_black]"  # pragma: no cover
                            if step.warning  # pragma: no cover
                            else "[bright_black]○[/bright_black]"  # pragma: no cover
                        )
                    else:
                        w_status = "—"

                    # Error threshold
                    if (
                        hasattr(step, "thresholds")
                        and step.thresholds
                        and hasattr(step.thresholds, "error")
                        and _level_is_set(step.thresholds, "error")
                    ):
                        e_status = "[yellow]●[/yellow]" if step.error else "[yellow]○[/yellow]"
                    else:
                        e_status = "—"

                    # Critical threshold
                    if (
                        hasattr(step, "thresholds")
                        and step.thresholds
                        and hasattr(step.thresholds, "critical")
                        and _level_is_set(step.thresholds, "critical")
                    ):
                        c_status = "[red]●[/red]" if step.critical else "[red]○[/red]"
                    else:
                        c_status = "—"

                    # Extract status, here we check if the step has any extract data
                    if (
                        hasattr(step, "extract")
                        and step.extract is not None
                        and hasattr(step.extract, "__len__")
                        and len(step.extract) > 0
                    ):
                        ext_status = "[blue]✓[/blue]"
                    else:
                        ext_status = "[bright_black]—[/bright_black]"

                    # A step with no test units (inactive or not evaluable) shows dashes
                    # instead of counts, and inactive steps are dimmed
                    if step.active and not step.eval_error:
                        units_str = _format_units(step.n)
                        pass_str = _format_pass_fail(step.n_passed, step.n)
                        fail_str = _format_pass_fail(step.n_failed, step.n)
                        row_style = None
                    else:
                        units_str = "—"
                        pass_str = "—/—"
                        fail_str = "—/—"
                        row_style = None if step.eval_error else "dim"

                    steps_table.add_row(
                        str(step.i),
                        step.assertion_type,
                        str(step.column) if step.column else "—",
                        values_str,
                        units_str,
                        pass_str,
                        fail_str,
                        w_status,
                        e_status,
                        c_status,
                        ext_status,
                        style=row_style,
                    )

                console.print(steps_table)

                # Say why each step that couldn't be evaluated was left out
                from rich.markup import escape

                for step in eval_error_steps:
                    reason = _step_note_text(step)
                    message = f"[red]✗ Step {step.i} couldn't be evaluated[/red]"
                    if reason:
                        message += f": {escape(reason)}"
                    console.print(message)

            # Display status with appropriate color
            if highest_severity == "all passed":
                console.print(
                    Panel(
                        "[green]✓ All validations passed![/green]",
                        border_style="green",
                        expand=False,
                    )
                )
            elif highest_severity == "passed":
                console.print(
                    Panel(
                        "[dim green]⚠ Some steps had failing test units[/dim green]",
                        border_style="dim green",
                        expand=False,
                    )
                )
            elif highest_severity == "incomplete":
                plural = "step" if n_eval_error == 1 else "steps"
                console.print(
                    Panel(
                        f"[red]✗ Validation incomplete: {n_eval_error} {plural} couldn't be "
                        "evaluated[/red]",
                        border_style="red",
                        expand=False,
                    )
                )
            elif highest_severity in ["warning", "error", "critical"]:
                if highest_severity == "warning":
                    color = "bright_black"  # gray
                elif highest_severity == "error":
                    color = "yellow"
                else:  # critical
                    color = "red"
                console.print(
                    Panel(
                        f"[{color}]✗ Validation failed with {highest_severity} severity[/{color}]",
                        border_style=color,
                        expand=False,
                    )
                )
        else:
            console.print("[yellow]Validation object does not contain validation results.[/yellow]")

    except Exception as e:  # pragma: no cover
        console.print(f"[red]Error displaying validation summary:[/red] {e}")  # pragma: no cover
        import traceback  # pragma: no cover

        console.print(f"[dim]{traceback.format_exc()}[/dim]")  # pragma: no cover


@click.group(cls=OrderedGroup)
@click.version_option(pb.__version__, "-v", "--version", prog_name="pb")
@click.help_option("-h", "--help")
def cli() -> None:
    """
    Pointblank CLI: Data validation and quality tools for data engineers.

    Use this CLI to validate data quality, explore datasets, and generate comprehensive
    reports for CSV, Parquet, and database sources. Suitable for data pipelines, ETL
    validation, and exploratory data analysis from the command line.

    Quick Examples:

    \b
      pb preview data.csv              Preview your data
      pb scan data.csv                 Generate data profile
      pb validate data.csv             Run basic validation

    Use pb COMMAND --help for detailed help on any command.
    """
    pass


@cli.command()
@click.argument("data_source", type=str, required=False)
def info(data_source: str | None) -> None:
    """
    Display information about a data source.

    Shows table type, dimensions, column names, and data types.

    DATA_SOURCE can be:

    \b
    - CSV file path (e.g., data.csv)
    - Parquet file path or pattern (e.g., data.parquet, data/*.parquet)
    - GitHub URL to CSV/Parquet (e.g., https://github.com/user/repo/blob/main/data.csv)
    - Database connection string (e.g., duckdb:///path/to/db.ddb::table_name)
    - Dataset name from pointblank (small_table, game_revenue, nycflights, global_sales, training_runs)
    """
    try:
        # Handle missing data_source with concise help
        if data_source is None:
            _show_concise_help("info", None)
            return

        with console.status("[bold green]Loading data..."):
            # Load the data source using the centralized function
            data = _load_data_source(data_source)

            # Get table information
            tbl_type = _get_tbl_type(data)
            row_count = pb.get_row_count(data)
            col_count = pb.get_column_count(data)

            # Import the box style
            from rich.box import SIMPLE_HEAD

            # Create info table
            info_table = Table(
                title="Data Source Information",
                show_header=True,
                header_style="bold magenta",
                box=SIMPLE_HEAD,
                title_style="bold cyan",
                title_justify="left",
            )
            info_table.add_column("Property", style="cyan", no_wrap=True)
            info_table.add_column("Value", style="green")

            info_table.add_row("Source", data_source)
            info_table.add_row("Table Type", tbl_type)
            info_table.add_row("Rows", f"{row_count:,}")
            info_table.add_row("Columns", f"{col_count:,}")

            console.print()
            console.print(info_table)

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


@cli.command()
@click.argument("data_source", type=str, required=False)
@click.option("--columns", help="Comma-separated list of columns to display")
@click.option("--col-range", help="Column range like '1:10' or '5:' or ':15' (1-based indexing)")
@click.option("--col-first", type=int, help="Show first N columns")
@click.option("--col-last", type=int, help="Show last N columns")
@click.option("--head", default=5, help="Number of rows from the top (default: 5)")
@click.option("--tail", default=5, help="Number of rows from the bottom (default: 5)")
@click.option("--limit", default=50, help="Maximum total rows to display (default: 50)")
@click.option("--no-row-numbers", is_flag=True, help="Hide row numbers")
@click.option("--max-col-width", default=250, help="Maximum column width in pixels (default: 250)")
@click.option("--min-table-width", default=500, help="Minimum table width in pixels (default: 500)")
@click.option("--no-header", is_flag=True, help="Hide table header")
@click.option("--output-html", type=click.Path(), help="Save HTML output to file")
def preview(
    data_source: str | None,
    columns: str | None,
    col_range: str | None,
    col_first: int | None,
    col_last: int | None,
    head: int,
    tail: int,
    limit: int,
    no_row_numbers: bool,
    max_col_width: int,
    min_table_width: int,
    no_header: bool,
    output_html: str | None,
) -> None:
    """
    Preview a data table showing head and tail rows.

    DATA_SOURCE can be:

    \b
    - CSV file path (e.g., data.csv)
    - Parquet file path or pattern (e.g., data.parquet, data/*.parquet)
    - GitHub URL to CSV/Parquet (e.g., https://github.com/user/repo/blob/main/data.csv)
    - Database connection string (e.g., duckdb:///path/to/db.ddb::table_name)
    - Dataset name from pointblank (small_table, game_revenue, nycflights, global_sales, training_runs)
    - Piped data from pb pl command

    COLUMN SELECTION OPTIONS:

    For tables with many columns, use these options to control which columns are displayed:

    \b
    - --columns: Specify exact columns (--columns "name,age,email")
    - --col-range: Select column range (--col-range "1:10", --col-range "5:", --col-range ":15")
    - --col-first: Show first N columns (--col-first 5)
    - --col-last: Show last N columns (--col-last 3)

    Tables with >15 columns automatically show first 7 and last 7 columns with indicators.
    """
    try:
        # Handle piped input
        if data_source is None:
            if not sys.stdin.isatty():  # pragma: no cover
                # Data is being piped in - read the file path from stdin
                piped_input = sys.stdin.read().strip()  # pragma: no cover
                if piped_input:  # pragma: no cover
                    data_source = piped_input  # pragma: no cover

                    # Determine the format from the file extension
                    if piped_input.endswith(".parquet"):  # pragma: no cover
                        format_type = "Parquet"  # pragma: no cover
                    elif piped_input.endswith(".csv"):  # pragma: no cover
                        format_type = "CSV"  # pragma: no cover
                    else:  # pragma: no cover
                        format_type = "unknown"  # pragma: no cover

                    console.print(
                        f"[dim]Using piped data source in {format_type} format.[/dim]"
                    )  # pragma: no cover
                else:  # pragma: no cover
                    console.print("[red]Error:[/red] No data provided via pipe")  # pragma: no cover
                    sys.exit(1)  # pragma: no cover
            else:
                # Show concise help and exit
                _show_concise_help("preview", None)
                return

        with console.status("[bold green]Loading data..."):
            # Load the data source using the centralized function
            data = _load_data_source(data_source)

            # Check if this is a piped data source and create friendly display name
            is_piped_data = _is_piped_data_source(data_source)

            if is_piped_data:
                if data_source.endswith(".parquet"):
                    display_source = "Parquet file via `pb pl`"
                elif data_source.endswith(".csv"):
                    display_source = "CSV file via `pb pl`"
                else:
                    display_source = "File via `pb pl`"
                console.print(
                    f"[green]✓[/green] Loaded data source: {display_source} ({data_source})"
                )
            else:
                console.print(f"[green]✓[/green] Loaded data source: {data_source}")

        # Parse columns if provided
        columns_list = None
        if columns:
            columns_list = [col.strip() for col in columns.split(",")]

            # If data has _row_num_ and it's not explicitly included, add it at the beginning
            try:
                # Data is already processed, just use it directly
                processed_data = data

                # Get column names from the processed data
                all_columns = []
                if hasattr(processed_data, "columns"):
                    all_columns = list(processed_data.columns)
                elif hasattr(processed_data, "schema"):
                    all_columns = list(processed_data.schema.names)

                # If _row_num_ exists in data but not in user selection, add it at beginning
                if all_columns and "_row_num_" in all_columns and "_row_num_" not in columns_list:
                    columns_list = ["_row_num_"] + columns_list
            except Exception:
                # If we can't process the data, just use the user's column list as-is
                pass
        elif col_range or col_first or col_last:
            # Need to get column names to apply range/first/last selection
            # Data is already processed, just use it directly
            processed_data = data

            # Get column names from the processed data
            all_columns = []
            if hasattr(processed_data, "columns"):
                all_columns = list(processed_data.columns)
            elif hasattr(processed_data, "schema"):
                all_columns = list(processed_data.schema.names)
            else:
                console.print(
                    "[yellow]Warning: Could not determine column names for range selection[/yellow]"
                )

            if all_columns:
                # Check if _row_num_ exists and preserve it
                has_row_num = "_row_num_" in all_columns

                if col_range:
                    # Parse range like "1:10", "5:", ":15"
                    if ":" in col_range:
                        parts = col_range.split(":")
                        start_idx = int(parts[0]) - 1 if parts[0] else 0  # Convert to 0-based
                        end_idx = int(parts[1]) if parts[1] else len(all_columns)

                        # Filter out _row_num_ from the range selection, we'll add it back later
                        columns_for_range = [col for col in all_columns if col != "_row_num_"]
                        selected_columns = columns_for_range[start_idx:end_idx]

                        # Always include _row_num_ at the beginning if it exists
                        if has_row_num:
                            columns_list = ["_row_num_"] + selected_columns
                        else:
                            columns_list = selected_columns
                    else:
                        console.print(
                            "[yellow]Warning: Invalid range format. Use 'start:end' format[/yellow]"
                        )
                elif col_first:
                    # Filter out _row_num_ from the first N selection, we'll add it back later
                    columns_for_first = [col for col in all_columns if col != "_row_num_"]
                    selected_columns = columns_for_first[:col_first]

                    # Always include _row_num_ at the beginning if it exists
                    if has_row_num:
                        columns_list = ["_row_num_"] + selected_columns
                    else:
                        columns_list = selected_columns
                elif col_last:
                    # Filter out _row_num_ from the last N selection, we'll add it back later
                    columns_for_last = [col for col in all_columns if col != "_row_num_"]
                    selected_columns = columns_for_last[-col_last:]

                    # Always include _row_num_ at the beginning if it exists
                    if has_row_num:
                        columns_list = ["_row_num_"] + selected_columns
                    else:
                        columns_list = selected_columns

        # Generate preview
        with console.status("[bold green]Generating preview..."):
            # Get total dataset size before preview and gather metadata
            try:
                # Data is already processed, just use it directly
                processed_data = data

                total_dataset_rows = pb.get_row_count(processed_data)
                total_dataset_columns = pb.get_column_count(processed_data)

                # Determine source type and table type for enhanced preview title
                if is_piped_data:
                    if data_source.endswith(".parquet"):
                        source_type = "Polars expression (serialized to Parquet) from `pb pl`"
                    elif data_source.endswith(".csv"):
                        source_type = "Polars expression (serialized to CSV) from `pb pl`"
                    else:
                        source_type = "Polars expression from `pb pl`"
                elif data_source in DATASET_NAMES:
                    source_type = f"Pointblank dataset: {data_source}"
                else:
                    source_type = f"External source: {data_source}"

                table_type = _get_tbl_type(processed_data)
            except Exception:
                # If we can't get metadata, set defaults
                total_dataset_rows = None
                total_dataset_columns = None
                source_type = f"Data source: {data_source}"
                table_type = "unknown"

            gt_table = pb.preview(
                data=data,
                columns_subset=columns_list,
                n_head=head,
                n_tail=tail,
                limit=limit,
                show_row_numbers=not no_row_numbers,
                max_col_width=max_col_width,
                min_tbl_width=min_table_width,
                incl_header=not no_header,
            )

        if output_html:
            # Save HTML to file
            html_content = gt_table.as_raw_html()
            Path(output_html).write_text(html_content, encoding="utf-8")
            console.print(f"[green]✓[/green] HTML saved to: {output_html}")
        else:
            # Display in terminal with preview context info
            preview_info = None
            if total_dataset_rows is not None:
                # Determine if we're showing the complete dataset
                expected_rows = min(head + tail, limit, total_dataset_rows)
                is_complete = total_dataset_rows <= expected_rows

                preview_info = {
                    "total_rows": total_dataset_rows,
                    "total_columns": total_dataset_columns,
                    "head_rows": head,
                    "tail_rows": tail,
                    "is_complete": is_complete,
                    "source_type": source_type,
                    "table_type": table_type,
                }

            _rich_print_gt_table(gt_table, preview_info)

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


@cli.command()
@click.argument("data_source", type=str, required=False)
@click.option("--output-html", type=click.Path(), help="Save HTML scan report to file")
@click.option("--columns", "-c", help="Comma-separated list of columns to scan")
def scan(
    data_source: str | None,
    output_html: str | None,
    columns: str | None,
) -> None:
    """
    Generate a data scan profile report.

    Produces a comprehensive data profile including:

    \b
    - Column types and distributions
    - Missing value patterns
    - Basic statistics
    - Data quality indicators

    DATA_SOURCE can be:

    \b
    - CSV file path (e.g., data.csv)
    - Parquet file path or pattern (e.g., data.parquet, data/*.parquet)
    - GitHub URL to CSV/Parquet (e.g., https://github.com/user/repo/blob/main/data.csv)
    - Database connection string (e.g., duckdb:///path/to/db.ddb::table_name)
    - Dataset name from pointblank (small_table, game_revenue, nycflights, global_sales, training_runs)
    - Piped data from pb pl command
    """
    try:
        import time

        start_time = time.time()

        # Handle piped input
        if data_source is None:
            if not sys.stdin.isatty():
                # Data is being piped in - read the file path from stdin
                piped_input = sys.stdin.read().strip()
                if piped_input:
                    data_source = piped_input

                    # Determine the format from the file extension
                    if piped_input.endswith(".parquet"):
                        format_type = "Parquet"
                    elif piped_input.endswith(".csv"):
                        format_type = "CSV"
                    else:
                        format_type = "unknown"

                    console.print(f"[dim]Using piped data source in {format_type} format.[/dim]")
                else:
                    console.print("[red]Error:[/red] No data provided via pipe")
                    sys.exit(1)
            else:
                # Show concise help and exit
                _show_concise_help("scan", None)
                return

        with console.status("[bold green]Loading data..."):
            # Load the data source using the centralized function
            data = _load_data_source(data_source)

            # Check if this is a piped data source and create friendly display name
            is_piped_data = _is_piped_data_source(data_source)

            display_source = data_source
            if is_piped_data:
                if data_source.endswith(".parquet"):
                    display_source = "Parquet file via `pb pl`"
                elif data_source.endswith(".csv"):
                    display_source = "CSV file via `pb pl`"
                else:
                    display_source = "File via `pb pl`"
                console.print(
                    f"[green]✓[/green] Loaded data source: {display_source} ({data_source})"
                )
            else:
                console.print(f"[green]✓[/green] Loaded data source: {data_source}")

        # Parse columns if provided
        columns_list = None
        if columns:
            columns_list = [col.strip() for col in columns.split(",")]

        # Generate data scan
        with console.status("[bold green]Generating data scan..."):
            # Use col_summary_tbl for comprehensive column scanning
            # Data is already processed by _load_data_source
            scan_result = pb.col_summary_tbl(data=data)

            # Create friendly source type for display
            if is_piped_data:
                if data_source.endswith(".parquet"):
                    source_type = "Polars expression (serialized to Parquet) from `pb pl`"
                elif data_source.endswith(".csv"):
                    source_type = "Polars expression (serialized to CSV) from `pb pl`"
                else:
                    source_type = "Polars expression from `pb pl`"
            elif data_source in DATASET_NAMES:
                source_type = f"Pointblank dataset: {data_source}"
            else:
                source_type = f"External source: {data_source}"

            table_type = _get_tbl_type(data)
            # Get row count and column count for header
            try:
                total_rows = pb.get_row_count(data)
                total_columns = pb.get_column_count(data)
            except Exception:
                total_rows = None
                total_columns = None

        scan_time = time.time() - start_time

        if output_html:
            # Save HTML to file
            try:
                html_content = scan_result.as_raw_html()
                Path(output_html).write_text(html_content, encoding="utf-8")
                console.print(f"[green]✓[/green] Data scan report saved to: {output_html}")
            except Exception as e:
                console.print(f"[yellow]Warning: Could not save HTML report: {e}[/yellow]")
        else:
            # Display rich scan table in terminal
            console.print(f"[green]✓[/green] Data scan completed in {scan_time:.2f}s")
            console.print("Use --output-html to save the full interactive scan report.")

            # Display detailed column summary using rich formatting
            try:
                _rich_print_scan_table(
                    scan_result,
                    display_source if is_piped_data else data_source,
                    source_type,
                    table_type,
                    total_rows,
                    total_columns,
                )

            except Exception as e:
                console.print(f"[yellow]Could not display scan summary: {e}[/yellow]")

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


@cli.command()
@click.argument("data_source", type=str, required=False)
@click.option("--output-html", type=click.Path(), help="Save HTML output to file")
def missing(data_source: str | None, output_html: str | None) -> None:
    """
    Generate a missing values report for a data table.

    DATA_SOURCE can be:

    \b
    - CSV file path (e.g., data.csv)
    - Parquet file path or pattern (e.g., data.parquet, data/*.parquet)
    - GitHub URL to CSV/Parquet (e.g., https://github.com/user/repo/blob/main/data.csv)
    - Database connection string (e.g., duckdb:///path/to/db.ddb::table_name)
    - Dataset name from pointblank (small_table, game_revenue, nycflights, global_sales, training_runs)
    - Piped data from pb pl command
    """
    try:
        # Handle piped input
        if data_source is None:
            if not sys.stdin.isatty():  # pragma: no cover
                # Data is being piped in - read the file path from stdin
                piped_input = sys.stdin.read().strip()  # pragma: no cover
                if piped_input:  # pragma: no cover
                    data_source = piped_input  # pragma: no cover

                    # Determine the format from the file extension
                    if piped_input.endswith(".parquet"):  # pragma: no cover
                        format_type = "Parquet"  # pragma: no cover
                    elif piped_input.endswith(".csv"):  # pragma: no cover
                        format_type = "CSV"  # pragma: no cover
                    else:  # pragma: no cover
                        format_type = "unknown"  # pragma: no cover

                    console.print(
                        f"[dim]Using piped data source in {format_type} format.[/dim]"
                    )  # pragma: no cover
                else:  # pragma: no cover
                    console.print("[red]Error:[/red] No data provided via pipe")  # pragma: no cover
                    sys.exit(1)  # pragma: no cover
            else:
                # Show concise help and exit
                _show_concise_help("missing", None)
                return

        with console.status("[bold green]Loading data..."):
            # Load the data source using the centralized function
            data = _load_data_source(data_source)

            # Check if this is a piped data source and create friendly display name
            is_piped_data = _is_piped_data_source(data_source)

            if is_piped_data:
                if data_source.endswith(".parquet"):
                    display_source = "Parquet file via `pb pl`"
                elif data_source.endswith(".csv"):
                    display_source = "CSV file via `pb pl`"
                else:
                    display_source = "File via `pb pl`"
                console.print(
                    f"[green]✓[/green] Loaded data source: {display_source} ({data_source})"
                )
            else:
                console.print(f"[green]✓[/green] Loaded data source: {data_source}")

        # Generate missing values table
        with console.status("[bold green]Analyzing missing values..."):
            gt_table = pb.missing_vals_tbl(data)

            # Data is already processed, just use it directly
            original_data = data

        if output_html:
            # Save HTML to file
            html_content = gt_table.as_raw_html()
            Path(output_html).write_text(html_content, encoding="utf-8")
            console.print(f"[green]✓[/green] Missing values report saved to: {output_html}")
        else:
            # Display in terminal with special missing values formatting
            # Create enhanced context info for missing table display
            missing_info = {}
            try:
                # Determine source type and table type for enhanced preview title
                if is_piped_data:
                    if data_source.endswith(".parquet"):
                        source_type = "Polars expression (serialized to Parquet) from `pb pl`"
                    elif data_source.endswith(".csv"):
                        source_type = "Polars expression (serialized to CSV) from `pb pl`"
                    else:
                        source_type = "Polars expression from `pb pl`"
                elif data_source in DATASET_NAMES:
                    source_type = f"Pointblank dataset: {data_source}"
                else:
                    source_type = f"External source: {data_source}"

                missing_info = {
                    "source_type": source_type,
                    "table_type": _get_tbl_type(original_data),
                    "total_rows": pb.get_row_count(original_data),
                    "total_columns": pb.get_column_count(original_data),
                }
            except Exception:
                # Use defaults if metadata extraction fails
                missing_info = {
                    "source_type": f"Data source: {data_source}",
                    "table_type": "unknown",
                    "total_rows": None,
                    "total_columns": None,
                }

            _rich_print_missing_table_enhanced(gt_table, original_data, missing_info)

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


@cli.command(name="validate")
@click.argument("data_source", type=str, required=False)
@click.option("--list-checks", is_flag=True, help="List available validation checks and exit")
@click.option(
    "--check",
    "checks",
    type=click.Choice(
        [
            "rows-distinct",
            "col-vals-not-null",
            "rows-complete",
            "col-exists",
            "col-vals-in-set",
            "col-vals-gt",
            "col-vals-ge",
            "col-vals-lt",
            "col-vals-le",
        ]
    ),
    metavar="CHECK_TYPE",
    multiple=True,  # Allow multiple --check options
    help="Type of validation check to perform. Can be used multiple times for multiple checks.",
)
@click.option(
    "--column",
    "columns",
    multiple=True,  # Allow multiple --column options
    help="Column name or integer position as #N (1-based index) for validation.",
)
@click.option(
    "--set",
    "sets",
    multiple=True,  # Allow multiple --set options
    help="Comma-separated allowed values for col-vals-in-set checks.",
)
@click.option(
    "--value",
    "values",
    type=float,
    multiple=True,  # Allow multiple --value options
    help="Numeric value for comparison checks.",
)
@click.option(
    "--show-extract", is_flag=True, help="Show extract of failing rows if validation fails"
)
@click.option(
    "--write-extract", type=str, help="Save failing rows to folder. Provide base name for folder."
)
@click.option(
    "--limit", default=500, help="Maximum number of failing rows to save to CSV (default: 500)"
)
@click.option("--exit-code", is_flag=True, help="Exit with non-zero code if validation fails")
@click.pass_context
def validate(
    ctx: click.Context,
    data_source: str | None,
    checks: tuple[str, ...],
    columns: tuple[str, ...],
    sets: tuple[str, ...],
    values: tuple[float, ...],
    show_extract: bool,
    write_extract: str | None,
    limit: int,
    exit_code: bool,
    list_checks: bool,
) -> None:
    """
    Perform single or multiple data validations.

    Run one or more validation checks on your data in a single command.
    Use multiple --check options to perform multiple validations.

    DATA_SOURCE can be:

    \b
    - CSV file path (e.g., data.csv)
    - Parquet file path or pattern (e.g., data.parquet, data/*.parquet)
    - GitHub URL to CSV/Parquet (e.g., https://github.com/user/repo/blob/main/data.csv)
    - Database connection string (e.g., duckdb:///path/to/db.ddb::table_name)
    - Dataset name from pointblank (small_table, game_revenue, nycflights, global_sales, training_runs)

    AVAILABLE CHECK_TYPES:

    Require no additional options:

    \b
    - rows-distinct: Check if all rows in the dataset are unique (no duplicates)
    - rows-complete: Check if all rows are complete (no missing values in any column)

    Require --column:

    \b
    - col-exists: Check if a specific column exists in the dataset
    - col-vals-not-null: Check if all values in a column are not null/missing

    Require --column and --value:

    \b
    - col-vals-gt: Check if column values are greater than a fixed value
    - col-vals-ge: Check if column values are greater than or equal to a fixed value
    - col-vals-lt: Check if column values are less than a fixed value
    - col-vals-le: Check if column values are less than or equal to a fixed value

    Require --column and --set:

    \b
    - col-vals-in-set: Check if column values are in an allowed set

    Use --list-checks to see all available validation methods with examples. The default CHECK_TYPE
    is 'rows-distinct' which checks for duplicate rows.

    Examples:

    \b
    pb validate data.csv                               # Uses default validation (rows-distinct)
    pb validate data.csv --list-checks                 # Show all available checks
    pb validate data.csv --check rows-distinct
    pb validate data.csv --check rows-distinct --show-extract
    pb validate data.csv --check rows-distinct --write-extract failing_rows_folder
    pb validate data.csv --check rows-distinct --exit-code
    pb validate data.csv --check col-exists --column price
    pb validate data.csv --check col-vals-not-null --column email
    pb validate data.csv --check col-vals-gt --column score --value 50
    pb validate data.csv --check col-vals-in-set --column status --set "active,inactive,pending"

    Multiple validations in one command:
    pb validate data.csv --check rows-distinct --check rows-complete
    """
    try:
        # Handle --list-checks option early (doesn't need data source)
        if list_checks:
            console.print("[bold bright_cyan]Available Validation Checks:[/bold bright_cyan]")
            console.print()
            console.print("[bold magenta]Basic checks:[/bold magenta]")
            console.print(
                "  • [bold cyan]rows-distinct[/bold cyan]     Check for duplicate rows [yellow](default)[/yellow]"
            )
            console.print(
                "  • [bold cyan]rows-complete[/bold cyan]     Check for missing values in any column"
            )
            console.print()
            console.print(
                "[bold magenta]Column-specific checks [bright_black](require --column)[/bright_black]:[/bold magenta]"
            )
            console.print("  • [bold cyan]col-exists[/bold cyan]        Check if a column exists")
            console.print(
                "  • [bold cyan]col-vals-not-null[/bold cyan] Check for null values in a column"
            )
            console.print()
            console.print(
                "[bold magenta]Value comparison checks [bright_black](require --column and --value)[/bright_black]:[/bold magenta]"
            )
            console.print(
                "  • [bold cyan]col-vals-gt[/bold cyan]       Values greater than comparison value"
            )
            console.print(
                "  • [bold cyan]col-vals-ge[/bold cyan]       Values greater than or equal to comparison value"
            )
            console.print(
                "  • [bold cyan]col-vals-lt[/bold cyan]       Values less than comparison value"
            )
            console.print(
                "  • [bold cyan]col-vals-le[/bold cyan]       Values less than or equal to comparison value"
            )
            console.print()
            console.print(
                "[bold magenta]Set validation check [bright_black](requires --column and --set)[/bright_black]:[/bold magenta]"
            )
            console.print(
                "  • [bold cyan]col-vals-in-set[/bold cyan]   Values must be in allowed set"
            )
            console.print()
            console.print("[bold bright_yellow]Examples:[/bold bright_yellow]")
            console.print("  [bright_blue]pb validate data.csv --check rows-distinct[/bright_blue]")
            console.print(
                "  [bright_blue]pb validate data.csv --check col-vals-not-null --column price[/bright_blue]"
            )
            console.print(
                "  [bright_blue]pb validate data.csv --check col-vals-gt --column age --value 18[/bright_blue]"
            )

            sys.exit(0)

        # Check if data_source is provided (required for all operations except --list-checks)
        # or if we have piped input
        if data_source is None:
            # Check if we have piped input
            if not sys.stdin.isatty():  # pragma: no cover
                # Data is being piped in: read the file path from stdin
                piped_input = sys.stdin.read().strip()  # pragma: no cover
                if piped_input:  # pragma: no cover
                    data_source = piped_input  # pragma: no cover

                    # Determine the format from the file extension
                    if piped_input.endswith(".parquet"):  # pragma: no cover
                        format_type = "Parquet"  # pragma: no cover
                    elif piped_input.endswith(".csv"):  # pragma: no cover
                        format_type = "CSV"  # pragma: no cover
                    else:  # pragma: no cover
                        format_type = "unknown"  # pragma: no cover

                    console.print(
                        f"[dim]Using piped data source in {format_type} format.[/dim]"
                    )  # pragma: no cover
                else:  # pragma: no cover
                    console.print("[red]Error:[/red] No data provided via pipe")  # pragma: no cover
                    sys.exit(1)  # pragma: no cover
            else:
                # Show concise help and exit
                _show_concise_help("validate", None)
                return

        # Handle backward compatibility and parameter conversion

        # Convert parameter tuples to lists, handling default case
        if not checks:
            # No --check options provided, use default
            checks_list = ["rows-distinct"]
            is_using_default_check = True
        else:
            checks_list = list(checks)
            is_using_default_check = False

        columns_list = list(columns) if columns else []
        sets_list = list(sets) if sets else []
        values_list = list(values) if values else []

        # Map parameters to checks intelligently
        mapped_columns, mapped_sets, mapped_values = _map_parameters_to_checks(
            checks_list, columns_list, sets_list, values_list
        )

        # Validate required parameters for different check types
        # Check parameters for each check in the list using mapped parameters
        for i, check in enumerate(checks_list):
            # Get corresponding mapped parameters for this check
            column = mapped_columns[i] if i < len(mapped_columns) else None
            set_val = mapped_sets[i] if i < len(mapped_sets) else None
            value = mapped_values[i] if i < len(mapped_values) else None

            if check == "col-vals-not-null" and not column:
                console.print(f"[red]Error:[/red] --column is required for {check} check")
                console.print(
                    "Example: pb validate data.csv --check col-vals-not-null --column email"
                )
                sys.exit(1)

            if check == "col-exists" and not column:
                console.print(f"[red]Error:[/red] --column is required for {check} check")
                console.print("Example: pb validate data.csv --check col-exists --column price")
                sys.exit(1)

            if check == "col-vals-in-set" and not column:
                console.print(f"[red]Error:[/red] --column is required for {check} check")
                console.print(
                    "Example: pb validate data.csv --check col-vals-in-set --column status --set 'active,inactive'"
                )
                sys.exit(1)

            if check == "col-vals-in-set" and not set_val:
                console.print(f"[red]Error:[/red] --set is required for {check} check")
                console.print(
                    "Example: pb validate data.csv --check col-vals-in-set --column status --set 'active,inactive'"
                )
                sys.exit(1)

            if check in ["col-vals-gt", "col-vals-ge", "col-vals-lt", "col-vals-le"] and not column:
                console.print(f"[red]Error:[/red] --column is required for {check} check")
                console.print(
                    f"Example: pb validate data.csv --check {check} --column score --value 50"
                )
                sys.exit(1)

            if (
                check in ["col-vals-gt", "col-vals-ge", "col-vals-lt", "col-vals-le"]
                and value is None
            ):
                console.print(f"[red]Error:[/red] --value is required for {check} check")
                console.print(
                    f"Example: pb validate data.csv --check {check} --column score --value 50"
                )
                sys.exit(1)

        with console.status("[bold green]Loading data..."):
            # Load the data source using the centralized function
            data = _load_data_source(data_source)

            # Get all column names for error reporting
            if hasattr(data, "columns"):
                all_columns = list(data.columns)
            elif hasattr(data, "schema"):
                all_columns = list(data.schema.names)
            else:
                all_columns = []

            # Resolve any '#N' column references to actual column names
            columns_list = _resolve_column_indices(columns_list, data)

            # Check for out-of-range #N columns and provide a helpful error
            for col in columns_list:
                if isinstance(col, str) and col.startswith("#"):
                    try:
                        idx = int(col[1:])
                        if idx < 1 or idx > len(all_columns):
                            console.print(
                                f"[red]Error:[/red] There is no column {idx} (the column position "
                                f"range is 1 to {len(all_columns)})"
                            )
                            sys.exit(1)
                    except Exception:
                        pass  # Let later validation handle other errors

            # Update mapped_columns to use resolved column names
            mapped_columns, mapped_sets, mapped_values = _map_parameters_to_checks(
                checks_list, columns_list, sets_list, values_list
            )

            # Check if this is a piped data source and create friendly display name
            is_piped_data = (
                data_source
                and data_source.startswith("/var/folders/")
                and ("pb_pipe_" in data_source or "/T/" in data_source)
            )

            if is_piped_data:
                if data_source.endswith(".parquet"):
                    display_source = "Parquet file via `pb pl`"
                elif data_source.endswith(".csv"):
                    display_source = "CSV file via `pb pl`"
                else:
                    display_source = "File via `pb pl`"
                console.print(
                    f"[green]✓[/green] Loaded data source: {display_source} ({data_source})"
                )
            else:
                console.print(f"[green]✓[/green] Loaded data source: {data_source}")

        # Build a single validation object with chained checks
        with console.status(f"[bold green]Running {len(checks_list)} validation check(s)..."):
            # Initialize validation object
            validation = pb.Validate(
                data=data,
                tbl_name=f"Data from {data_source}",
                label=f"CLI Validation: {', '.join(checks_list)}",
            )

            # Add each check to the validation chain
            for i, check in enumerate(checks_list):
                # Get corresponding mapped parameters for this check
                # A missing parameter is None here, which the validation step reports
                column: Any = mapped_columns[i] if i < len(mapped_columns) else None
                set_val = mapped_sets[i] if i < len(mapped_sets) else None
                value: Any = mapped_values[i] if i < len(mapped_values) else None

                if check == "rows-distinct":
                    validation = validation.rows_distinct()
                elif check == "col-vals-not-null":
                    validation = validation.col_vals_not_null(columns=column)
                elif check == "rows-complete":
                    validation = validation.rows_complete()
                elif check == "col-exists":
                    validation = validation.col_exists(columns=column)
                elif check == "col-vals-in-set":
                    # Parse the comma-separated set values
                    allowed_values = [v.strip() for v in cast(str, set_val).split(",")]
                    validation = validation.col_vals_in_set(columns=column, set=allowed_values)
                elif check == "col-vals-gt":
                    validation = validation.col_vals_gt(columns=column, value=value)
                elif check == "col-vals-ge":
                    validation = validation.col_vals_ge(columns=column, value=value)
                elif check == "col-vals-lt":
                    validation = validation.col_vals_lt(columns=column, value=value)
                elif check == "col-vals-le":
                    validation = validation.col_vals_le(columns=column, value=value)
                else:
                    console.print(f"[red]Error:[/red] Unknown check type: {check}")
                    sys.exit(1)

            # Execute all validations
            validation = validation.interrogate()
            all_passed = validation.all_passed()

            # Display completion message
            if len(checks_list) == 1:
                if is_using_default_check:
                    console.print(
                        f"[green]✓[/green] {checks_list[0]} validation completed [dim](default validation)[/dim]"
                    )
                else:
                    console.print(f"[green]✓[/green] {checks_list[0]} validation completed")
            else:
                console.print(f"[green]✓[/green] {len(checks_list)} validations completed")

        # Display results based on whether we have single or multiple checks
        if len(checks_list) == 1:
            # Single check: use current display format
            _display_validation_result(
                validation,
                checks_list,
                mapped_columns,
                mapped_sets,
                mapped_values,
                data_source,
                0,
                1,
                show_extract,
                write_extract,
                limit,
            )
        else:
            # Multiple checks: use stacked display format
            any_failed = False
            for i in range(len(checks_list)):
                console.print()  # Add spacing between results
                _display_validation_result(
                    validation,
                    checks_list,
                    mapped_columns,
                    mapped_sets,
                    mapped_values,
                    data_source,
                    i,
                    len(checks_list),
                    show_extract,
                    write_extract,
                    limit,
                )

                # Check if this validation failed
                if hasattr(validation, "validation_info") and len(validation.validation_info) > i:
                    step_info = validation.validation_info[i]
                    if (step_info.n_failed or 0) > 0:
                        any_failed = True

            # Show tip about --show-extract if any failed and not already used
            if any_failed and not show_extract:
                console.print()
                console.print(
                    "[bright_blue]💡 Tip:[/bright_blue] [cyan]Use --show-extract to see the failing rows[/cyan]"
                )

        # Add informational hints when using default validation (only for single check)
        if len(checks_list) == 1 and is_using_default_check:
            console.print()
            console.print("[bold blue]ℹ️  Information:[/bold blue] Using default validation method")
            console.print("To specify a different validation, use the --check option.")
            console.print()
            console.print("[bold magenta]Common validation options:[/bold magenta]")
            console.print(
                "  • [bold cyan]--check rows-complete[/bold cyan]       Check for rows with missing values"
            )
            console.print(
                "  • [bold cyan]--check col-vals-not-null[/bold cyan]   Check for null values in a column [bright_black](requires --column)[/bright_black]"
            )
            console.print(
                "  • [bold cyan]--check col-exists[/bold cyan]          Check if a column exists [bright_black](requires --column)[/bright_black]"
            )
            console.print()
            console.print("[bold bright_yellow]Examples:[/bold bright_yellow]")
            console.print(
                f"  [bright_blue]pb validate {data_source} --check rows-complete[/bright_blue]"
            )
            console.print(
                f"  [bright_blue]pb validate {data_source} --check col-vals-not-null --column price[/bright_blue]"
            )

        # Exit with appropriate code if requested
        if exit_code and not all_passed:
            console.print("[dim]Exiting with non-zero code due to validation failure[/dim]")

            sys.exit(1)

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


def _parse_compare_tolerance(specs: tuple[str, ...]) -> Any:
    """
    Parse `--tolerance` values into a `tolerance=` argument for `pb.compare()`.

    Each value is `[COLUMN=]SPEC`, where SPEC is a number (absolute tolerance), a duration (e.g.,
    `1s`, `500ms`), or comma-separated `atol:X`/`rtol:Y` parts. Without `COLUMN=`, the tolerance
    applies to all numeric columns.
    """

    def parse_spec(spec: str) -> Any:
        spec = spec.strip()
        if ":" in spec:
            out: dict[str, Any] = {}
            for part in spec.split(","):
                name, _, val = part.partition(":")
                name = name.strip()
                if name not in ("atol", "rtol"):
                    raise click.BadParameter(
                        f"Unknown tolerance option {name!r} in {spec!r}; use atol: or rtol:.",
                        param_hint="--tolerance",
                    )
                val = val.strip()
                try:
                    out[name] = float(val)
                except ValueError:
                    out[name] = val  # a duration like 1s
            return out
        try:
            return float(spec)
        except ValueError:
            return spec  # a duration like 1s

    if not specs:
        return None
    per_column: dict[str, Any] = {}
    global_spec: Any = None
    for item in specs:
        column, sep, spec = item.partition("=")
        if sep:
            per_column[column.strip()] = parse_spec(spec)
        else:
            global_spec = parse_spec(item)
    if per_column and global_spec is not None:
        raise click.BadParameter(
            "Use either a table-wide tolerance or per-column tolerances, not both.",
            param_hint="--tolerance",
        )
    return per_column or global_spec


def _parse_compare_normalize(specs: tuple[str, ...]) -> dict[str, Any] | None:
    """Parse `--normalize COLUMN=op,op,...` values (`round:N` for rounding)."""
    if not specs:
        return None
    out: dict[str, Any] = {}
    for item in specs:
        column, sep, ops = item.partition("=")
        if not sep or not ops:
            raise click.BadParameter(
                f"Expected COLUMN=op[,op...], got {item!r}.", param_hint="--normalize"
            )
        parsed: list[Any] = []
        for op in ops.split(","):
            name, _, arg = op.strip().partition(":")
            if arg and not arg.strip().isdigit():
                raise click.BadParameter(
                    f"Expected a number of digits after {name}:, got {op.strip()!r}.",
                    param_hint="--normalize",
                )
            parsed.append({name: int(arg)} if arg else name)
        out[column.strip()] = parsed
    return out


def _parse_compare_column_map(specs: tuple[str, ...]) -> dict[str, str] | None:
    """Parse `--column-map SOURCE=TARGET` values."""
    if not specs:
        return None
    out: dict[str, str] = {}
    for item in specs:
        source_col, sep, target_col = item.partition("=")
        if not sep or not source_col or not target_col:
            raise click.BadParameter(
                f"Expected SOURCE_COLUMN=TARGET_COLUMN, got {item!r}.", param_hint="--column-map"
            )
        out[source_col.strip()] = target_col.strip()
    return out


def _split_csv_option(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [v.strip() for v in value.split(",") if v.strip()]


def _compare_load_source(data_source: str, duckdb_con: Any = None) -> Any:
    """
    Built-in dataset names are loaded; with a DuckDB connection, CSV/Parquet paths are read as
    DuckDB relations; everything else is passed to `pb.compare()` as-is (so that file paths are
    scanned lazily with Polars).
    """
    if data_source in DATASET_NAMES:
        return pb.load_dataset(cast(Any, data_source))
    if duckdb_con is not None:
        suffix = Path(data_source).suffix.lower()
        if suffix == ".csv" or data_source.lower().endswith(".csv.gz"):
            if not Path(data_source).exists():
                raise FileNotFoundError(f"CSV file not found: {data_source}")
            return duckdb_con.read_csv(data_source)
        if suffix == ".parquet" or "*.parquet" in data_source.lower():
            return duckdb_con.read_parquet(data_source)
    return data_source


def _fmt_compare_value(value: Any, width: int = 30, text: str | None = None) -> str:
    """A value for the terminal summary (`text=` gives its display text, e.g. from
    `_pair_texts()`, which keeps the difference between a changed pair of values visible)."""
    from rich.markup import escape

    from pointblank._compare_report import _is_null, _value_text

    if _is_null(value):
        return "[dim italic]NULL[/dim italic]"
    return escape(text if text is not None else _value_text(value, width))


def _compare_section(title: str) -> None:
    console.print(f"\n[bold]{title}[/bold]")


def _compare_sample_title(title: str, shown: int, total: int) -> str:
    if shown >= total:
        return f"{title} ({total:,})"
    return f"{title} (showing {shown:,} of {total:,})"


def _rich_print_comparison(cmp: Any, limit: int) -> None:
    """Print a terminal summary of a `Comparison`."""
    from rich.markup import escape

    from pointblank._compare_report import _Ctx, _pair_texts, _summary_text

    status_style = {
        "match": "green",
        "changed": "yellow",
        "missing": "red",
        "extra": "blue",
        "dup_key": "magenta",
    }

    if cmp.mode == "keyed":
        alignment = "aligned by key " + ", ".join(cmp.keys)
    elif cmp.mode == "multiset":
        alignment = "compared as multisets of rows"
    else:
        alignment = "aligned by row position"

    if cmp.identical:
        verdict = "[bold green]IDENTICAL[/bold green]"
    else:
        pct = cmp.n_failed / cmp.n * 100 if cmp.n else 0.0
        verdict = (
            f"[bold red]DIFFERENT[/bold red]: {cmp.n_failed:,} of {cmp.n:,} rows fail ({pct:.1f}%)"
        )
        if cmp._nothing_compared:
            if not cmp.schema_ok:
                verdict += "\n[red]Schema differs[/red]"
            verdict += (
                "\n[red]No columns compared[/red] "
                "(no shared columns to compare: all rows count as failing)"
            )
        elif not cmp.schema_ok:
            verdict += (
                "\n[red]Schema differs[/red] (strict schema check: all rows count as failing)"
            )
    # (the terminal summary is in English)
    ctx = _Ctx(unit=cmp.unit)
    summary = _summary_text(cmp, ctx)
    if summary is not None:
        verdict += f"\n{escape(summary)}"

    header = (
        f"[bold]{escape(cmp.source_name)}[/bold] ({cmp.n_source_rows:,} rows) → "
        f"[bold]{escape(cmp.target_name)}[/bold] ({cmp.n_target_rows:,} rows)\n"
        f"[dim]{alignment}"
        + (f", {cmp.partitions} partitions" if cmp.partitions > 1 else "")
        + f"[/dim]\n\n{verdict}"
    )
    console.print(Panel(header, title="Table Comparison", border_style="blue", expand=False))

    # Row statuses
    _compare_section("Row status")
    status_tbl = Table(show_edge=False, box=None)
    status_tbl.add_column("Status")
    status_tbl.add_column("Rows", justify="right")
    status_tbl.add_column("%", justify="right")
    for status, count in cmp.status_counts.items():
        if status == "dup_key" and count == 0:
            continue
        pct = count / cmp.n * 100 if cmp.n else 0.0
        style = status_style[status]
        status_tbl.add_row(f"[{style}]{status}[/{style}]", f"{count:,}", f"{pct:.1f}")
    console.print(status_tbl)

    # Schema differences
    diff = cmp.schema_diff
    schema_rows = (
        [(c, "only in source") for c in diff.only_in_source]
        + [(c, "only in target") for c in diff.only_in_target]
        + [(c, f"type {s} → {t}") for c, s, t in diff.dtype_changed]
        + [(s, f"renamed → {t}") for s, t in diff.renamed]
        + (
            [("(column order)", "shared columns are in a different order")]
            if diff.reordered
            else []
        )
    )
    if schema_rows:
        _compare_section("Schema differences")
        schema_tbl = Table(box=None)
        schema_tbl.add_column("Column")
        schema_tbl.add_column("Difference")
        for col, what in schema_rows:
            schema_tbl.add_row(escape(col), what)
        console.print(schema_tbl)

    # Per-column mismatches
    n_matched = cmp.n_match + cmp.n_changed
    mismatched = sorted(
        ((c, n) for c, n in cmp.column_mismatches.items() if n), key=lambda x: -x[1]
    )
    if mismatched:
        _compare_section("Column mismatches")
        col_tbl = Table(box=None)
        col_tbl.add_column("Column")
        col_tbl.add_column("Rows differ", justify="right")
        col_tbl.add_column("% of matched", justify="right")
        for col, n in mismatched:
            col_tbl.add_row(
                escape(col), f"{n:,}", f"{n / n_matched * 100:.1f}" if n_matched else "-"
            )
        console.print(col_tbl)

    # Samples of changed rows: one line per differing cell
    key_cols = cmp._key_out_names()
    if cmp.n_changed:
        frame = cmp._fetch("changed", limit)
        _compare_section(_compare_sample_title("Changed rows", len(frame), cmp.n_changed))
        changed_tbl = Table(box=None)
        changed_tbl.add_column(", ".join(key_cols))
        changed_tbl.add_column("Column")
        changed_tbl.add_column("Source")
        changed_tbl.add_column("Target", style="yellow")
        for row in frame.rows(named=True):
            key = ", ".join(_fmt_compare_value(row[k]) for k in key_cols)
            for i, spec in enumerate(cmp._specs):
                if row.get(f"__pb_d_{i}"):
                    old, new = row[f"{spec.source}_source"], row[f"{spec.source}_target"]
                    old_text, new_text = _pair_texts(old, new, width=30)
                    changed_tbl.add_row(
                        key,
                        escape(spec.source),
                        _fmt_compare_value(old, text=old_text),
                        _fmt_compare_value(new, text=new_text),
                    )
                    key = ""
        console.print(changed_tbl)

    # Samples of missing/extra rows
    for status, title in (("missing", "Missing from target"), ("extra", "Extra in target")):
        count = cmp.n_missing if status == "missing" else cmp.n_extra
        if not count:
            continue
        other_rows = cmp.n_target_rows if status == "missing" else cmp.n_source_rows
        if other_rows == 0 or cmp._nothing_compared:
            # (a sample would only repeat a table, or have no values)
            _compare_section(_compare_sample_title(title, count, count))
            if other_rows == 0:
                note = ctx.t(
                    "summary_target_empty" if status == "missing" else "summary_source_empty"
                )
            else:
                note = ctx.t("no_values_note")
            console.print(f"[dim]{escape(note)}[/dim]")
            continue
        frame = cmp._fetch(status, limit)
        columns = [c for c in frame.columns if not c.startswith("__pb_")][:8]
        _compare_section(_compare_sample_title(title, len(frame), count))
        tbl = Table(box=None)
        for col in columns:
            tbl.add_column(escape(col), style="bold" if col in key_cols else None)
        for row in frame.rows(named=True):
            tbl.add_row(*[_fmt_compare_value(row[c], width=20) for c in columns])
        console.print(tbl)

    if cmp.n_dup_key:
        console.print(
            f"\n[magenta]{cmp.n_dup_key_values:,} duplicated key value(s)[/magenta] "
            f"({cmp.n_dup_key:,} rows can't be aligned); see the HTML report for details."
        )


@cli.command()
@click.argument("source", type=str)
@click.argument("target", type=str)
@click.option(
    "--key",
    "-k",
    "keys",
    multiple=True,
    help="Key column used to align rows (repeat for composite keys). Use '*' to compare as "
    "multisets of rows. Without a key, rows are compared by position.",
)
@click.option("--columns", "-c", help="Comma-separated source columns to compare")
@click.option(
    "--column-map",
    multiple=True,
    help="Renamed column as SOURCE_COLUMN=TARGET_COLUMN (repeatable)",
)
@click.option(
    "--tolerance",
    "-t",
    multiple=True,
    help="Tolerance as [COLUMN=]SPEC; SPEC is a number (absolute), a duration (1s, 500ms), or "
    "atol:X,rtol:Y (repeatable)",
)
@click.option(
    "--normalize",
    multiple=True,
    help="Normalization as COLUMN=op[,op...] with ops strip, lower, upper, "
    "collapse_whitespace, round:N (repeatable)",
)
@click.option("--null-unequal", is_flag=True, help="Treat two nulls as different values")
@click.option(
    "--schema",
    type=click.Choice(["strict", "common"]),
    default="strict",
    show_default=True,
    help="'strict': any schema difference fails all rows; 'common': compare shared columns only",
)
@click.option(
    "--dup-keys",
    type=click.Choice(["flag", "compare"]),
    default="flag",
    show_default=True,
    help="'compare' also compares rows with duplicated keys pairwise in the report",
)
@click.option("--order-by", help="Comma-separated columns defining row order (positional mode)")
@click.option(
    "--partitions",
    type=click.IntRange(min=1),
    help="Compare in N passes by key hash to bound memory use for very large tables",
)
@click.option(
    "--engine",
    type=click.Choice(["polars", "duckdb"]),
    default="polars",
    show_default=True,
    help="Engine for reading CSV/Parquet files: 'polars' is fastest, 'duckdb' uses the least "
    "memory (especially with --partitions)",
)
@click.option("--limit", default=10, show_default=True, help="Maximum sample rows shown per status")
@click.option("--output-html", type=click.Path(), help="Save the HTML comparison report to file")
@click.option(
    "--output-json", type=click.Path(), help="Save the comparison results as JSON to file"
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["text", "json"]),
    default="text",
    show_default=True,
    help="Terminal output: a summary ('text') or the results as JSON ('json')",
)
@click.option(
    "--no-samples",
    is_flag=True,
    help="Leave sample row values out of JSON output (e.g., for sensitive data)",
)
@click.option(
    "--exit-code/--no-exit-code",
    default=True,
    show_default=True,
    help="Exit with code 1 when the tables differ",
)
def compare(
    source: str,
    target: str,
    keys: tuple[str, ...],
    columns: str | None,
    column_map: tuple[str, ...],
    tolerance: tuple[str, ...],
    normalize: tuple[str, ...],
    null_unequal: bool,
    schema: Literal["strict", "common"],
    dup_keys: Literal["flag", "compare"],
    order_by: str | None,
    partitions: int | None,
    engine: str,
    limit: int,
    output_html: str | None,
    output_json: str | None,
    output_format: str,
    no_samples: bool,
    exit_code: bool,
) -> None:
    """
    Compare two tables row by row.

    SOURCE is the reference (expected) table and TARGET is the table to check. Each can be a CSV
    or Parquet file (scanned lazily, so large files work), a database connection string, or a
    built-in dataset name. Every row is classified as matching, changed, missing from the target,
    extra in the target, or having a duplicated key; schema differences are reported too.

    Exit codes: 0 if the tables match, 1 if they differ, 2 on error.

    Examples:

    \b
      pb compare source.csv target.csv --key id
      pb compare old.parquet new.parquet -k id -t amount=rtol:1e-6 --output-html diff.html
      pb compare a.csv b.csv -k region -k date --schema common --format json
      pb compare big_a.csv big_b.csv -k id --engine duckdb --partitions 8
    """
    try:
        duckdb_con = None
        if engine == "duckdb":
            if not _is_lib_present("duckdb"):
                raise ImportError("`--engine duckdb` requires the 'duckdb' package.")
            import duckdb

            duckdb_con = duckdb.connect()

        keys_arg: Any = list(keys) if keys else None
        if keys_arg == ["*"]:
            keys_arg = "*"

        cmp = pb.compare(
            _compare_load_source(source, duckdb_con),
            _compare_load_source(target, duckdb_con),
            keys=keys_arg,
            columns=_split_csv_option(columns),
            column_map=_parse_compare_column_map(column_map),
            tolerance=_parse_compare_tolerance(tolerance),
            normalize=_parse_compare_normalize(normalize),
            null_equal=not null_unequal,
            schema=schema,
            dup_keys=dup_keys,
            order_by=_split_csv_option(order_by),
            partitions=partitions,
            source_name=source,
            target_name=target,
        )

        if output_format == "json":
            click.echo(cmp.to_json(samples=not no_samples, limit=limit))
        else:
            _rich_print_comparison(cmp, limit=limit)

        if output_html:
            html_content = cmp.get_tabular_report(limit=limit).as_raw_html()
            Path(output_html).write_text(html_content, encoding="utf-8")
            if output_format == "text":
                console.print(f"[green]✓[/green] HTML report saved to: {output_html}")

        if output_json:
            Path(output_json).write_text(
                cmp.to_json(samples=not no_samples, limit=limit), encoding="utf-8"
            )
            if output_format == "text":
                console.print(f"[green]✓[/green] JSON results saved to: {output_json}")

    except click.ClickException:
        raise
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(2)

    if exit_code and not cmp.identical:
        sys.exit(1)


@cli.command()
def datasets() -> None:
    """
    List available built-in datasets.
    """
    from rich.box import SIMPLE_HEAD

    datasets_info = [(name, info["dims"], info["description"]) for name, info in DATASETS.items()]

    table = Table(
        title="Available Pointblank Datasets", show_header=True, header_style="bold magenta"
    )

    # Create the datasets table
    table = Table(
        title="Available Pointblank Datasets",
        show_header=True,
        header_style="bold magenta",
        box=SIMPLE_HEAD,
        title_style="bold cyan",
        title_justify="left",
    )

    table.add_column("Dataset Name", style="cyan", no_wrap=True)
    table.add_column("Dimensions", style="green")
    table.add_column("Description", style="white")

    for name, dims, desc in datasets_info:
        table.add_row(name, dims, desc)

    console.print(table)
    console.print("\n[dim]Use these dataset names directly with any pb CLI command.[/dim]")
    console.print("[dim]Example: pb preview small_table[/dim]")


@cli.command()
def requirements() -> None:
    """
    Check installed dependencies and their availability.
    """
    from rich.box import SIMPLE_HEAD

    dependencies = [
        ("polars", "Polars DataFrame support"),
        ("pandas", "Pandas DataFrame support"),
        ("ibis", "Ibis backend support (DuckDB, etc.)"),
        ("duckdb", "DuckDB database support"),
        ("pyarrow", "Parquet file support"),
    ]

    # Create requirements table
    table = Table(
        title="Dependency Status",
        show_header=True,
        header_style="bold magenta",
        box=SIMPLE_HEAD,
        title_style="bold cyan",
        title_justify="left",
    )

    table.add_column("Package", style="cyan", no_wrap=True)
    table.add_column("Status", style="white")
    table.add_column("Description", style="dim")

    for package, description in dependencies:
        if _is_lib_present(package):
            status = "[green]✓ Installed[/green]"
        else:
            status = "[red]✗ Not installed[/red]"

        table.add_row(package, status, description)

    console.print(table)
    console.print("\n[dim]Install missing packages to enable additional functionality.[/dim]")


def _rich_print_missing_table_enhanced(
    gt_table: Any, original_data: Any = None, missing_info: dict | None = None
) -> None:
    """Convert a missing values GT table to Rich table with enhanced formatting and metadata.

    Args:
        gt_table: The GT table object for missing values
        original_data: The original data source to extract column types
        missing_info: Dict with metadata including source_type, table_type, total_rows, total_columns
    """
    try:
        # Extract the underlying data from the GT table
        df = None

        if hasattr(gt_table, "_tbl_data") and gt_table._tbl_data is not None:
            df = gt_table._tbl_data
        elif hasattr(gt_table, "_data") and gt_table._data is not None:
            df = gt_table._data
        elif hasattr(gt_table, "data") and gt_table.data is not None:
            df = gt_table.data

        if df is not None:
            from rich.box import SIMPLE_HEAD

            # Extract metadata from missing_info or use defaults
            source_type = "Data source"
            table_type = "unknown"
            total_rows = None
            total_columns = None

            if missing_info:
                source_type = missing_info.get("source_type", "Data source")
                table_type = missing_info.get("table_type", "unknown")
                total_rows = missing_info.get("total_rows")
                total_columns = missing_info.get("total_columns")

            # Create enhanced title matching the scan table format
            title_text = f"Missing Values / {source_type} / {table_type}"

            # Add dimensions subtitle in gray if available
            if total_rows is not None and total_columns is not None:
                title_text += f"\n[dim]{total_rows:,} rows / {total_columns} columns[/dim]"

            # Get column names
            columns = []
            try:
                if hasattr(df, "columns"):
                    columns = list(df.columns)
                elif hasattr(df, "schema"):
                    columns = list(df.schema.names)
            except Exception as e:
                console.print(f"[red]Error getting columns:[/red] {e}")
                columns = []

            if not columns:
                columns = [f"Column {i + 1}" for i in range(10)]  # Fallback

            # Get original data to extract column types
            column_types = {}
            if original_data is not None:
                try:
                    # Get column types from original data
                    if hasattr(original_data, "columns"):
                        original_columns = list(original_data.columns)
                        column_types = _get_column_dtypes(original_data, original_columns)
                except Exception as e:
                    console.print(f"[red]Error getting column types:[/red] {e}")
                    pass  # Use empty dict as fallback

            # Add columns to Rich table with special formatting for missing values table
            sector_columns = [col for col in columns if col != "columns" and col.isdigit()]

            # Print the title first
            console.print()
            console.print(f"[bold cyan]{title_text}[/bold cyan]")

            # Show the custom spanner header if we have sector columns
            if sector_columns:
                # Create a custom header line that shows the spanner
                header_parts = []
                header_parts.append(" " * 20)  # Space for Column header
                header_parts.append(" " * 10)  # Space for Type header

                # Left-align "Row Sectors" with the first numbered column
                row_sectors_text = "Row Sectors"
                header_parts.append(row_sectors_text)

                # Print the custom spanner header
                console.print("[dim]" + "  ".join(header_parts) + "[/dim]")

                # Add a horizontal rule below the spanner
                rule_parts = []
                rule_parts.append(" " * 20)  # Space for Column header
                rule_parts.append(" " * 10)  # Space for Type header

                # Use a fixed width horizontal rule for "Row Sectors"
                horizontal_rule = "─" * 20
                rule_parts.append(horizontal_rule)

                # Print the horizontal rule
                console.print("[dim]" + "  ".join(rule_parts) + "[/dim]")

            # Create the missing values table WITHOUT the title (since we printed it above)
            rich_table = Table(
                show_header=True,
                header_style="bold magenta",
                box=SIMPLE_HEAD,
            )

            # Two separate columns: Column name (20 chars) and Data type (10 chars)
            rich_table.add_column("Column", style="cyan", no_wrap=True, width=20)
            rich_table.add_column("Type", style="yellow", no_wrap=True, width=10)

            # Sector columns: All same width, optimized for "100%" (4 chars + padding)
            for sector in sector_columns:
                rich_table.add_column(
                    sector,
                    style="cyan",
                    justify="center",
                    no_wrap=True,
                    width=5,  # Fixed width optimized for percentage values
                )

            # Convert data to rows with special formatting
            rows = []
            try:
                if hasattr(df, "to_dicts"):
                    data_dict = df.to_dicts()
                elif hasattr(df, "to_dict"):
                    data_dict = df.to_dict("records")
                else:
                    data_dict = []

                for i, row in enumerate(data_dict):
                    try:
                        # Each row should have: [column_name, data_type, sector1, sector2, ...]
                        column_name = str(row.get("columns", ""))

                        # Truncate column name to 20 characters with ellipsis if needed
                        if len(column_name) > 20:
                            truncated_name = column_name[:17] + "…"
                        else:
                            truncated_name = column_name

                        # Get data type for this column
                        if column_name in column_types:
                            dtype = column_types[column_name]
                            if len(dtype) > 10:
                                truncated_dtype = dtype[:9] + "…"
                            else:
                                truncated_dtype = dtype
                        else:
                            truncated_dtype = "?"

                        # Start building the row with column name and type
                        formatted_row = [escape(truncated_name), escape(truncated_dtype)]

                        # Add sector values (formatted percentages)
                        for sector in sector_columns:
                            value = row.get(sector, 0.0)
                            if isinstance(value, (int, float)):
                                formatted_row.append(_format_missing_percentage(float(value)))
                            else:
                                formatted_row.append(str(value))

                        rows.append(formatted_row)

                    except Exception as e:
                        console.print(f"[red]Error processing row {i}:[/red] {e}")
                        continue

            except Exception as e:
                console.print(f"[red]Error extracting data:[/red] {e}")
                rows = [["Error extracting data", "?", *["" for _ in sector_columns]]]

            # Add rows to Rich table
            for row in rows:
                try:
                    rich_table.add_row(*row)
                except Exception as e:
                    console.print(f"[red]Error adding row:[/red] {e}")
                    break

            # Print the Rich table (without title since we already printed it)
            console.print(rich_table)

            footer_text = (
                "[dim]Symbols: [green]●[/green] = no missing vals in sector, "
                "[red]●[/red] = all vals completely missing, "
                "[cyan]x%[/cyan] = percentage missing[/dim]"
            )
            console.print(footer_text)

        else:
            # Fallback to regular table display
            _rich_print_gt_table(gt_table)

    except Exception as e:
        console.print(f"[red]Error rendering missing values table:[/red] {e}")
        # Fallback to regular table display
        _rich_print_gt_table(gt_table)


def _rich_print_scan_table(
    scan_result: Any,
    data_source: str,
    source_type: str,
    table_type: str,
    total_rows: int | None = None,
    total_columns: int | None = None,
) -> None:
    """
    Display scan results as a Rich table in the terminal with statistical measures.

    Args:
        scan_result: The GT object from col_summary_tbl()
        data_source: Name of the data source being scanned
        source_type: Type of data source (e.g., "Pointblank dataset: small_table")
        table_type: Type of table (e.g., "polars.LazyFrame")
        total_rows: Total number of rows in the dataset
        total_columns: Total number of columns in the dataset
    """
    try:
        import re

        import narwhals as nw
        from rich.box import SIMPLE_HEAD

        # Extract the underlying DataFrame from the GT object
        # The GT object has a _tbl_data attribute that contains the DataFrame
        gt_data = scan_result._tbl_data

        # Convert to Narwhals DataFrame for consistent handling
        nw_data = nw.from_native(gt_data)

        # Convert to dictionary for easier access
        data_dict = nw_data.to_dict(as_series=False)

        # Create main scan table with missing data table styling
        # Create a comprehensive title with data source, source type, and table type
        title_text = f"Column Summary / {source_type} / {table_type}"

        # Add dimensions subtitle in gray if available
        if total_rows is not None and total_columns is not None:
            title_text += f"\n[dim]{total_rows:,} rows / {total_columns} columns[/dim]"

        # Create the scan table
        scan_table = Table(
            title=title_text,
            show_header=True,
            header_style="bold magenta",
            box=SIMPLE_HEAD,
            title_style="bold cyan",
            title_justify="left",
        )

        # Add columns with specific styling and appropriate widths
        scan_table.add_column("Column", style="cyan", no_wrap=True, width=20)
        scan_table.add_column("Type", style="yellow", no_wrap=True, width=10)
        scan_table.add_column(
            "NA", style="red", width=6, justify="right"
        )  # Adjusted for better formatting
        scan_table.add_column(
            "UQ", style="green", width=8, justify="right"
        )  # Adjusted for boolean values

        # Add statistical columns if they exist with appropriate widths
        stat_columns = []
        column_mapping = {
            "mean": ("Mean", "blue", 9),
            "std": ("SD", "blue", 9),
            "min": ("Min", "yellow", 9),
            "median": ("Med", "yellow", 9),
            "max": ("Max", "yellow", 9),
            "q_1": ("Q₁", "magenta", 8),
            "q_3": ("Q₃", "magenta", 9),
            "iqr": ("IQR", "magenta", 8),
        }

        for col_key, (display_name, color, width) in column_mapping.items():
            if col_key in data_dict:
                scan_table.add_column(display_name, style=color, width=width, justify="right")
                stat_columns.append(col_key)

        # Helper function to extract column name and type from HTML
        def extract_column_info(html_content: str) -> tuple[str, str]:
            """Extract column name and type from HTML formatted content."""
            # Extract column name from first div
            name_match = re.search(r"<div[^>]*>([^<]+)</div>", html_content)
            # (the name is HTML-escaped there, and is shown here as literal text, not Rich markup)
            column_name = escape(html.unescape(name_match.group(1))) if name_match else "Unknown"

            # Extract data type from second div (with gray color)
            type_match = re.search(r"<div[^>]*color: gray[^>]*>([^<]+)</div>", html_content)
            if type_match:
                data_type = type_match.group(1)
                # Convert to compact format using the existing function
                compact_type = _format_dtype_compact(data_type)
                data_type = compact_type
            else:
                data_type = "unknown"

            return column_name, data_type

        # Helper function to format values with improved number formatting
        def format_value(
            value: Any, is_missing: bool = False, is_unique: bool = False, max_width: int = 8
        ) -> str:
            """Format values for display with smart number formatting and HTML cleanup."""
            if value is None or (isinstance(value, str) and value.strip() == ""):
                return "[dim]—[/dim]"

            # Handle missing values indicator
            if is_missing and str(value) == "0":
                return "[green]●[/green]"  # No missing values

            # Clean up HTML formatting from the raw data
            str_val = str(value)

            # Handle multi-line values with <br> tags FIRST: take the first line (absolute number)
            if "<br>" in str_val:
                str_val = str_val.split("<br>")[0].strip()
                # For unique values, we want just the integer part
                if is_unique:
                    try:
                        # Try to extract just the integer part for unique counts
                        num_val = float(str_val)
                        return str(int(num_val))
                    except (ValueError, TypeError):
                        pass

            # Now handle HTML content (especially from boolean unique values)
            if "<" in str_val and ">" in str_val:
                # Remove HTML tags completely for cleaner display
                str_val = re.sub(r"<[^>]+>", "", str_val).strip()
                # Clean up extra whitespace
                str_val = re.sub(r"\s+", " ", str_val).strip()

            # Handle values like "2<.01": extract the first number
            if "<" in str_val and not (str_val.startswith("<") and str_val.endswith(">")):
                # Extract number before the < symbol
                before_lt = str_val.split("<")[0].strip()
                if before_lt and before_lt.replace(".", "").replace("-", "").isdigit():
                    str_val = before_lt

            # Handle boolean unique values like "T0.62F0.38": extract the more readable format
            if re.match(r"^[TF]\d+\.\d+[TF]\d+\.\d+$", str_val):
                # Extract T and F values
                t_match = re.search(r"T(\d+\.\d+)", str_val)
                f_match = re.search(r"F(\d+\.\d+)", str_val)
                if t_match and f_match:
                    t_val = float(t_match.group(1))
                    f_val = float(f_match.group(1))
                    # Show as "T0.62F0.38" but truncated if needed
                    formatted = f"T{t_val:.2f}F{f_val:.2f}"
                    if len(formatted) > max_width:
                        # Truncate to fit, showing dominant value
                        if t_val > f_val:
                            return f"T{t_val:.1f}"
                        else:
                            return f"F{f_val:.1f}"
                    return formatted

            # Try to parse as a number for better formatting
            try:
                # Try to convert to float first
                num_val = float(str_val)

                # Handle special cases
                if not math.isfinite(num_val):
                    # NaN and infinite values can't be rounded or scaled, so show them as they are
                    return str_val
                elif num_val == 0:
                    return "0"
                elif abs(num_val) == int(abs(num_val)) and abs(num_val) < 10000:
                    # Simple integers under 10000
                    return str(int(num_val))
                elif abs(num_val) >= 10000000 and abs(num_val) < 100000000:
                    # Likely dates in YYYYMMDD format: format as date-like
                    int_val = int(num_val)
                    if 19000101 <= int_val <= 29991231:  # Reasonable date range
                        str_date = str(int_val)
                        if len(str_date) == 8:
                            return (
                                f"{str_date[:4]}-{str_date[4:6]}-{str_date[6:]}"[: max_width - 1]
                                + "…"
                            )
                    # Otherwise treat as large number
                    return f"{num_val / 1000000:.1f}M"
                elif abs(num_val) >= 1000000:
                    # Large numbers: use scientific notation or M/k notation

                    if abs(num_val) >= 1000000000:
                        return f"{num_val:.1e}"
                    else:
                        return f"{num_val / 1000000:.1f}M"
                elif abs(num_val) >= 10000:
                    # Numbers >= 10k: use compact notation
                    return f"{num_val / 1000:.1f}k"
                elif abs(num_val) >= 100:
                    # Numbers 100-9999: show with minimal decimals
                    return f"{num_val:.1f}"
                elif abs(num_val) >= 10:
                    # Numbers 10-99: show with one decimal
                    return f"{num_val:.1f}"
                elif abs(num_val) >= 1:
                    # Numbers 1-9: show with two decimals
                    return f"{num_val:.2f}"
                elif abs(num_val) >= 0.01:
                    # Small numbers: show with appropriate precision
                    return f"{num_val:.2f}"
                else:
                    # Very small numbers: use scientific notation

                    return f"{num_val:.1e}"

            except (ValueError, TypeError):
                # Not a number, handle as string
                pass

            # Handle date/datetime strings: show abbreviated format
            if len(str_val) > 10 and any(char in str_val for char in ["-", "/", ":"]):
                # Likely a date/datetime, show abbreviated
                if len(str_val) > max_width:
                    return str_val[: max_width - 1] + "…"

            # General string truncation with ellipsis
            if len(str_val) > max_width:
                return str_val[: max_width - 1] + "…"

            return str_val

        # Populate table rows
        num_rows = len(data_dict["colname"])
        for i in range(num_rows):
            row_data = []

            # Column name and type from HTML content
            colname_html = data_dict["colname"][i]
            column_name, data_type = extract_column_info(colname_html)
            row_data.append(column_name)
            row_data.append(data_type)

            # Missing values (NA)
            missing_val = data_dict.get("n_missing", [None] * num_rows)[i]
            row_data.append(format_value(missing_val, is_missing=True, max_width=6))

            # Unique values (UQ)
            unique_val = data_dict.get("n_unique", [None] * num_rows)[i]
            row_data.append(format_value(unique_val, is_unique=True, max_width=8))

            # Statistical columns
            for stat_col in stat_columns:
                stat_val = data_dict.get(stat_col, [None] * num_rows)[i]
                # Use appropriate width based on column type
                if stat_col in ["q_1", "iqr"]:
                    width = 8
                elif stat_col in ["mean", "std", "min", "median", "max", "q_3"]:
                    width = 9
                else:
                    width = 8
                row_data.append(format_value(stat_val, max_width=width))

            scan_table.add_row(*row_data)

        # Display the results
        console.print()
        console.print(scan_table)

    except Exception as e:
        # Fallback to simple message if table creation fails
        console.print(f"[yellow]Scan results available for {data_source}[/yellow]")
        console.print(f"[red]Error displaying table: {str(e)}[/red]")


def _rich_print_missing_table(gt_table: Any, original_data: Any = None) -> None:
    """Convert a missing values GT table to Rich table with special formatting.

    Args:
        gt_table: The GT table object for missing values
        original_data: The original data source to extract column types
    """
    try:
        # Extract the underlying data from the GT table
        df = None

        if hasattr(gt_table, "_tbl_data") and gt_table._tbl_data is not None:
            df = gt_table._tbl_data
        elif hasattr(gt_table, "_data") and gt_table._data is not None:
            df = gt_table._data
        elif hasattr(gt_table, "data") and gt_table.data is not None:
            df = gt_table.data

        if df is not None:
            from rich.box import SIMPLE_HEAD

            # Get metadata for enhanced missing table title
            total_rows = None
            total_columns = None
            source_type = "Data source"
            table_type = "unknown"

            if original_data is not None:
                try:
                    total_rows = pb.get_row_count(original_data)
                    total_columns = pb.get_column_count(original_data)
                    table_type = _get_tbl_type(original_data)
                except Exception:
                    pass

            # Create enhanced title matching the scan table format
            title_text = f"Missing Values / {source_type} / {table_type}"

            # Add dimensions subtitle in gray if available
            if total_rows is not None and total_columns is not None:
                title_text += f"\n[dim]{total_rows:,} rows / {total_columns} columns[/dim]"

            # Create the missing values table with enhanced title
            rich_table = Table(
                title=title_text,
                show_header=True,
                header_style="bold magenta",
                box=SIMPLE_HEAD,
                title_style="bold cyan",
                title_justify="left",
            )

            # Get column names
            columns = []
            try:
                if hasattr(df, "columns"):
                    columns = list(df.columns)
                elif hasattr(df, "schema"):
                    columns = list(df.schema.names)
            except Exception as e:
                console.print(f"[red]Error getting columns:[/red] {e}")
                columns = []

            if not columns:
                columns = [f"Column {i + 1}" for i in range(10)]  # Fallback

            # Get original data to extract column types
            column_types = {}
            if original_data is not None:
                try:
                    # Get column types from original data
                    if hasattr(original_data, "columns"):
                        original_columns = list(original_data.columns)
                        column_types = _get_column_dtypes(original_data, original_columns)
                except Exception as e:
                    console.print(f"[red]Error getting column types:[/red] {e}")
                    pass  # Use empty dict as fallback

            # Add columns to Rich table with special formatting for missing values table
            sector_columns = [col for col in columns if col != "columns" and col.isdigit()]

            # Two separate columns: Column name (20 chars) and Data type (10 chars)
            rich_table.add_column("Column", style="cyan", no_wrap=True, width=20)
            rich_table.add_column("Type", style="yellow", no_wrap=True, width=10)

            # Sector columns: All same width, optimized for "100%" (4 chars + padding)
            for sector in sector_columns:
                rich_table.add_column(
                    sector,
                    style="cyan",
                    justify="center",
                    no_wrap=True,
                    width=5,  # Fixed width optimized for percentage values
                )

            # Convert data to rows with special formatting
            rows = []
            try:
                if hasattr(df, "to_dicts"):
                    data_dict = df.to_dicts()
                elif hasattr(df, "to_dict"):
                    data_dict = df.to_dict("records")
                else:
                    data_dict = []

                for i, row in enumerate(data_dict):
                    try:
                        # Each row should have: [column_name, data_type, sector1, sector2, ...]
                        column_name = str(row.get("columns", ""))

                        # Truncate column name to 20 characters with ellipsis if needed
                        if len(column_name) > 20:
                            truncated_name = column_name[:17] + "…"
                        else:
                            truncated_name = column_name

                        # Get data type for this column
                        if column_name in column_types:
                            dtype = column_types[column_name]
                            if len(dtype) > 10:
                                truncated_dtype = dtype[:9] + "…"
                            else:
                                truncated_dtype = dtype
                        else:
                            truncated_dtype = "?"

                        # Start building the row with column name and type
                        formatted_row = [escape(truncated_name), escape(truncated_dtype)]

                        # Add sector values (formatted percentages)
                        for sector in sector_columns:
                            value = row.get(sector, 0.0)
                            if isinstance(value, (int, float)):
                                formatted_row.append(_format_missing_percentage(float(value)))
                            else:
                                formatted_row.append(str(value))

                        rows.append(formatted_row)

                    except Exception as e:
                        console.print(f"[red]Error processing row {i}:[/red] {e}")
                        continue

            except Exception as e:
                console.print(f"[red]Error extracting data:[/red] {e}")
                rows = [["Error extracting data", "?", *["" for _ in sector_columns]]]

            # Add rows to Rich table
            for row in rows:
                try:
                    rich_table.add_row(*row)
                except Exception as e:
                    console.print(f"[red]Error adding row:[/red] {e}")
                    break

            # Show the table with custom spanner header if we have sector columns
            if sector_columns:
                # Create a custom header line that shows the spanner
                header_parts = []
                header_parts.append(" " * 20)  # Space for Column header
                header_parts.append(" " * 10)  # Space for Type header

                # Left-align "Row Sectors" with the first numbered column
                row_sectors_text = "Row Sectors"
                header_parts.append(row_sectors_text)

                # Print the custom spanner header
                console.print("[dim]" + "  ".join(header_parts) + "[/dim]")

                # Add a horizontal rule below the spanner
                rule_parts = []
                rule_parts.append(" " * 20)  # Space for Column header
                rule_parts.append(" " * 10)  # Space for Type header

                # Use a fixed width horizontal rule for "Row Sectors"
                horizontal_rule = "─" * 20
                rule_parts.append(horizontal_rule)

                # Print the horizontal rule
                console.print("[dim]" + "  ".join(rule_parts) + "[/dim]")

            # Print the Rich table (will handle terminal width automatically)
            console.print()
            console.print(rich_table)
            footer_text = (
                "[dim]Symbols: [green]●[/green] = no missing vals in sector, "
                "[red]●[/red] = all vals completely missing, "
                "[cyan]x%[/cyan] = percentage missing[/dim]"
            )
            console.print(footer_text)

        else:
            # Fallback to regular table display
            _rich_print_gt_table(gt_table)

    except Exception as e:
        console.print(f"[red]Error rendering missing values table:[/red] {e}")
        # Fallback to regular table display
        _rich_print_gt_table(gt_table)


def _map_parameters_to_checks(
    checks_list: list[str], columns_list: list[str], sets_list: list[str], values_list: list[float]
) -> tuple[list[str | None], list[str | None], list[float | None]]:
    """
    Map parameters to checks intelligently, handling flexible parameter ordering.

    This function distributes the provided parameters across checks based on what each check needs.
    For checks that don't need certain parameters, None/empty values are assigned.

    Args:
        checks_list: List of validation check types
        columns_list: List of column names provided by user
        sets_list: List of set values provided by user
        values_list: List of numeric values provided by user

    Returns:
        Tuple of (mapped_columns, mapped_sets, mapped_values) where each list
        has the same length as checks_list
    """
    mapped_columns: list[str | None] = []
    mapped_sets: list[str | None] = []
    mapped_values: list[float | None] = []

    # Keep track of which parameters we've used
    column_index = 0
    set_index = 0
    value_index = 0

    for check in checks_list:
        # Determine what parameters this check needs
        needs_column = check in [
            "col-vals-not-null",
            "col-exists",
            "col-vals-in-set",
            "col-vals-gt",
            "col-vals-ge",
            "col-vals-lt",
            "col-vals-le",
        ]
        needs_set = check == "col-vals-in-set"
        needs_value = check in ["col-vals-gt", "col-vals-ge", "col-vals-lt", "col-vals-le"]

        # Assign column parameter if needed
        if needs_column:
            if column_index < len(columns_list):
                mapped_columns.append(columns_list[column_index])
                column_index += 1
            else:
                mapped_columns.append(None)  # Will cause validation error later
        else:
            mapped_columns.append(None)

        # Assign set parameter if needed
        if needs_set:
            if set_index < len(sets_list):
                mapped_sets.append(sets_list[set_index])
                set_index += 1
            else:
                mapped_sets.append(None)  # Will cause validation error later
        else:
            mapped_sets.append(None)

        # Assign value parameter if needed
        if needs_value:
            if value_index < len(values_list):
                mapped_values.append(values_list[value_index])
                value_index += 1
            else:
                mapped_values.append(None)  # Will cause validation error later
        else:
            mapped_values.append(None)

    return mapped_columns, mapped_sets, mapped_values


def _resolve_column_indices(columns_list: list[str], data):
    """
    Replace any '#N' entries in columns_list with the actual column name from data (1-based).
    """
    # Get column names from the data
    if hasattr(data, "columns"):
        all_columns = list(data.columns)
    elif hasattr(data, "schema"):
        all_columns = list(data.schema.names)
    else:
        return columns_list  # Can't resolve, return as-is

    resolved = []
    for col in columns_list:
        if isinstance(col, str) and col.startswith("#"):
            try:
                idx = int(col[1:]) - 1  # 1-based to 0-based
                if 0 <= idx < len(all_columns):
                    resolved.append(all_columns[idx])
                else:
                    resolved.append(col)  # Out of range, keep as-is
            except Exception:
                resolved.append(col)  # Not a valid number, keep as-is
        else:
            resolved.append(col)
    return resolved


def _not_evaluated_message(check: str, source: str) -> str:
    """Summary message for a `pb validate` check that couldn't be evaluated."""
    return (
        f"[red]✗ Validation NOT EVALUATED: the {check} check couldn't be performed on "
        f"{source} (see the reason above)[/red]"
    )


def _display_validation_result(
    validation: Any,
    checks_list: list[str],
    columns_list: list[str | None],
    sets_list: list[str | None],
    values_list: list[float | None],
    data_source: str,
    step_index: int,
    total_checks: int,
    show_extract: bool,
    write_extract: str | None,
    limit: int,
) -> None:
    """Display a single validation result with proper formatting for single or multiple checks."""
    from rich.box import SIMPLE_HEAD

    # Get parameters for this specific check
    check = checks_list[step_index]
    column = columns_list[step_index] if step_index < len(columns_list) else None
    set_val = sets_list[step_index] if step_index < len(sets_list) else None
    value = values_list[step_index] if step_index < len(values_list) else None

    # Check if this is piped data
    is_piped_data = _is_piped_data_source(data_source)

    # Create friendly display name for data source
    if is_piped_data:
        if data_source.endswith(".parquet"):
            display_source = "Polars expression (serialized to Parquet) from `pb pl`"
        elif data_source.endswith(".csv"):
            display_source = "Polars expression (serialized to CSV) from `pb pl`"
        else:
            display_source = "Polars expression from `pb pl`"
    else:
        display_source = data_source

    # Get validation step info
    step_info = None
    if hasattr(validation, "validation_info") and len(validation.validation_info) > step_index:
        step_info = validation.validation_info[step_index]

    # Create friendly title for table
    if total_checks == 1:
        # Single check: use original title format
        if check == "rows-distinct":
            table_title = "Validation Result: Rows Distinct"
        elif check == "col-vals-not-null":
            table_title = "Validation Result: Column Values Not Null"
        elif check == "rows-complete":
            table_title = "Validation Result: Rows Complete"
        elif check == "col-exists":
            table_title = "Validation Result: Column Exists"
        elif check == "col-vals-in-set":
            table_title = "Validation Result: Column Values In Set"
        elif check == "col-vals-gt":
            table_title = "Validation Result: Column Values Greater Than"
        elif check == "col-vals-ge":
            table_title = "Validation Result: Column Values Greater Than Or Equal"
        elif check == "col-vals-lt":
            table_title = "Validation Result: Column Values Less Than"
        elif check == "col-vals-le":
            table_title = "Validation Result: Column Values Less Than Or Equal"
        else:
            table_title = f"Validation Result: {check.replace('-', ' ').title()}"
    else:
        # Multiple checks: add numbering
        if check == "rows-distinct":
            base_title = "Rows Distinct"
        elif check == "col-vals-not-null":
            base_title = "Column Values Not Null"
        elif check == "rows-complete":
            base_title = "Rows Complete"
        elif check == "col-exists":
            base_title = "Column Exists"
        elif check == "col-vals-in-set":
            base_title = "Column Values In Set"
        elif check == "col-vals-gt":
            base_title = "Column Values Greater Than"
        elif check == "col-vals-ge":
            base_title = "Column Values Greater Than Or Equal"
        elif check == "col-vals-lt":
            base_title = "Column Values Less Than"
        elif check == "col-vals-le":
            base_title = "Column Values Less Than Or Equal"
        else:
            base_title = check.replace("-", " ").title()

        table_title = f"Validation Result ({step_index + 1} of {total_checks}): {base_title}"

    # Create the validation results table
    result_table = Table(
        title=table_title,
        show_header=True,
        header_style="bold magenta",
        box=SIMPLE_HEAD,
        title_style="bold cyan",
        title_justify="left",
    )
    result_table.add_column("Property", style="cyan", no_wrap=True)
    result_table.add_column("Value", style="white")

    # Add basic info
    result_table.add_row("Data Source", display_source)
    result_table.add_row("Check Type", check)

    # Add column info for column-specific checks
    if check in [
        "col-vals-not-null",
        "col-exists",
        "col-vals-in-set",
        "col-vals-gt",
        "col-vals-ge",
        "col-vals-lt",
        "col-vals-le",
    ]:
        result_table.add_row("Column", column)

    # Add set info for col-vals-in-set check
    if check == "col-vals-in-set" and set_val:
        allowed_values = [v.strip() for v in set_val.split(",")]
        result_table.add_row("Allowed Values", ", ".join(allowed_values))

    # Add value info for range checks
    if check in ["col-vals-gt", "col-vals-ge", "col-vals-lt", "col-vals-le"] and value is not None:
        if check == "col-vals-gt":
            operator = ">"
        elif check == "col-vals-ge":
            operator = ">="
        elif check == "col-vals-lt":
            operator = "<"
        elif check == "col-vals-le":
            operator = "<="
        result_table.add_row("Comparison Value", f"{operator} {value}")

    # Get validation details
    if step_info and step_info.n_failed is None:
        # The step couldn't be evaluated (e.g., the column doesn't exist or has the wrong
        # type), so there are no test-unit counts to show
        from rich.markup import escape

        result_table.add_row("Total Rows Tested", "—")
        result_table.add_row("Passing Rows", "—")
        result_table.add_row("Failing Rows", "—")
        result_table.add_row("Result", "[red]✗ NOT EVALUATED[/red]")
        reason = _step_note_text(step_info)
        if reason:
            result_table.add_row("Reason", f"[red]{escape(reason)}[/red]")
    elif step_info:
        result_table.add_row("Total Rows Tested", f"{step_info.n:,}")
        result_table.add_row("Passing Rows", f"{step_info.n_passed:,}")
        result_table.add_row("Failing Rows", f"{step_info.n_failed:,}")

        # Check if this step passed
        step_passed = step_info.n_failed == 0

        # Overall result with color coding
        if step_passed:
            result_table.add_row("Result", "[green]✓ PASSED[/green]")
            if check == "rows-distinct":
                result_table.add_row("Duplicate Rows", "[green]None found[/green]")
            elif check == "col-vals-not-null":
                result_table.add_row("Null Values", "[green]None found[/green]")
            elif check == "rows-complete":
                result_table.add_row("Incomplete Rows", "[green]None found[/green]")
            elif check == "col-exists":
                result_table.add_row("Column Status", "[green]Column exists[/green]")
            elif check == "col-vals-in-set":
                result_table.add_row("Values Status", "[green]All values in allowed set[/green]")
            elif check == "col-vals-gt":
                result_table.add_row("Values Status", f"[green]All values > {value}[/green]")
            elif check == "col-vals-ge":
                result_table.add_row("Values Status", f"[green]All values >= {value}[/green]")
            elif check == "col-vals-lt":
                result_table.add_row("Values Status", f"[green]All values < {value}[/green]")
            elif check == "col-vals-le":
                result_table.add_row("Values Status", f"[green]All values <= {value}[/green]")
        else:
            result_table.add_row("Result", "[red]✗ FAILED[/red]")
            if check == "rows-distinct":
                result_table.add_row("Duplicate Rows", f"[red]{step_info.n_failed:,} found[/red]")
            elif check == "col-vals-not-null":
                result_table.add_row("Null Values", f"[red]{step_info.n_failed:,} found[/red]")
            elif check == "rows-complete":
                result_table.add_row("Incomplete Rows", f"[red]{step_info.n_failed:,} found[/red]")
            elif check == "col-exists":
                result_table.add_row("Column Status", "[red]Column does not exist[/red]")
            elif check == "col-vals-in-set":
                result_table.add_row("Invalid Values", f"[red]{step_info.n_failed:,} found[/red]")
            elif check == "col-vals-gt":
                result_table.add_row(
                    "Invalid Values", f"[red]{step_info.n_failed:,} values <= {value}[/red]"
                )
            elif check == "col-vals-ge":
                result_table.add_row(
                    "Invalid Values", f"[red]{step_info.n_failed:,} values < {value}[/red]"
                )
            elif check == "col-vals-lt":
                result_table.add_row(
                    "Invalid Values", f"[red]{step_info.n_failed:,} values >= {value}[/red]"
                )
            elif check == "col-vals-le":
                result_table.add_row(
                    "Invalid Values", f"[red]{step_info.n_failed:,} values > {value}[/red]"
                )

    console.print()
    console.print(result_table)

    # Show extract and summary for single check only, or if this is a failed step in multiple checks
    if total_checks == 1:
        # For single check, show extract and summary as before
        _show_extract_and_summary(
            validation,
            check,
            column,
            set_val,
            value,
            data_source,
            step_index,
            step_info,
            show_extract,
            write_extract,
            limit,
        )
    else:
        # For multiple checks, show summary panel and handle extract if needed
        if step_info and step_info.n_failed is None:
            console.print(
                Panel(
                    _not_evaluated_message(check, data_source),
                    border_style="red",
                    expand=False,
                )
            )
        elif step_info:
            step_passed = step_info.n_failed == 0
            if step_passed:
                # Create success message for this step
                if check == "rows-distinct":
                    success_message = f"[green]✓ Validation PASSED: No duplicate rows found in {data_source}[/green]"
                elif check == "col-vals-not-null":
                    success_message = f"[green]✓ Validation PASSED: No null values found in column '{column}' in {data_source}[/green]"
                elif check == "rows-complete":
                    success_message = f"[green]✓ Validation PASSED: All rows are complete (no missing values) in {data_source}[/green]"
                elif check == "col-exists":
                    success_message = f"[green]✓ Validation PASSED: Column '{column}' exists in {data_source}[/green]"
                elif check == "col-vals-in-set":
                    success_message = f"[green]✓ Validation PASSED: All values in column '{column}' are in the allowed set in {data_source}[/green]"
                elif check == "col-vals-gt":
                    success_message = f"[green]✓ Validation PASSED: All values in column '{column}' are > {value} in {data_source}[/green]"
                elif check == "col-vals-ge":
                    success_message = f"[green]✓ Validation PASSED: All values in column '{column}' are >= {value} in {data_source}[/green]"
                elif check == "col-vals-lt":
                    success_message = f"[green]✓ Validation PASSED: All values in column '{column}' are < {value} in {data_source}[/green]"
                elif check == "col-vals-le":
                    success_message = f"[green]✓ Validation PASSED: All values in column '{column}' are <= {value} in {data_source}[/green]"
                else:
                    success_message = f"[green]✓ Validation PASSED: {check} check passed for {data_source}[/green]"

                console.print(
                    Panel(
                        success_message,
                        border_style="green",
                        expand=False,
                    )
                )
            else:
                # Create failure message for this step (without tip)
                if check == "rows-distinct":
                    failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} duplicate rows found in {data_source}[/red]"
                elif check == "col-vals-not-null":
                    failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} null values found in column '{column}' in {data_source}[/red]"
                elif check == "rows-complete":
                    failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} incomplete rows found in {data_source}[/red]"
                elif check == "col-exists":
                    failure_message = f"[red]✗ Validation FAILED: Column '{column}' does not exist in {data_source}[/red]"
                elif check == "col-vals-in-set":
                    failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} invalid values found in column '{column}' in {data_source}[/red]"
                elif check == "col-vals-gt":
                    failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} values <= {value} found in column '{column}' in {data_source}[/red]"
                elif check == "col-vals-ge":
                    failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} values < {value} found in column '{column}' in {data_source}[/red]"
                elif check == "col-vals-lt":
                    failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} values >= {value} found in column '{column}' in {data_source}[/red]"
                elif check == "col-vals-le":
                    failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} values > {value} found in column '{column}' in {data_source}[/red]"
                else:
                    failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} failing rows found in {data_source}[/red]"

                console.print(
                    Panel(
                        failure_message,
                        border_style="red",
                        expand=False,
                    )
                )

                # For multiple checks, show extract if requested and this step failed
                if (show_extract or write_extract) and not step_passed:
                    _show_extract_for_multi_check(
                        validation,
                        check,
                        column,
                        set_val,
                        value,
                        data_source,
                        step_index,
                        step_info,
                        show_extract,
                        write_extract,
                        limit,
                    )


def _show_extract_for_multi_check(
    validation: Any,
    check: str,
    column: str | None,
    set_val: str | None,
    value: float | None,
    data_source: str,
    step_index: int,
    step_info: Any,
    show_extract: bool,
    write_extract: str | None,
    limit: int,
) -> None:
    """Show extract for a single validation step in multiple checks scenario."""
    # Dynamic message based on check type
    if check == "rows-distinct":
        extract_message = "[yellow]Extract of failing rows (duplicates):[/yellow]"
        row_type = "duplicate rows"
    elif check == "rows-complete":
        extract_message = "[yellow]Extract of failing rows (incomplete rows):[/yellow]"
        row_type = "incomplete rows"
    elif check == "col-exists":
        extract_message = f"[yellow]Column '{column}' does not exist in the dataset[/yellow]"
        row_type = "missing column"
    elif check == "col-vals-not-null":
        extract_message = f"[yellow]Extract of failing rows (null values in '{column}'):[/yellow]"
        row_type = "rows with null values"
    elif check == "col-vals-in-set":
        extract_message = (
            f"[yellow]Extract of failing rows (invalid values in '{column}'):[/yellow]"
        )
        row_type = "rows with invalid values"
    elif check == "col-vals-gt":
        extract_message = (
            f"[yellow]Extract of failing rows (values in '{column}' <= {value}):[/yellow]"
        )
        row_type = f"rows with values <= {value}"
    elif check == "col-vals-ge":
        extract_message = (
            f"[yellow]Extract of failing rows (values in '{column}' < {value}):[/yellow]"
        )
        row_type = f"rows with values < {value}"
    elif check == "col-vals-lt":
        extract_message = (
            f"[yellow]Extract of failing rows (values in '{column}' >= {value}):[/yellow]"
        )
        row_type = f"rows with values >= {value}"
    elif check == "col-vals-le":
        extract_message = (
            f"[yellow]Extract of failing rows (values in '{column}' > {value}):[/yellow]"
        )
        row_type = f"rows with values > {value}"
    else:
        extract_message = "[yellow]Extract of failing rows:[/yellow]"
        row_type = "failing rows"

    if show_extract:
        console.print()
        console.print(extract_message)

    # Special handling for col-exists check: no rows to show when column doesn't exist
    if check == "col-exists":
        if show_extract:
            console.print(f"[dim]The column '{column}' was not found in the dataset.[/dim]")
            console.print(
                "[dim]Use --show-extract with other check types to see failing data rows.[/dim]"
            )
        if write_extract:
            console.print("[yellow]Cannot save failing rows when column doesn't exist[/yellow]")
    else:
        try:
            # Get failing rows extract: use step_index + 1 since extracts are 1-indexed
            failing_rows = validation.get_data_extracts(i=step_index + 1, frame=True)

            if failing_rows is not None and len(failing_rows) > 0:
                if show_extract:
                    # Always limit to 10 rows for display, regardless of limit option
                    display_limit = 10
                    if len(failing_rows) > display_limit:
                        display_rows = failing_rows.head(display_limit)
                        console.print(
                            f"[dim]Showing first {display_limit} of {len(failing_rows)} {row_type}[/dim]"
                        )
                    else:
                        display_rows = failing_rows
                        console.print(f"[dim]Showing all {len(failing_rows)} {row_type}[/dim]")

                    # Create a preview table using pointblank's preview function
                    import pointblank as pb

                    preview_table = pb.preview(
                        data=display_rows,
                        n_head=min(display_limit, len(display_rows)),
                        n_tail=0,
                        limit=display_limit,
                        show_row_numbers=True,
                    )

                    # Display using our Rich table function
                    _rich_print_gt_table(preview_table, show_summary=False)

                if write_extract:
                    try:
                        from pathlib import Path

                        folder_name = write_extract

                        # Create the output folder
                        output_folder = Path(folder_name)
                        output_folder.mkdir(parents=True, exist_ok=True)

                        # Create safe filename from check type
                        safe_check_type = check.replace("-", "_")
                        filename = f"step_{step_index + 1:02d}_{safe_check_type}.csv"
                        filepath = output_folder / filename

                        # Use limit option for write_extract
                        write_rows = failing_rows
                        if len(failing_rows) > limit:
                            write_rows = failing_rows.head(limit)

                        # Save to CSV
                        if hasattr(write_rows, "write_csv"):
                            # Polars
                            write_rows.write_csv(str(filepath))
                        elif hasattr(write_rows, "to_csv"):
                            # Pandas
                            write_rows.to_csv(str(filepath), index=False)
                        else:
                            # Try converting to pandas as fallback
                            import pandas as pd

                            pd_data = pd.DataFrame(write_rows)
                            pd_data.to_csv(str(filepath), index=False)

                        rows_saved = len(write_rows) if hasattr(write_rows, "__len__") else limit
                        console.print(
                            f"[green]✓[/green] Failing rows saved to folder: {output_folder}"
                        )
                        console.print(f"[dim]  - {filename}: {rows_saved} rows[/dim]")
                    except Exception as e:
                        console.print(f"[yellow]Warning: Could not save failing rows: {e}[/yellow]")
            else:
                if show_extract:
                    console.print("[yellow]No failing rows could be extracted[/yellow]")
                if write_extract:
                    console.print("[yellow]No failing rows could be extracted to save[/yellow]")
        except Exception as e:
            if show_extract:
                console.print(f"[yellow]Could not extract failing rows: {e}[/yellow]")
            if write_extract:
                console.print(f"[yellow]Could not extract failing rows to save: {e}[/yellow]")


def _show_extract_and_summary(
    validation: Any,
    check: str,
    column: str | None,
    set_val: str | None,
    value: float | None,
    data_source: str,
    step_index: int,
    step_info: Any,
    show_extract: bool,
    write_extract: str | None,
    limit: int,
) -> None:
    """Show extract and summary for a validation step (used for single checks)."""
    step_passed = step_info.n_failed == 0 if step_info else True

    # Get the friendly display name
    is_piped_data = _is_piped_data_source(data_source)
    if is_piped_data:
        if data_source.endswith(".parquet"):
            display_source = "Polars expression (serialized to Parquet) from `pb pl`"
        elif data_source.endswith(".csv"):
            display_source = "Polars expression (serialized to CSV) from `pb pl`"
        else:
            display_source = "Polars expression from `pb pl`"
    else:
        display_source = data_source

    # A step that couldn't be evaluated has no failing rows to extract
    if step_info and step_info.n_failed is None:
        console.print()
        console.print(
            Panel(
                _not_evaluated_message(check, display_source),
                border_style="red",
                expand=False,
            )
        )
        return

    # Show extract if requested and validation failed
    if (show_extract or write_extract) and not step_passed:
        console.print()

        # Dynamic message based on check type
        if check == "rows-distinct":
            extract_message = "[yellow]Extract of failing rows (duplicates):[/yellow]"
            row_type = "duplicate rows"
        elif check == "rows-complete":
            extract_message = "[yellow]Extract of failing rows (incomplete rows):[/yellow]"
            row_type = "incomplete rows"
        elif check == "col-exists":
            extract_message = f"[yellow]Column '{column}' does not exist in the dataset[/yellow]"
            row_type = "missing column"
        elif check == "col-vals-not-null":
            extract_message = (
                f"[yellow]Extract of failing rows (null values in '{column}'):[/yellow]"
            )
            row_type = "rows with null values"
        elif check == "col-vals-in-set":
            extract_message = (
                f"[yellow]Extract of failing rows (invalid values in '{column}'):[/yellow]"
            )
            row_type = "rows with invalid values"
        elif check == "col-vals-gt":
            extract_message = (
                f"[yellow]Extract of failing rows (values in '{column}' <= {value}):[/yellow]"
            )
            row_type = f"rows with values <= {value}"
        elif check == "col-vals-ge":
            extract_message = (
                f"[yellow]Extract of failing rows (values in '{column}' < {value}):[/yellow]"
            )
            row_type = f"rows with values < {value}"
        elif check == "col-vals-lt":
            extract_message = (
                f"[yellow]Extract of failing rows (values in '{column}' >= {value}):[/yellow]"
            )
            row_type = f"rows with values >= {value}"
        elif check == "col-vals-le":
            extract_message = (
                f"[yellow]Extract of failing rows (values in '{column}' > {value}):[/yellow]"
            )
            row_type = f"rows with values > {value}"
        else:
            extract_message = "[yellow]Extract of failing rows:[/yellow]"
            row_type = "failing rows"

        if show_extract:
            console.print(extract_message)

        # Special handling for col-exists check: no rows to show when column doesn't exist
        if check == "col-exists" and not step_passed:
            if show_extract:
                console.print(f"[dim]The column '{column}' was not found in the dataset.[/dim]")
                console.print(
                    "[dim]Use --show-extract with other check types to see failing data rows.[/dim]"
                )
            if write_extract:
                console.print("[yellow]Cannot save failing rows when column doesn't exist[/yellow]")
        else:
            try:
                # Get failing rows extract: use step_index + 1 since extracts are 1-indexed
                failing_rows = validation.get_data_extracts(i=step_index + 1, frame=True)

                if failing_rows is not None and len(failing_rows) > 0:
                    if show_extract:
                        # Always limit to 10 rows for display, regardless of limit option
                        display_limit = 10
                        if len(failing_rows) > display_limit:
                            display_rows = failing_rows.head(display_limit)
                            console.print(
                                f"[dim]Showing first {display_limit} of {len(failing_rows)} {row_type}[/dim]"
                            )
                        else:
                            display_rows = failing_rows
                            console.print(f"[dim]Showing all {len(failing_rows)} {row_type}[/dim]")

                        # Create a preview table using pointblank's preview function
                        import pointblank as pb

                        preview_table = pb.preview(
                            data=display_rows,
                            n_head=min(display_limit, len(display_rows)),
                            n_tail=0,
                            limit=display_limit,
                            show_row_numbers=True,
                        )

                        # Display using our Rich table function
                        _rich_print_gt_table(preview_table, show_summary=False)

                    if write_extract:
                        try:
                            from pathlib import Path

                            folder_name = write_extract

                            # Create the output folder
                            output_folder = Path(folder_name)
                            output_folder.mkdir(parents=True, exist_ok=True)

                            # Create safe filename from check type
                            safe_check_type = check.replace("-", "_")
                            filename = f"step_{step_index + 1:02d}_{safe_check_type}.csv"
                            filepath = output_folder / filename

                            # Use limit option for write_extract
                            write_rows = failing_rows
                            if len(failing_rows) > limit:
                                write_rows = failing_rows.head(limit)

                            # Save to CSV
                            if hasattr(write_rows, "write_csv"):
                                # Polars
                                write_rows.write_csv(str(filepath))
                            elif hasattr(write_rows, "to_csv"):
                                # Pandas
                                write_rows.to_csv(str(filepath), index=False)
                            else:
                                # Try converting to pandas as fallback
                                import pandas as pd

                                pd_data = pd.DataFrame(write_rows)
                                pd_data.to_csv(str(filepath), index=False)

                            rows_saved = (
                                len(write_rows) if hasattr(write_rows, "__len__") else limit
                            )
                            console.print(
                                f"[green]✓[/green] Failing rows saved to folder: {output_folder}"
                            )
                            console.print(f"[dim]  - {filename}: {rows_saved} rows[/dim]")
                        except Exception as e:
                            console.print(
                                f"[yellow]Warning: Could not save failing rows: {e}[/yellow]"
                            )
                else:
                    if show_extract:
                        console.print("[yellow]No failing rows could be extracted[/yellow]")
                    if write_extract:
                        console.print("[yellow]No failing rows could be extracted to save[/yellow]")
            except Exception as e:
                if show_extract:
                    console.print(f"[yellow]Could not extract failing rows: {e}[/yellow]")
                if write_extract:
                    console.print(f"[yellow]Could not extract failing rows to save: {e}[/yellow]")

    # Summary message
    console.print()
    if step_passed:
        if check == "rows-distinct":
            success_message = (
                f"[green]✓ Validation PASSED: No duplicate rows found in {display_source}[/green]"
            )
        elif check == "col-vals-not-null":
            success_message = f"[green]✓ Validation PASSED: No null values found in column '{column}' in {display_source}[/green]"
        elif check == "rows-complete":
            success_message = f"[green]✓ Validation PASSED: All rows are complete (no missing values) in {display_source}[/green]"
        elif check == "col-exists":
            success_message = (
                f"[green]✓ Validation PASSED: Column '{column}' exists in {display_source}[/green]"
            )
        elif check == "col-vals-in-set":
            success_message = f"[green]✓ Validation PASSED: All values in column '{column}' are in the allowed set in {display_source}[/green]"
        elif check == "col-vals-gt":
            success_message = f"[green]✓ Validation PASSED: All values in column '{column}' are > {value} in {display_source}[/green]"
        elif check == "col-vals-ge":
            success_message = f"[green]✓ Validation PASSED: All values in column '{column}' are >= {value} in {display_source}[/green]"
        elif check == "col-vals-lt":
            success_message = f"[green]✓ Validation PASSED: All values in column '{column}' are < {value} in {display_source}[/green]"
        elif check == "col-vals-le":
            success_message = f"[green]✓ Validation PASSED: All values in column '{column}' are <= {value} in {display_source}[/green]"
        else:
            success_message = (
                f"[green]✓ Validation PASSED: {check} check passed for {display_source}[/green]"
            )

        console.print(Panel(success_message, border_style="green", expand=False))
    else:
        if step_info:
            if check == "rows-distinct":
                failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} duplicate rows found in {display_source}[/red]"
            elif check == "col-vals-not-null":
                failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} null values found in column '{column}' in {display_source}[/red]"
            elif check == "rows-complete":
                failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} incomplete rows found in {display_source}[/red]"
            elif check == "col-exists":
                failure_message = f"[red]✗ Validation FAILED: Column '{column}' does not exist in {display_source}[/red]"
            elif check == "col-vals-in-set":
                failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} invalid values found in column '{column}' in {display_source}[/red]"
            elif check == "col-vals-gt":
                failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} values <= {value} found in column '{column}' in {display_source}[/red]"
            elif check == "col-vals-ge":
                failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} values < {value} found in column '{column}' in {display_source}[/red]"
            elif check == "col-vals-lt":
                failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} values >= {value} found in column '{column}' in {display_source}[/red]"
            elif check == "col-vals-le":
                failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} values > {value} found in column '{column}' in {display_source}[/red]"
            else:
                failure_message = f"[red]✗ Validation FAILED: {step_info.n_failed:,} failing rows found in {display_source}[/red]"

            # Add hint about --show-extract if not already used (except for col-exists which has no rows to show)
            if not show_extract and check != "col-exists":
                failure_message += "\n[bright_blue]💡 Tip:[/bright_blue] [cyan]Use --show-extract to see the failing rows[/cyan]"

            console.print(Panel(failure_message, border_style="red", expand=False))
        else:
            if check == "rows-distinct":
                failure_message = (
                    f"[red]✗ Validation FAILED: Duplicate rows found in {display_source}[/red]"
                )
            elif check == "rows-complete":
                failure_message = (
                    f"[red]✗ Validation FAILED: Incomplete rows found in {display_source}[/red]"
                )
            else:
                failure_message = (
                    f"[red]✗ Validation FAILED: {check} check failed for {display_source}[/red]"
                )

            # Add hint about --show-extract if not already used
            if not show_extract:
                failure_message += "\n[bright_blue]💡 Tip:[/bright_blue] [cyan]Use --show-extract to see the failing rows[/cyan]"

            console.print(Panel(failure_message, border_style="red", expand=False))


@cli.command()
@click.argument("output_file", type=click.Path(), required=False)
def make_template(output_file: str | None) -> None:
    """
    Create a validation script or YAML configuration template.

    Creates a sample Python script or YAML configuration with examples showing how to use Pointblank
    for data validation. The template type is determined by the file extension:
    - .py files create Python script templates
    - .yaml/.yml files create YAML configuration templates

    Edit the template to add your own data loading and validation rules, then run it with 'pb run'.

    OUTPUT_FILE is the path where the template will be created.

    Examples:

    \b
    pb make-template my_validation.py        # Creates Python script template
    pb make-template my_validation.yaml      # Creates YAML config template
    pb make-template validation_template.yml # Creates YAML config template
    """
    # Handle missing output_file with concise help
    if output_file is None:
        _show_concise_help("make-template", None)
        return

    # Detect file type based on extension
    file_path = Path(output_file)
    file_extension = file_path.suffix.lower()

    is_yaml_file = file_extension in [".yaml", ".yml"]
    is_python_file = file_extension == ".py"

    if not is_yaml_file and not is_python_file:
        console.print(
            f"[yellow]Warning:[/yellow] Unknown file extension '{file_extension}'. "
            "Creating Python template by default. Use .py, .yaml, or .yml extensions for specific template types."
        )
        is_python_file = True

    if is_yaml_file:
        # Create YAML template
        example_yaml = """# Example Pointblank YAML validation configuration
#
# This YAML file demonstrates how to create validation rules for your data.
# Modify the data source and validation steps below to match your requirements.
#
# When using 'pb run' with --data option, the CLI will automatically replace
# the 'tbl' field with the provided data source.

# Data source configuration
tbl: small_table  # Replace with your data source
                  # Can be: dataset name, CSV file, Parquet file, database connection, etc.

# Optional: DataFrame library ("polars", "pandas", "duckdb")
# df_library: polars

# Optional: Table name for reporting (defaults to filename if not specified)
tbl_name: "Example Validation"

# Optional: Label for this validation run
label: "Validation Template"

# Optional: Governance metadata
# owner: "Data Engineering"
# consumers: [Analytics, Finance]
# version: "1.0.0"

# Optional: Validation thresholds (defaults shown below)
# thresholds:
#   warning: 0.05   # 5% failure rate triggers warning
#   error: 0.10     # 10% failure rate triggers error
#   critical: 0.15  # 15% failure rate triggers critical

# Validation steps to perform
steps:
  # Check for duplicate rows across all columns
  - rows_distinct

  # Check that required columns exist
  - col_exists:
      columns: [column1, column2]  # Replace with your actual column names

  # Check for null values in important columns
  - col_vals_not_null:
      columns: important_column    # Replace with your actual column name

  # Check value ranges (uncomment and modify as needed)
  # - col_vals_gt:
  #     columns: amount
  #     value: 0

  # - col_vals_between:
  #     columns: score
  #     left: 0
  #     right: 100

  # Check string patterns (uncomment and modify as needed)
  # - col_vals_regex:
  #     columns: email
  #     pattern: "^[\\w\\.-]+@[\\w\\.-]+\\.[a-zA-Z]{2,}$"

  # Check for unique values (uncomment and modify as needed)
  # - col_vals_unique:
  #     columns: id

  # Check values are in allowed set (uncomment and modify as needed)
  # - col_vals_in_set:
  #     columns: status
  #     set: [active, inactive, pending]

  # Aggregate validations (uncomment and modify as needed)
  # - col_sum_gt:
  #     columns: revenue
  #     value: 0
  #     brief: "Total revenue is positive"

  # - col_avg_between:
  #     columns: rating
  #     left: 1
  #     right: 5

  # Check null percentage (uncomment and modify as needed)
  # - col_pct_null:
  #     columns: [email, phone]
  #     value: 0.05

  # Data freshness check (uncomment and modify as needed)
  # - data_freshness:
  #     column: event_date
  #     max_age: "24h"

# Add more validation steps as needed
# See the Pointblank documentation for the full list of available validation functions
"""

        Path(output_file).write_text(example_yaml)
        console.print(f"[green]✓[/green] YAML validation template created: {output_file}")
        console.print("\nEdit the template to add your data source and validation rules, then run:")
        console.print(f"[cyan]pb run {output_file}[/cyan]")
        console.print(
            f"[cyan]pb run {output_file} --data your_data.csv[/cyan]  [dim]# Override data source[/dim]"
        )

    else:
        # Create Python template
        example_script = '''"""
Example Pointblank validation script.

This script demonstrates how to create validation rules for your data.
Modify the data loading and validation rules below to match your requirements.

When using 'pb run' with --data option, the CLI will automatically replace
the data source in your validation object with the provided data.
"""

import pointblank as pb

# Load your data (replace this with your actual data source)
# You can load from various sources:
# data = pb.load_dataset("small_table")  # Built-in dataset
# data = pd.read_csv("your_data.csv")    # CSV file
# data = pl.read_parquet("data.parquet") # Parquet file
# data = pb.load_data("database://connection") # Database

data = pb.load_dataset("small_table")  # Example with built-in dataset

# Create a validation object
validation = (
    pb.Validate(
        data=data,
        tbl_name="Example Data",
        label="Validation Example",
        thresholds=pb.Thresholds(warning=0.05, error=0.10, critical=0.15),
    )
    # Add your validation rules here
    # Example rules (modify these based on your data structure):

    # Check that specific columns exist
    # .col_exists(["column1", "column2"])

    # Check for null values
    # .col_vals_not_null(columns="important_column")

    # Check value ranges
    # .col_vals_gt(columns="amount", value=0)
    # .col_vals_between(columns="score", left=0, right=100)

    # Check string patterns
    # .col_vals_regex(columns="email", pattern=r"^[\\w\\.-]+@[\\w\\.-]+\\.[a-zA-Z]{2,}$")

    # Check unique values
    # .col_vals_unique(columns="id")

    # Finalize the validation
    .interrogate()
)
'''

        Path(output_file).write_text(example_script)
        console.print(f"[green]✓[/green] Python validation template created: {output_file}")
        console.print(
            "\nEdit the template to add your data loading and validation rules, then run:"
        )
        console.print(f"[cyan]pb run {output_file}[/cyan]")
        console.print(
            f"[cyan]pb run {output_file} --data your_data.csv[/cyan]  [dim]# Replace data source automatically[/dim]"
        )


def _validation_file_or_override(
    ctx: click.Context, param: click.Parameter, value: str | None
) -> str | None:
    """Check that the first argument is a file that exists, unless it's a Hydra override."""
    if value is None or _is_override(value):
        return value
    return str(click.Path(exists=True).convert(value, param, ctx))


def _is_override(value: str) -> bool:
    """Whether an argument is a Hydra override rather than a file (`x=1.yaml` is a file)."""
    if Path(value).exists() or Path(value).suffix.lower() in (".yaml", ".yml", ".py"):
        return False
    return "=" in value


def _split_file_and_overrides(
    validation_file: str | None, overrides: tuple[str, ...]
) -> tuple[str | None, list[str]]:
    """Move the first argument into the overrides when no file was given."""
    if validation_file is not None and _is_override(validation_file):
        return None, [validation_file, *overrides]
    return validation_file, list(overrides)


def _has_defaults_list(yaml_file: str) -> bool:
    """Whether a YAML config has a `defaults:` list, which makes it one to compose with Hydra."""
    import yaml

    try:
        config = yaml.safe_load(Path(yaml_file).read_text(encoding="utf-8"))
    except yaml.YAMLError:
        return False
    return isinstance(config, dict) and "defaults" in config


@cli.command()
@click.argument("validation_file", required=False, callback=_validation_file_or_override)
@click.argument("overrides", nargs=-1)
@click.option(
    "--data",
    type=str,
    help="Data source to replace in validation objects (Python scripts and YAML configs)",
)
@click.option(
    "--config-dir",
    type=click.Path(exists=True, file_okay=False),
    help="Directory of config groups to add to the search path of a composed YAML config",
)
@click.option("--output-html", type=click.Path(), help="Save HTML validation report to file")
@click.option("--output-json", type=click.Path(), help="Save JSON validation summary to file")
@click.option(
    "--write-results",
    type=click.Path(file_okay=False),
    help=(
        "Write a results file for each validation to this directory (for 'pb report' and "
        "MultiValidate.from_files())"
    ),
)
@click.option(
    "--show-extract", is_flag=True, help="Show extract of failing rows if validation fails"
)
@click.option(
    "--write-extract",
    type=str,
    help="Save failing rows to folders (one CSV per step). Provide base name for folder.",
)
@click.option(
    "--limit", default=500, help="Maximum number of failing rows to save to CSV (default: 500)"
)
@click.option(
    "--fail-on",
    type=click.Choice(["critical", "error", "warning", "any"], case_sensitive=False),
    help=(
        "Exit with non-zero code when validation reaches this threshold level ('any' also "
        "counts failing test units and steps that couldn't be evaluated)"
    ),
)
@click.option(
    "--allow-python",
    is_flag=True,
    help=(
        "Run Python code in a YAML config (python: blocks, the expr/pre/active shortcuts, and "
        "the _target_ objects of a composed config). "
        "The code has full access to your system, so only use this with YAML you trust"
    ),
)
def run(
    validation_file: str | None,
    overrides: tuple[str, ...],
    data: str | None,
    config_dir: str | None,
    output_html: str | None,
    output_json: str | None,
    write_results: str | None,
    show_extract: bool,
    write_extract: str | None,
    limit: int,
    fail_on: str | None,
    allow_python: bool,
) -> None:
    """
    Run a Pointblank validation script or YAML configuration.

    VALIDATION_FILE can be:
    - A Python file (.py) that defines validation logic
    - A YAML configuration file (.yaml, .yml) that defines validation steps

    Python scripts should load their own data and create validation objects.
    YAML configurations define data sources and validation steps declaratively.

    If --data is provided, it will automatically replace the data source in your
    validation objects (Python scripts) or override the 'tbl' field (YAML configs).

    Python code in a YAML config isn't run unless you use --allow-python. Only do that
    for YAML you trust, since the code runs with full access to your system (as a
    Python script does).

    A YAML config with a 'defaults:' list is composed with Hydra (this needs the 'hydra'
    extra). OVERRIDES select config group options or set values, and --config-dir adds a
    directory of config groups. Without a VALIDATION_FILE, the config is made up of the
    groups selected in OVERRIDES. Use 'pb compose' to see the composed config. A composed
    config can name Python objects with '_target_', which are imported and called, so
    these also need --allow-python.

    With --write-results, a results file is written for each validation to the
    directory (named by the time the interrogation ended and the table name), so
    that a scheduled job keeps the history of its runs for 'pb report'.

    To get started quickly, use 'pb make-template' to create templates.

    DATA can be:

    \b
    - CSV file path (e.g., data.csv)
    - Parquet file path or pattern (e.g., data.parquet, data/*.parquet)
    - GitHub URL to CSV/Parquet (e.g., https://github.com/user/repo/blob/main/data.csv)
    - Database connection string (e.g., duckdb:///path/to/db.ddb::table_name)
    - Dataset name from pointblank (small_table, game_revenue, nycflights, global_sales, training_runs)

    Examples:

    \b
    pb make-template my_validation.py  # Create a Python template
    pb run validation_script.py
    pb run validation_config.yaml
    pb run validation_script.py --data data.csv
    pb run validation_config.yaml --data small_table --output-html report.html
    pb run validation_script.py --show-extract --fail-on error
    pb run validation_config.yaml --write-extract extracts_folder --fail-on critical
    pb run validation_config.yaml --write-results results/  # Keep the run's results
    pb run trusted_config.yaml --allow-python  # Run Python code in the YAML
    pb run composed_config.yaml pointblank/thresholds=strict thresholds.warning=0.2
    pb run pointblank/tbl=small_table pointblank/checks=[ids] --config-dir config
    """
    try:
        validation_file, override_list = _split_file_and_overrides(validation_file, overrides)

        # Handle missing validation_file with concise help
        if validation_file is None and not override_list:
            _show_concise_help("run", None)
            return

        if validation_file is None:
            # Only overrides were given, so the config is composed from them alone
            is_yaml_file, is_python_file, is_composed = True, False, True
        else:
            # Detect file type based on extension
            file_path = Path(validation_file)
            file_extension = file_path.suffix.lower()

            is_yaml_file = file_extension in [".yaml", ".yml"]
            is_python_file = file_extension == ".py"

            if not is_yaml_file and not is_python_file:
                console.print(
                    f"[red]Error:[/red] Unsupported file type '{file_extension}'. "
                    "Only .py (Python scripts) and .yaml/.yml (YAML configs) are supported."
                )
                sys.exit(1)

            is_composed = is_yaml_file and _has_defaults_list(validation_file)

        if (override_list or config_dir) and not is_composed:
            console.print(
                "[red]Error:[/red] Overrides and --config-dir can only be used with a YAML "
                "config that has a 'defaults:' list, or without a validation file."
            )
            sys.exit(1)

        # Load optional data override if provided
        cli_data = None
        if data:
            with console.status(f"[bold green]Loading data from {data}..."):
                cli_data = _load_data_source(data)
                console.print(f"[green]✓[/green] Loaded data override: {data}")

        # Process based on file type
        validations: list[Any] = []

        if is_yaml_file:
            # Handle YAML configuration file
            from pointblank.yaml import YAMLValidationError, YAMLValidator, yaml_interrogate

            with console.status("[bold green]Running YAML validation..."):
                try:
                    if is_composed:
                        from pointblank.hydra import _instantiate_targets, hydra_compose

                        config = hydra_compose(
                            validation_file, overrides=override_list, config_dir=config_dir
                        )

                        if cli_data is not None:
                            console.print(
                                "[yellow]Replacing data source in YAML config with CLI data[/yellow]"
                            )
                            # The config's table isn't used, so a target that would load it
                            # isn't instantiated
                            config["tbl"] = None

                        config = _instantiate_targets(config, allow_python)

                        if cli_data is not None:
                            config["tbl"] = cli_data

                        validation = YAMLValidator().execute_workflow(
                            config, allow_python=allow_python
                        )

                    else:
                        # Only a composed config can be run without a file
                        assert validation_file is not None

                        if cli_data is not None:
                            # Load and modify YAML config to use CLI data
                            console.print(
                                "[yellow]Replacing data source in YAML config with CLI data[/yellow]"
                            )

                            validator = YAMLValidator()
                            config = validator.load_config(validation_file)

                            # Replace the 'tbl' field with our CLI data
                            # Note: We pass the CLI data object directly instead of a string
                            config["tbl"] = cli_data

                            # Build and execute validation with modified config
                            validation = validator.execute_workflow(
                                config, allow_python=allow_python
                            )

                        else:
                            # Use YAML config as-is
                            validation = yaml_interrogate(
                                validation_file, allow_python=allow_python
                            )

                    validations.append(validation)

                except YAMLValidationError as e:
                    console.print(f"[red]YAML validation error:[/red] {e}")
                    sys.exit(1)

        else:
            # Handle Python script file (only a composed config can be run without a file)
            assert validation_file is not None

            with console.status("[bold green]Running Python validation script..."):
                # Read and execute the validation script
                script_content = Path(validation_file).read_text()

                # Create a namespace with pointblank and optional CLI data
                namespace = {
                    "pb": pb,
                    "pointblank": pb,
                    "cli_data": cli_data,  # Available if --data was provided
                    "__name__": "__main__",
                    "__file__": str(Path(validation_file).resolve()),
                }

                # Execute the script
                try:
                    exec(script_content, namespace)
                except Exception as e:
                    console.print(f"[red]Error executing validation script:[/red] {e}")
                    sys.exit(1)

                # Look for validation objects in the namespace
                # Look for the 'validation' variable specifically first
                if "validation" in namespace:
                    validations.append(namespace["validation"])

                # Also look for any other validation objects
                for key, value in namespace.items():
                    if (
                        key != "validation"
                        and hasattr(value, "interrogate")
                        and hasattr(value, "validation_info")
                    ):
                        validations.append(value)
                    # Also check if it's a Validate object that has been interrogated
                    elif key != "validation" and str(type(value)).find("Validate") != -1:
                        validations.append(value)

                if not validations:
                    raise ValueError(
                        "No validation objects found in script. "
                        "Script should create Validate objects and call .interrogate() on them."
                    )

        console.print(f"[green]✓[/green] Found {len(validations)} validation object(s)")

        # Implement automatic data replacement for Python scripts only (YAML configs handle this differently)
        if cli_data is not None and is_python_file:
            # Check if we have multiple validations (this is not supported for Python scripts)
            if len(validations) > 1:
                console.print(
                    f"[red]Error: Found {len(validations)} validation objects in the Python script.[/red]"
                )
                console.print(
                    "[yellow]The --data option replaces data in ALL validation objects,[/yellow]"
                )
                console.print(
                    "[yellow]which may cause failures if validations expect different schemas.[/yellow]"
                )
                console.print("\n[cyan]Options:[/cyan]")
                console.print("  1. Split your script into separate files with one validation each")
                console.print(
                    "  2. Remove the --data option to use each validation's original data"
                )
                sys.exit(1)

            console.print(
                f"[yellow]Replacing data in {len(validations)} validation object(s) with CLI data[/yellow]"
            )

            for idx, validation in enumerate(validations, 1):
                # Check if it's a Validate object with data attribute
                if hasattr(validation, "data") and hasattr(validation, "interrogate"):
                    console.print("[cyan]Updating validation with new data source...[/cyan]")

                    # Replace the data (processing it as `Validate()` does)
                    from pointblank.validate import _process_data

                    validation.data = _process_data(cli_data)

                    # Re-interrogate with the new data (interrogation starts over from the steps
                    # as they were defined, so no results from the original data remain)
                    console.print("[cyan]Re-interrogating with new data...[/cyan]")
                    validation.interrogate()

        # Process each validation
        overall_failed = False
        overall_critical = False
        overall_error = False
        overall_warning = False
        overall_eval_error = False

        for i, validation in enumerate(validations, 1):
            if len(validations) > 1:
                console.print(f"\n[bold cyan]Validation {i}:[/bold cyan]")

            # Display summary
            _display_validation_summary(validation)

            # Check failure status
            validation_failed = False
            has_critical = False
            has_error = False
            has_warning = False

            if hasattr(validation, "validation_info") and validation.validation_info:
                for step_info in validation.validation_info:
                    if step_info.critical:
                        has_critical = True
                        overall_critical = True
                    if step_info.error:
                        has_error = True
                        overall_error = True
                    if step_info.warning:
                        has_warning = True
                        overall_warning = True
                    # Inactive steps and steps that couldn't be evaluated have no counts
                    if (step_info.n_failed or 0) > 0:
                        validation_failed = True
                        overall_failed = True
                    if step_info.eval_error:
                        overall_eval_error = True

            # Handle extract functionality for failed validations
            failed_steps = []
            if (
                validation_failed
                and hasattr(validation, "validation_info")
                and validation.validation_info
            ):
                for j, step_info in enumerate(validation.validation_info, 1):
                    if (step_info.n_failed or 0) > 0:
                        failed_steps.append((j, step_info))

            if validation_failed and failed_steps and (show_extract or write_extract):
                console.print()

                if show_extract:
                    extract_title = "Extract of failing rows from validation steps"
                    if len(validations) > 1:
                        extract_title += f" (Validation {i})"
                    console.print(f"[yellow]{extract_title}:[/yellow]")

                    for step_num, step_info in failed_steps:
                        try:
                            failing_rows = validation.get_data_extracts(i=step_num, frame=True)

                            if failing_rows is not None and len(failing_rows) > 0:
                                console.print(
                                    f"\n[cyan]Step {step_num}:[/cyan] {step_info.assertion_type}"
                                )

                                # Always limit to 10 rows for display, regardless of limit option
                                display_limit = 10
                                if len(failing_rows) > display_limit:
                                    display_rows = failing_rows.head(display_limit)
                                    console.print(
                                        f"[dim]Showing first {display_limit} of {len(failing_rows)} failing rows[/dim]"
                                    )
                                else:
                                    display_rows = failing_rows
                                    console.print(
                                        f"[dim]Showing all {len(failing_rows)} failing rows[/dim]"
                                    )

                                # Create a preview table using pointblank's preview function
                                preview_table = pb.preview(
                                    data=display_rows,
                                    n_head=min(display_limit, len(display_rows)),
                                    n_tail=0,
                                    limit=display_limit,
                                    show_row_numbers=True,
                                )

                                # Display using our Rich table function
                                _rich_print_gt_table(preview_table, show_summary=False)
                            else:
                                console.print(
                                    f"\n[cyan]Step {step_num}:[/cyan] {step_info.assertion_type}"
                                )
                                console.print("[yellow]No failing rows could be extracted[/yellow]")
                        except Exception as e:
                            console.print(
                                f"\n[cyan]Step {step_num}:[/cyan] {step_info.assertion_type}"
                            )
                            console.print(f"[yellow]Could not extract failing rows: {e}[/yellow]")

                if write_extract:
                    try:
                        folder_name = write_extract

                        # Add validation number if multiple validations
                        if len(validations) > 1:
                            folder_name = f"{folder_name}_validation_{i}"

                        # Create the output folder
                        output_folder = Path(folder_name)
                        output_folder.mkdir(parents=True, exist_ok=True)

                        saved_files = []

                        # Save each failing step to its own CSV file
                        for step_num, step_info in failed_steps:
                            try:
                                failing_rows = validation.get_data_extracts(i=step_num, frame=True)
                                if failing_rows is not None and len(failing_rows) > 0:
                                    # Create safe filename from assertion type
                                    safe_assertion_type = (
                                        step_info.assertion_type.replace(" ", "_")
                                        .replace("/", "_")
                                        .replace("\\", "_")
                                        .replace(":", "_")
                                        .replace("<", "_")
                                        .replace(">", "_")
                                        .replace("|", "_")
                                        .replace("?", "_")
                                        .replace("*", "_")
                                        .replace('"', "_")
                                    )

                                    filename = f"step_{step_num:02d}_{safe_assertion_type}.csv"
                                    filepath = output_folder / filename

                                    # Use limit for CSV output
                                    save_rows = failing_rows
                                    if hasattr(failing_rows, "head") and len(failing_rows) > limit:
                                        save_rows = failing_rows.head(limit)

                                    # Save to CSV
                                    if hasattr(save_rows, "write_csv"):
                                        # Polars
                                        save_rows.write_csv(str(filepath))
                                    elif hasattr(save_rows, "to_csv"):
                                        # Pandas
                                        save_rows.to_csv(str(filepath), index=False)
                                    else:
                                        # Try converting to pandas as fallback
                                        import pandas as pd

                                        pd_data = pd.DataFrame(save_rows)
                                        pd_data.to_csv(str(filepath), index=False)

                                    # Record the actual number of rows saved
                                    rows_saved = (
                                        len(save_rows) if hasattr(save_rows, "__len__") else limit
                                    )
                                    saved_files.append((filename, rows_saved))

                            except Exception as e:
                                console.print(
                                    f"[yellow]Warning: Could not save failing rows from step {step_num}: {e}[/yellow]"
                                )

                        if saved_files:
                            console.print(
                                f"[green]✓[/green] Failing rows saved to folder: {output_folder}"
                            )
                            for filename, row_count in saved_files:
                                console.print(f"[dim]  - {filename}: {row_count} rows[/dim]")
                        else:
                            console.print(
                                "[yellow]No failing rows could be extracted to save[/yellow]"
                            )

                    except Exception as e:
                        console.print(
                            f"[yellow]Warning: Could not save failing rows to CSV: {e}[/yellow]"
                        )

        # Save HTML and JSON outputs (combine multiple validations if needed)
        if output_html:
            try:
                if len(validations) == 1:
                    # Single validation: save directly
                    html_content = validations[0]._repr_html_()
                    Path(output_html).write_text(html_content, encoding="utf-8")
                else:
                    # Multiple validations: combine them
                    html_parts = []
                    html_parts.append("<html><body>")
                    html_parts.append("<h1>Pointblank Validation Report</h1>")

                    for i, validation in enumerate(validations, 1):
                        html_parts.append(f"<h2>Validation {i}</h2>")
                        html_parts.append(validation._repr_html_())

                    html_parts.append("</body></html>")
                    html_content = "\n".join(html_parts)
                    Path(output_html).write_text(html_content, encoding="utf-8")

                console.print(f"[green]✓[/green] HTML report saved to: {output_html}")
            except Exception as e:
                console.print(f"[yellow]Warning: Could not save HTML report: {e}[/yellow]")

        if output_json:
            try:
                if len(validations) == 1:
                    # Single validation: save directly
                    json_report = validations[0].get_json_report()
                    Path(output_json).write_text(json_report, encoding="utf-8")
                else:
                    # Multiple validations: combine them
                    import json

                    combined_report = {"validations": []}

                    for i, validation in enumerate(validations, 1):
                        validation_json = json.loads(validation.get_json_report())
                        validation_json["validation_id"] = i
                        combined_report["validations"].append(validation_json)

                    Path(output_json).write_text(
                        json.dumps(combined_report, indent=2), encoding="utf-8"
                    )

                console.print(f"[green]✓[/green] JSON summary saved to: {output_json}")
            except Exception as e:
                console.print(f"[yellow]Warning: Could not save JSON report: {e}[/yellow]")

        if write_results:
            _write_run_results(validations, write_results)

        # Check if we should fail based on threshold
        if fail_on:
            should_exit = False
            exit_reason = ""

            if fail_on.lower() == "critical" and overall_critical:
                should_exit = True
                exit_reason = "critical validation failures"
            elif fail_on.lower() == "error" and (overall_critical or overall_error):
                should_exit = True
                exit_reason = "error or critical validation failures"
            elif fail_on.lower() == "warning" and (
                overall_critical or overall_error or overall_warning
            ):
                should_exit = True
                exit_reason = "warning, error, or critical validation failures"
            elif fail_on.lower() == "any" and (overall_failed or overall_eval_error):
                should_exit = True
                if overall_failed:
                    exit_reason = "validation failures"
                else:
                    exit_reason = "steps that couldn't be evaluated"

            if should_exit:
                console.print(f"[red]Exiting with error due to {exit_reason}[/red]")
                sys.exit(1)

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


def _write_run_results(validations: list[Any], directory: str) -> None:
    # Write a results file for each interrogated validation of `pb run`, named by the time the
    # interrogation ended and the table name (so that the files of a directory sort by time)
    from pointblank._results_file import _results_record, _results_text, _write_file
    from pointblank.validate import Validate

    for i, validation in enumerate(validations, 1):
        name = f"validation {i}" if len(validations) > 1 else "the validation"
        if not isinstance(validation, Validate) or validation.time_end is None:
            console.print(
                f"[yellow]Warning: No results file was written for {name}, since it isn't an "
                "interrogated validation[/yellow]"
            )
            continue

        time_end = validation.time_end
        if time_end.tzinfo is not None:
            time_end = time_end.astimezone(datetime.timezone.utc)
        tbl_name = re.sub(r"[^A-Za-z0-9._-]+", "_", validation.tbl_name or "").strip("._")
        stem = f"{time_end:%Y%m%dT%H%M%SZ}_{tbl_name or 'validation'}"

        # A file that's already there (e.g., of a run that ended in the same second) is kept. The
        # name is taken in the same step as the file is written, so that two jobs that end at the
        # same time (and write to the same directory) can't both take it
        try:
            text = _results_text(_results_record(validation, run_id=None, metadata=None))
            filename, k = stem, 1
            while not _write_file(text, Path(directory) / f"{filename}.json", exclusive=True):
                k += 1
                filename = f"{stem}_{k}"
        except Exception as e:
            console.print(f"[yellow]Warning: Could not write the results of {name}: {e}[/yellow]")
            continue
        console.print(f"[green]✓[/green] Results saved to: {Path(directory) / f'{filename}.json'}")


# The colors of the statuses of runs and steps in the terminal (as in `pb run`)
_REPORT_STATUS_STYLES = {
    "critical": "red",
    "error": "yellow",
    "warning": "bright_black",
    "failed": "pale_green3",
    "passed": "green",
    "eval_error": "red",
    "inactive": "bright_black",
}

_SPARK_CHARS = "▁▂▃▄▅▆▇█"


def _report_paths(files: tuple[str, ...]) -> tuple[list[Path], set[Path]]:
    """
    Expand the FILES of `pb report` (files, directories, and glob patterns) into paths, with the
    paths of the files given by name.
    """
    import glob

    paths: list[Path] = []
    named: set[Path] = set()
    for item in files:
        path = Path(item)
        if path.is_dir():
            found = sorted(path.glob("*.json"))
            if not found:
                raise FileNotFoundError(f"No results files (.json) were found in {item!r}.")
        elif any(char in item for char in "*?["):
            found = [Path(file) for file in sorted(glob.glob(item))]
            if not found:
                raise FileNotFoundError(f"No files were found with {item!r}.")
        elif not path.exists():
            raise FileNotFoundError(f"Results file not found: {item}")
        else:
            found = [path]
            named.add(path)
        paths.extend(found)

    # Only results files are read, since a pickle of `write_file()` can run code when it's read
    for path in paths:
        if path.suffix.lower() == ".pkl":
            raise ValueError(
                f"{path} is a file of pb.write_file() (a Python pickle), and pb report only reads "
                "results files (.json), since reading a pickle can run code that's in it. Save "
                "the results with pb.write_results() instead, or, for pickles you trust, collect "
                "them in Python with pb.MultiValidate.from_files()."
            )
        if path.suffix.lower() != ".json":
            raise ValueError(
                f"{path} isn't a results file (.json). pb report reads the files written by "
                "pb.write_results()."
            )

    return paths, named


def _report_count_text(n: int, emphasize: bool = False) -> str:
    """A count, with zeros dimmed so that the counts that matter stand out."""
    if n == 0:
        return "[bright_black]0[/bright_black]"
    return f"[bold]{n}[/bold]" if emphasize else str(n)


def _report_health_text(score: float | None, bar_width: int = 10) -> str:
    """A health score with a small bar (an em dash without a score)."""
    if score is None:
        return "[bright_black]—[/bright_black]"
    style = "green" if score >= 90 else "yellow" if score >= 75 else "red"
    if not bar_width:
        return f"[{style}]{score:g}%[/{style}]"
    filled = round(min(score, 100) / 100 * bar_width)
    return (
        f"[{style}]{'━' * filled}[/{style}]"
        f"[bright_black]{'─' * (bar_width - filled)}[/bright_black] "
        f"[{style}]{score:g}%[/{style}]"
    )


def _report_fit(variants: list[Callable[[], Table]]) -> tuple[int, Table]:
    """The first table (from the widest to the most compact) that fits the terminal."""
    # A table is measured without a limit, since its width is otherwise capped at the terminal's
    unlimited = console.options.update_width(1_000_000)
    k, table = 0, Table()
    for k, make_table in enumerate(variants):
        table = make_table()
        if console.measure(table, options=unlimited).maximum <= console.width:
            break
    return k, table


def _report_spark_text(points: list[tuple[str, float | None]]) -> str:
    """A sparkline of fractions (from 0 to 1), each in its status color (a dot without one)."""
    chars = []
    for status, value in points:
        style = _REPORT_STATUS_STYLES[status]
        if value is None:
            chars.append(f"[{style}]·[/{style}]")
        else:
            level = min(len(_SPARK_CHARS) - 1, int(value * (len(_SPARK_CHARS) - 1) + 0.5))
            chars.append(f"[{style}]{_SPARK_CHARS[level]}[/{style}]")
    return "".join(chars)


def _report_level_text(status: str) -> str:
    """The highest threshold level reached (nothing below the warning level)."""
    if status not in ("critical", "error", "warning"):
        return ""
    style = _REPORT_STATUS_STYLES[status]
    return f"[bold {style}]{status.upper()}[/bold {style}]"


def _report_columns_text(step: Any) -> str:
    """The columns of a step, separated by commas."""
    column = step.column
    if column is None:
        return "—"
    if isinstance(column, (list, tuple)):
        return escape(", ".join(str(x) for x in column))
    return escape(str(column))


def _report_title(multi: Any, title: str | None, lang: str) -> str | None:
    """The title of the terminal report, as in the HTML report."""
    from pointblank.validate import _get_report_text

    if title is None or title == ":none:":
        return None
    if title == ":default:":
        return _get_report_text("pointblank_multi_validation_title_text", lang)
    if title == ":tbl_name:":
        tbl_names = {validation.tbl_name for validation in multi}
        return str(tbl_names.pop()) if len(tbl_names) == 1 and None not in tbl_names else None
    return title


def _report_tally_text(statuses: list[str], times: list[str], lang: str) -> str:
    """The number of rows with each status, and the times of the first and last runs."""
    from rich.text import Text

    from pointblank.multivalidate import _STATUS_ORDER, _status_label

    parts = []
    for status in _STATUS_ORDER:
        n = statuses.count(status)
        if n:
            style = _REPORT_STATUS_STYLES[status]
            parts.append(f"[{style}]●[/{style}] {n} {escape(_status_label(status, lang))}")
    times = sorted(times)
    span = times[0] if times[0] == times[-1] else f"{times[0]} – {times[-1]}"

    # The times go on a line of their own when the line would be too long
    tally = "   ".join(parts)
    line = f"{tally}   [bright_black]{span}[/bright_black]"
    if Text.from_markup(line).cell_len > console.width:
        line = f"{tally}\n[bright_black]{span}[/bright_black]"
    return line


def _rich_print_report_summary(
    multi: Any, by: str | None, title: str | None, lang: str, max_runs: int | None
) -> None:
    """Print the summary report: a row for each run (or table), those needing attention first."""
    from rich.box import SIMPLE_HEAD

    from pointblank.validate import _get_report_text
    from pointblank.multivalidate import (
        _STATUS_ORDER,
        _format_time,
        _run_health_score,
        _run_status,
        _summary_rows,
    )

    runs = list(multi)
    rows = _summary_rows(runs, by=cast(Any, by))
    rows.sort(key=lambda row: _STATUS_ORDER.index(row["status"]))

    def text(key: str) -> str:
        return _get_report_text(key, lang)

    trends = {}
    if by is not None:
        for row in rows:
            group = row["group"] if max_runs is None else row["group"][-max_runs:]
            points = []
            for k in group:
                score = _run_health_score(runs[k])
                points.append((_run_status(runs[k]), None if score is None else score / 100))
            trends[row["group"][-1]] = points

    def make_table(time: bool, bar: int, label: int, trend: int, compact: bool) -> Table:
        # `bar`, `label`, and `trend` are the widths of the health bar, the labels, and the
        # trend (no column without a label or trend width)
        table = Table(
            show_header=True, header_style="bold cyan", box=SIMPLE_HEAD, collapse_padding=compact
        )
        table.add_column("", no_wrap=True)
        if by is None:
            table.add_column("", justify="right", no_wrap=True)
        table.add_column(text("report_col_table"), no_wrap=True)
        if label:
            table.add_column(
                text("report_col_label"), max_width=label, no_wrap=True, overflow="ellipsis"
            )
        if by is not None and trend:
            table.add_column(text("report_col_runs"), justify="right", no_wrap=True)
        if time:
            table.add_column(text("report_col_time"), style="bright_black", no_wrap=True)
        for key in ("report_col_steps", "report_col_pass", "report_col_fail"):
            table.add_column(text(key), justify="right", no_wrap=True)
        # Without its bar, the score is narrower than its header, which goes on two lines
        health = text("report_health_score").upper()
        table.add_column(health if bar else health.replace(" ", "\n", 1), no_wrap=True)
        if by is not None and trend:
            table.add_column(text("report_col_trend"), no_wrap=True)
        table.add_column(text("report_col_level"), no_wrap=True)

        for row in rows:
            style = _REPORT_STATUS_STYLES[row["status"]]
            cells = [f"[{style}]●[/{style}]"]
            if by is None:
                cells.append(f"[bright_black]{row['run']}[/bright_black]")
            if row["tbl_name"]:
                cells.append(f"[bold]{escape(row['tbl_name'])}[/bold]")
            else:
                # By table, the row of the runs without a table name is marked
                cells.append("[bright_black]—[/bright_black]" if by is not None else "")
            if label:
                cells.append(escape(row["label"]) if row["label"] else "")
            if by is not None and trend:
                cells.append(str(row["runs"]))
            if time:
                cells.append(_format_time(runs[row["latest_run"] - 1]))
            cells += [
                _report_count_text(row["steps"]),
                _report_count_text(row["steps_passed"]),
                _report_count_text(row["steps_failed"], emphasize=True),
                _report_health_text(row["health_score"], bar_width=bar),
            ]
            if by is not None and trend:
                cells.append(_report_spark_text(trends[row["group"][-1]][-trend:]))
            cells.append(_report_level_text(row["status"]))
            table.add_row(*cells)
        return table

    # In a narrow terminal, the time of each run is left out first (the tally has the times of
    # the first and last runs), then the health bar and trend are shortened and the labels are
    # cut short, and last, the labels and the trend are left out
    layouts: list[dict[str, Any]] = [
        dict(time=True, bar=10, label=32, trend=len(runs), compact=False),
        dict(time=False, bar=10, label=32, trend=len(runs), compact=False),
        dict(time=False, bar=5, label=24, trend=10, compact=False),
        dict(time=False, bar=0, label=16, trend=10, compact=True),
        dict(time=False, bar=0, label=10, trend=5, compact=True),
        dict(time=False, bar=0, label=0, trend=5, compact=True),
        dict(time=False, bar=0, label=0, trend=0, compact=True),
    ]
    _, table = _report_fit([lambda layout=layout: make_table(**layout) for layout in layouts])

    heading = _report_title(multi, title=title, lang=lang)
    console.print()
    if heading:
        console.print(f"[bold]{escape(heading)}[/bold]")
    console.print(
        _report_tally_text(
            [row["status"] for row in rows], [_format_time(v) for v in runs], lang=lang
        ),
        highlight=False,
    )
    console.print(table)


def _rich_print_report_wide(
    multi: Any,
    title: str | None,
    lang: str,
    max_runs: int | None,
    values: str = "fraction",
    locale: str = "en",
) -> None:
    """Print the wide report: a row for each step and a column for each of the latest runs (with
    `values="measure"`, a row for each step that measures a value, with its measures)."""
    from rich.box import SIMPLE_HEAD

    from pointblank._report_text import _locale_marks
    from pointblank._step_keys import _measure_name
    from pointblank.validate import _get_report_text
    from pointblank.multivalidate import (
        _is_measure_row,
        _measure_text,
        _row_measures,
        _row_results,
        _run_time,
        _wide_rows,
    )

    runs = list(multi)
    first_allowed = 0 if max_runs is None else max(0, len(runs) - max_runs)
    by_measure = values == "measure"
    marks = _locale_marks(locale)

    def text(key: str) -> str:
        return _get_report_text(key, lang)

    def row_results(row: Any) -> list[Any]:
        if by_measure:
            return [None if m is None else (m.status, m.value) for m in _row_measures(row, runs)]
        return _row_results(row, runs)

    def spark_points(results: list[Any]) -> list[Any]:
        # The trend covers the runs allowed by `max_runs`, even those without a column; the
        # measures are scaled from the lowest to the highest of them
        points = [
            result for k, result in enumerate(results) if result is not None and k >= first_allowed
        ]
        if not by_measure:
            return points
        numbers = [value for _, value in points if value is not None]
        lo, hi = (min(numbers), max(numbers)) if numbers else (0, 0)
        return [
            (status, None if value is None else (value - lo) / (hi - lo) if hi > lo else 0.5)
            for status, value in points
        ]

    def make_table(first_shown: int) -> Table:
        shown = range(first_shown, len(runs))
        rows = [row for row in _wide_rows(runs) if any(k in row.steps for k in shown)]
        if by_measure:
            rows = [row for row in rows if _is_measure_row(row, runs)]
        tbl_names = list(dict.fromkeys(row.tbl_name for row in rows))
        grouped = len(tbl_names) > 1
        if grouped:
            rows.sort(key=lambda row: tbl_names.index(row.tbl_name))

        table = Table(show_header=True, header_style="bold cyan", box=SIMPLE_HEAD)
        if grouped:
            table.add_column(text("report_col_table"), style="bold", no_wrap=True)
        table.add_column(text("report_col_step"), no_wrap=True)
        table.add_column(text("report_col_columns"), max_width=24, overflow="ellipsis")
        for k in shown:
            time_end = _run_time(runs[k])
            table.add_column(
                f"{k + 1}\n[bright_black]{time_end:%m-%d}\n{time_end:%H:%M}[/bright_black]",
                justify="right",
                no_wrap=True,
            )
        table.add_column(text("report_col_trend"), no_wrap=True)

        previous = object()
        for row in rows:
            latest = max(row.steps)
            step = runs[latest].validation_info[row.steps[latest]]
            results = row_results(row)
            measure_name = _measure_name(step.assertion_type)

            cells = []
            if grouped:
                cells.append(escape(row.tbl_name or "") if row.tbl_name != previous else "")
                previous = row.tbl_name
            cells += [escape(step.assertion_type), _report_columns_text(step)]

            for k in shown:
                result = results[k]
                if result is None:
                    cells.append("")
                elif result[1] is None:
                    style = _REPORT_STATUS_STYLES[result[0]]
                    cells.append(f"[{style}]—[/{style}]")
                else:
                    status, value = result
                    style = _REPORT_STATUS_STYLES[status]
                    weight = "" if status == "passed" else "bold "
                    value_text = (
                        _measure_text(value, measure_name, marks, short=True)
                        if by_measure
                        else f"{value:.2f}"
                    )
                    cells.append(f"[{weight}{style}]{value_text}[/{weight}{style}]")

            cells.append(_report_spark_text(spark_points(results)))
            table.add_row(*cells)
        return table

    # In a narrow terminal, only the latest runs that fit have columns (at least one)
    starts = range(first_allowed, len(runs))
    k, table = _report_fit([lambda start=start: make_table(start) for start in starts])
    first_shown = starts[k]

    heading = _report_title(multi, title=title, lang=lang)
    console.print()
    if heading:
        console.print(f"[bold]{escape(heading)}[/bold]")
    if by_measure and not table.row_count:
        console.print(f"[bright_black]{escape(text('no_measure_steps_text'))}[/]", highlight=False)
        return
    console.print(table)
    if first_shown:
        left_out = (
            f"The {first_shown} earliest run{'s' if first_shown > 1 else ''} "
            f"{'are' if first_shown > 1 else 'is'} left out"
        )
        reason = (
            "use --max-runs to show more"
            if first_shown == first_allowed
            else "to fit the terminal's width"
        )
        console.print(f"[bright_black]{left_out} ({reason}).[/]", highlight=False)


def _rich_print_report_failing_steps(multi: Any, lang: str) -> None:
    """Print the failing steps of each run that had any (for the long report)."""
    from rich.box import SIMPLE_HEAD

    from pointblank.validate import _get_report_text
    from pointblank.multivalidate import _format_time, _run_status, _step_status

    def text(key: str) -> str:
        return _get_report_text(key, lang)

    for k, validation in enumerate(multi, start=1):
        steps = [
            step for step in validation.validation_info if step.eval_error or (step.n_failed or 0)
        ]
        if not steps:
            continue

        status = _run_status(validation)
        style = _REPORT_STATUS_STYLES[status]
        name = " · ".join(
            escape(str(part)) for part in (validation.tbl_name, validation.label) if part
        )
        console.print()
        console.print(
            f"[{style}]●[/{style}] [bold]{k}[/bold]"
            + (f" {name}" if name else "")
            + f"  [bright_black]{_format_time(validation)}[/bright_black]"
            + (f"  {_report_level_text(status)}" if _report_level_text(status) else ""),
            highlight=False,
        )

        table = Table(show_header=True, header_style="bold cyan", box=SIMPLE_HEAD)
        table.add_column("", style="bright_black", justify="right")
        table.add_column(text("report_col_step"), no_wrap=True)
        table.add_column(text("report_col_columns"), max_width=24, overflow="ellipsis")
        table.add_column(text("report_col_units"), justify="right")
        table.add_column(text("report_col_fail"), justify="right")
        table.add_column(text("report_col_level"), no_wrap=True)
        for step in steps:
            if step.eval_error:
                units, failed = "—", "[red]—[/red]"
            else:
                units, failed = _format_units(step.n), _format_pass_fail(step.n_failed, step.n)
            table.add_row(
                str(step.i),
                escape(step.assertion_type),
                _report_columns_text(step),
                units,
                failed,
                _report_level_text(_step_status(step)),
            )
        console.print(table)


def _report_failure(runs: list[Any], fail_on: str) -> str | None:
    """The reason to exit with an error for `--fail-on` (as in `pb run`), if there is one."""
    steps = [step for validation in runs for step in validation.validation_info]
    critical = any(step.critical for step in steps)
    error = any(step.error for step in steps)
    warning = any(step.warning for step in steps)
    failed = any((step.n_failed or 0) > 0 for step in steps)
    eval_error = any(step.eval_error for step in steps)

    fail_on = fail_on.lower()
    if fail_on == "critical" and critical:
        return "critical validation failures"
    if fail_on == "error" and (critical or error):
        return "error or critical validation failures"
    if fail_on == "warning" and (critical or error or warning):
        return "warning, error, or critical validation failures"
    if fail_on == "any" and (failed or eval_error):
        return "validation failures" if failed else "steps that couldn't be evaluated"
    return None


@cli.command()
@click.argument("files", nargs=-1, type=str)
@click.option(
    "--mode",
    type=click.Choice(["summary", "wide", "long"], case_sensitive=False),
    default="summary",
    show_default=True,
    help=(
        "The kind of report: a table of runs (summary), a table of steps by runs (wide), or each "
        "run's report (long)"
    ),
)
@click.option(
    "--by",
    type=click.Choice(["run", "tbl_name"], case_sensitive=False),
    default="run",
    show_default=True,
    help="For the summary report, a row for each run, or for each table (its latest run)",
)
@click.option(
    "--output-html", "-o", type=click.Path(), help="Save the HTML report to file (as a web page)"
)
@click.option(
    "--fail-on",
    type=click.Choice(["critical", "error", "warning", "any"], case_sensitive=False),
    help=(
        "Exit with non-zero code when a run in the report reached this threshold level ('any' "
        "also counts failing test units and steps that couldn't be evaluated)"
    ),
)
@click.option("--title", help="The title of the report (default: 'Pointblank Validations')")
@click.option("--lang", help="The language of the report, as a two-letter code (e.g., 'fr')")
@click.option(
    "--max-runs",
    type=click.IntRange(min=1),
    default=20,
    show_default=True,
    help="The number of most recent runs in the wide report (and in the trends in the terminal)",
)
@click.option(
    "--values",
    type=click.Choice(["fraction", "measure"], case_sensitive=False),
    default="fraction",
    show_default=True,
    help=(
        "What the wide report shows for each step: the fraction of test units that passed, or "
        "the value that the step measured (for the steps that measure one, like row_count_match); "
        "'measure' gives the wide report if --mode isn't given"
    ),
)
def report(
    files: tuple[str, ...],
    mode: str,
    by: str,
    output_html: str | None,
    fail_on: str | None,
    title: str | None,
    lang: str | None,
    max_runs: int,
    values: str,
) -> None:
    """
    Report on many validation runs from their results files.

    FILES are results files written by pb.write_results() (.json files), directories
    (all of their .json files are read), or glob patterns. The runs are ordered by the
    time their interrogation ended. A file of a directory or a pattern that isn't a
    results file (or can't be read) is skipped with a warning, and a run that's in
    several files (e.g., a copy) is reported once.

    Without --output-html, the report is printed as a table in the terminal. The summary
    report (the default) has a row for each run, with the runs that most need attention
    first; with --by tbl_name, it has a row for each table, with the values of its latest
    run and a trend of the health scores of its runs. The wide report has a row for each
    step and a column for each run. The long report adds the failing steps of each run.
    With --values measure, the wide report has a row for each step that measures a value
    (like the row count of row_count_match) and shows the measure of each run instead of
    the fraction of test units that passed.

    Pickles written by pb.write_file() (.pkl files) aren't read, since reading a pickle
    can run code that's in it. To report on pickles you trust, use
    pb.MultiValidate.from_files() in Python.

    With --fail-on, the exit code is 1 when the runs in the report reached the threshold
    level (every run, or with --by tbl_name in the summary report, the latest run of each
    table). Runs without a table name are shown in one row with --by tbl_name, but each of
    them counts for --fail-on, since they may be runs of different tables.

    Examples:

    \b
    pb report results/                       # Summary of every run in results/
    pb report results/ --by tbl_name         # One row for each table
    pb report "results/*.json" --mode wide   # Steps by runs
    pb report results/ --values measure      # The measures of the steps by runs
    pb report results/ -o report.html        # Save the HTML report
    pb report results/ --by tbl_name --fail-on error
    """
    try:
        if not files:
            _show_concise_help("report", None)
            return

        from pointblank.multivalidate import _summary_rows
        from pointblank.validate import _normalize_reporting_language

        mode = mode.lower()
        by_arg = "tbl_name" if by.lower() == "tbl_name" else None
        values = values.lower()
        if values == "measure":
            # The measures are only in the wide report, so it's the one given without --mode
            mode_source = click.get_current_context().get_parameter_source("mode")
            if mode_source == click.core.ParameterSource.DEFAULT:
                mode = "wide"
            elif mode != "wide":
                raise ValueError("--values measure is only for the wide report (--mode wide).")

        from pointblank._results_file import _read_runs

        # The files of a directory or a pattern that aren't results files (or can't be read) are
        # skipped with a warning, and a run that's in several files is read once
        paths, named = _report_paths(files)
        runs = _with_warnings(lambda: _read_runs(paths, named=named))
        if not runs:
            raise ValueError("None of the files are results files that can be read.")
        multi = pb.MultiValidate(*runs)
        runs = list(multi)

        report_lang = (
            _normalize_reporting_language(lang=lang)
            if lang is not None
            else runs[0]._normalized_lang()
        )
        report_title = title if title is not None else ":default:"
        report_locale = lang if lang is not None else runs[0]._normalized_locale()

        if output_html:
            gt_or_report = multi.get_tabular_report(
                mode=cast(Any, mode),
                title=report_title,
                lang=lang,
                max_runs=max_runs,
                by=cast(Any, by_arg),
                values=cast(Any, values),
            )
            if mode == "long":
                gt_or_report.write_html(output_html)
            else:
                page = gt_or_report.as_raw_html(make_page=True)
                Path(output_html).write_text(
                    _page_in_language(page, lang=report_lang), encoding="utf-8"
                )
            n = len(runs)
            console.print(
                f"[green]✓[/green] HTML report on {n} run{'s' if n != 1 else ''} saved to: "
                f"{output_html}",
                highlight=False,
            )
        elif mode == "wide":
            _rich_print_report_wide(
                multi,
                title=report_title,
                lang=report_lang,
                max_runs=max_runs,
                values=values,
                locale=report_locale,
            )
        else:
            _rich_print_report_summary(
                multi,
                by=by_arg if mode == "summary" else None,
                title=report_title,
                lang=report_lang,
                max_runs=max_runs,
            )
            if mode == "long":
                _rich_print_report_failing_steps(multi, lang=report_lang)

        if fail_on:
            # The runs in the report: by table, the latest run of each (the runs without a table
            # name may be of different tables, so each of them counts)
            checked = runs
            if mode == "summary" and by_arg is not None:
                checked = [
                    runs[row["latest_run"] - 1]
                    for row in _summary_rows(runs, by=by_arg)
                    if row["tbl_name"] is not None
                ]
                checked += [validation for validation in runs if validation.tbl_name is None]
            reason = _report_failure(checked, fail_on)
            if reason:
                console.print(f"[red]Exiting with error due to {reason}[/red]")
                sys.exit(1)

    except Exception as e:
        console.print(f"[red]Error:[/red] {escape(str(e))}", highlight=False)
        sys.exit(1)


def _file_stem(name: str, default: str) -> str:
    """A name made safe for a file name (letters, digits, dots, underscores, and dashes)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or default


def _load_standards(path: str, allow_python: bool) -> list[Any]:
    """The standard in a YAML file, or the standards of a directory (a registry)."""
    import warnings

    if not Path(path).is_dir():
        return [pb.Standard.from_yaml(path, allow_python=allow_python)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        registry = pb.StandardsRegistry(path, allow_python=allow_python)
    if not len(registry):
        raise ValueError(f"The directory {path!r} has no standards (.yaml or .yml files).")
    return list(registry)


def _standard_source(sources: tuple[str, ...]) -> Any:
    """The source of `--source`: one source, or a list of files when there are several."""
    source: Any = sources[0] if len(sources) == 1 else list(sources)
    if isinstance(source, str) and "://" in source and not Path(source).exists():
        # A database is connected to once, for all the standards
        from pointblank.standard import _connect

        source = _connect(source)
    return source


def _with_warnings(function: Callable[[], Any]) -> Any:
    """Call a function, printing its warnings (e.g., of a directory without tables) in yellow."""
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = function()
    for warning in caught:
        console.print(f"[yellow]Warning: {escape(str(warning.message))}[/yellow]", highlight=False)
    return value


def _standard_failure(result: Any, fail_on: str) -> str | None:
    """The reason to exit with an error for the `--fail-on` of `pb standard apply`."""
    if result.errors:
        n = len(result.errors)
        return f"{n} table{'s' if n != 1 else ''} that couldn't be read"
    return _report_failure(list(result), fail_on)


def _rich_print_standard_result(result: Any, lang: str) -> None:
    """Print a standard's verdict, and a row for each table (those needing attention first)."""
    from rich.box import SIMPLE_HEAD

    from pointblank._constants_translations import NOTES_TEXT
    from pointblank.multivalidate import _STATUS_ORDER, _run_not_applicable, _summary_rows
    from pointblank.validate import _get_report_text

    def text(key: str) -> str:
        return _get_report_text(key, lang)

    words = NOTES_TEXT["step_not_applicable"]
    not_applicable_text = words.get(lang, words["en"])
    unreadable_text = text("report_tables_unreadable")

    runs = list(result)
    rows = _summary_rows(runs, by=None)
    for row, validation in zip(rows, runs):
        row["not_applicable"] = _run_not_applicable(validation)
    # The tables that aren't applicable go last, since nothing was checked
    rows.sort(key=lambda row: (row["not_applicable"], _STATUS_ORDER.index(row["status"])))

    def make_table(bar: int, compact: bool) -> Table:
        table = Table(
            show_header=True, header_style="bold cyan", box=SIMPLE_HEAD, collapse_padding=compact
        )
        table.add_column("", no_wrap=True)
        table.add_column(text("report_col_table"), no_wrap=True)
        for key in ("report_col_steps", "report_col_pass", "report_col_fail"):
            table.add_column(text(key), justify="right", no_wrap=True)
        health = text("report_health_score").upper()
        table.add_column(health if bar else health.replace(" ", "\n", 1), no_wrap=True)
        table.add_column(text("report_col_level"), no_wrap=True)

        for row in rows:
            name = f"[bold]{escape(row['tbl_name'] or '')}[/bold]"
            if row["not_applicable"]:
                dim = "[bright_black]—[/bright_black]"
                table.add_row(
                    "[bright_black]○[/bright_black]",
                    name,
                    dim,
                    dim,
                    dim,
                    dim,
                    "[bright_black]N/A[/bright_black]",
                )
                continue
            style = _REPORT_STATUS_STYLES[row["status"]]
            table.add_row(
                f"[{style}]●[/{style}]",
                name,
                _report_count_text(row["steps"]),
                _report_count_text(row["steps_passed"]),
                _report_count_text(row["steps_failed"], emphasize=True),
                _report_health_text(row["health_score"], bar_width=bar),
                _report_level_text(row["status"]),
            )
        return table

    # The verdict, and the numbers of tables that passed, failed, weren't applicable, and
    # couldn't be read
    n_na = sum(1 for row in rows if row["not_applicable"])
    n_pass = sum(1 for row in rows if not row["not_applicable"] and row["status"] == "passed")
    n_fail = len(rows) - n_na - n_pass
    n_tables = len(rows) + len(result.errors)
    if result.passed:
        verdict = f"[bold white on green] {escape(text('report_col_pass'))} [/bold white on green]"
    else:
        verdict = f"[bold white on red] {escape(text('report_col_fail'))} [/bold white on red]"

    def count(caption: str, n: int) -> str:
        return f"{escape(caption.capitalize())}: [bold]{n}[/bold]"

    parts = [count(text("report_col_tables"), n_tables)]
    parts.append(f"[green]●[/green] {count(text('report_col_pass'), n_pass)}")
    parts.append(f"[red]●[/red] {count(text('report_col_fail'), n_fail)}")
    if n_na:
        parts.append(f"[bright_black]○[/bright_black] {count(not_applicable_text, n_na)}")
    if result.errors:
        parts.append(f"[red]✗[/red] {count(unreadable_text, len(result.errors))}")

    console.print()
    heading = result.standard._label() if result.standard is not None else ""
    console.print(f"{verdict}  [bold]{escape(heading)}[/bold]", highlight=False)
    console.print("   ".join(parts), highlight=False)
    if rows:
        _, table = _report_fit(
            [
                lambda bar=bar, compact=compact: make_table(bar, compact)
                for bar, compact in [(10, False), (5, False), (0, True)]
            ]
        )
        console.print(table)
    elif not result.errors:
        console.print("[bright_black]The standard applies to none of the tables.[/bright_black]")

    if result.errors:
        console.print(f"[red]{escape(unreadable_text)}:[/red]")
        width = max(len(name) for name in result.errors)
        for name, error in result.errors.items():
            message = f"{type(error).__name__}: {error}"
            console.print(
                f"  [bold]{escape(name.ljust(width))}[/bold]  "
                f"[bright_black]{escape(message)}[/bright_black]",
                highlight=False,
            )


@cli.group(name="standard")
def standard_group() -> None:
    """
    Apply data standards: validation plans written once and applied to many tables.

    A standard is a YAML file written by pb.Standard.to_yaml() (or by hand), and a
    directory of these files is a registry of standards (pb.StandardsRegistry). Each
    standard chooses the tables of a source it applies to (with its applies_to selector)
    and validates each one separately.

    Examples:

    \b
    pb standard apply email-fields.yaml --source warehouse/
    pb standard apply standards/ --source duckdb:///warehouse.ddb --fail-on error
    pb standard tables standards/ --source duckdb:///warehouse.ddb
    pb standard list standards/
    """
    pass


_SOURCE_HELP = (
    "The tables: a database connection string (without a ::table part, e.g., "
    "duckdb:///warehouse.ddb), a directory of CSV and Parquet files, a glob pattern, or a file "
    "(give --source more than once for several files)"
)

_STANDARD_ALLOW_PYTHON_HELP = (
    "Run Python code in the standards (python: blocks beyond the column and table selectors). "
    "The code has full access to your system, so only use this with standards you trust"
)


@standard_group.command(name="apply")
@click.argument("standard_path", metavar="STANDARD", type=click.Path(exists=True), required=False)
@click.option("--source", "-s", "sources", multiple=True, help=_SOURCE_HELP)
@click.option(
    "--output-html",
    "-o",
    type=click.Path(),
    help=(
        "Save the HTML report to file (with a directory of standards, a directory with a report "
        "for each standard)"
    ),
)
@click.option(
    "--write-results",
    type=click.Path(file_okay=False),
    help=(
        "Write a results file for each table's validation to this directory, for 'pb report' "
        "(with a directory of standards, a subdirectory for each standard)"
    ),
)
@click.option(
    "--fail-on",
    type=click.Choice(["critical", "error", "warning", "any"], case_sensitive=False),
    help=(
        "Exit with non-zero code when a table reached this threshold level ('any' also counts "
        "failing test units and steps that couldn't be evaluated) or a table couldn't be read"
    ),
)
@click.option("--lang", help="The language of the reports, as a two-letter code (e.g., 'fr')")
@click.option("--allow-python", is_flag=True, help=_STANDARD_ALLOW_PYTHON_HELP)
def standard_apply(
    standard_path: str | None,
    sources: tuple[str, ...],
    output_html: str | None,
    write_results: str | None,
    fail_on: str | None,
    lang: str | None,
    allow_python: bool,
) -> None:
    """
    Apply a standard (or a directory of standards) to the tables of a source.

    STANDARD is a YAML file of a standard, or a directory of them (a registry, whose
    subdirectories are read too). Each standard validates the tables of the source that
    its applies_to selector chooses, and a summary of each standard's result is printed:
    its verdict and a row for each table.

    With --output-html, the HTML report of the result is saved. With a directory of
    standards, --output-html is a directory, and each standard's report is saved in it
    (named by the standard). With --write-results, a results file is written for each
    table's validation, so that a scheduled job keeps the history of its runs for
    'pb report'.

    Python code in a standard (beyond the column and table selectors, which are always
    read) isn't run unless you use --allow-python.

    Examples:

    \b
    pb standard apply email-fields.yaml --source landing/
    pb standard apply email-fields.yaml -s orders.parquet -s customers.parquet
    pb standard apply standards/ --source duckdb:///warehouse.ddb -o reports/
    pb standard apply standards/ --source duckdb:///warehouse.ddb --fail-on error
    pb standard apply standards/ --source "landing/*.parquet" --write-results results/
    """
    try:
        if standard_path is None or not sources:
            _show_concise_help("standard apply", None)
            return

        from pointblank.validate import _normalize_reporting_language

        is_registry = Path(standard_path).is_dir()
        standards = _load_standards(standard_path, allow_python=allow_python)
        source = _standard_source(sources)
        results = [_with_warnings(lambda s=standard: s.apply(source)) for standard in standards]

        for result in results:
            report_lang = (
                _normalize_reporting_language(lang=lang)
                if lang is not None
                else (list(result)[0]._normalized_lang() if len(result) else "en")
            )
            _rich_print_standard_result(result, lang=report_lang)

        if output_html:
            for result in results:
                if not len(result):
                    console.print(
                        "[yellow]Warning: No HTML report was saved for "
                        f"{escape(result.standard._label())}, since none of the tables were "
                        "validated[/yellow]",
                        highlight=False,
                    )
                    continue
                path = Path(output_html)
                if is_registry:
                    path = path / f"{_file_stem(result.standard.name, 'standard')}.html"
                path.parent.mkdir(parents=True, exist_ok=True)
                result.get_tabular_report(lang=lang).write_html(str(path))
                console.print(f"[green]✓[/green] HTML report saved to: {path}", highlight=False)

        if write_results:
            for result in results:
                directory = Path(write_results)
                if is_registry:
                    directory = directory / _file_stem(result.standard.name, "standard")
                directory.mkdir(parents=True, exist_ok=True)
                _write_run_results(list(result), str(directory))

        if fail_on:
            for result in results:
                reason = _standard_failure(result, fail_on)
                if reason:
                    console.print(
                        f"[red]Exiting with error due to {reason} "
                        f"({escape(result.standard._label())})[/red]",
                        highlight=False,
                    )
                    sys.exit(1)

    except Exception as e:
        console.print(f"[red]Error:[/red] {escape(str(e))}", highlight=False)
        sys.exit(1)


@standard_group.command(name="tables")
@click.argument("standard_path", metavar="STANDARD", type=click.Path(exists=True), required=False)
@click.option("--source", "-s", "sources", multiple=True, help=_SOURCE_HELP)
@click.option("--allow-python", is_flag=True, help=_STANDARD_ALLOW_PYTHON_HELP)
def standard_tables(
    standard_path: str | None, sources: tuple[str, ...], allow_python: bool
) -> None:
    """
    List the tables of a source that a standard (or each of a directory of standards)
    applies to.

    The tables are found and selected with each standard's applies_to selector, without
    reading or validating any of them, so this is a quick check of a standard's selector
    before applying it.

    Examples:

    \b
    pb standard tables dimension-tables.yaml --source duckdb:///warehouse.ddb
    pb standard tables standards/ --source landing/
    """
    try:
        if standard_path is None or not sources:
            _show_concise_help("standard tables", None)
            return

        standards = _load_standards(standard_path, allow_python=allow_python)
        source = _standard_source(sources)
        for standard in standards:
            tables = _with_warnings(lambda s=standard: s.find_tables(source))
            n = len(tables)
            console.print()
            console.print(
                f"[bold]{escape(standard._label())}[/bold]  "
                f"[bright_black]{n} table{'s' if n != 1 else ''}[/bright_black]",
                highlight=False,
            )
            if not tables:
                console.print("  [bright_black]None of the tables[/bright_black]")
            for name in tables:
                console.print(f"  {escape(name)}", highlight=False)

    except Exception as e:
        console.print(f"[red]Error:[/red] {escape(str(e))}", highlight=False)
        sys.exit(1)


@standard_group.command(name="list")
@click.argument("standard_path", metavar="STANDARD", type=click.Path(exists=True), required=False)
@click.option("--allow-python", is_flag=True, help=_STANDARD_ALLOW_PYTHON_HELP)
def standard_list(standard_path: str | None, allow_python: bool) -> None:
    """
    List the standards of a directory (or the standard of a YAML file).

    Each standard is shown with its version, owner, number of steps, the tables it applies
    to, and its file. A standard that can't be read is an error, with the file named, so
    this also checks the files of a registry.

    Examples:

    \b
    pb standard list standards/
    pb standard list email-fields.yaml
    """
    try:
        if standard_path is None:
            _show_concise_help("standard list", None)
            return

        from rich.box import SIMPLE_HEAD

        standards = _load_standards(standard_path, allow_python=allow_python)
        root = Path(standard_path)
        if root.is_dir():
            # The standards of a registry are in the order of its files
            from pointblank.standard import _standard_files

            files = {}
            for file, standard in zip(_standard_files(root), standards):
                files[standard.name] = file.relative_to(root)
        else:
            files = {standards[0].name: Path(root.name)}

        table = Table(show_header=True, header_style="bold cyan", box=SIMPLE_HEAD)
        for column in ("Standard", "Version", "Owner", "Steps", "Applies to", "File"):
            table.add_column(column, justify="right" if column == "Steps" else "left")
        for standard in standards:
            table.add_row(
                f"[bold]{escape(standard.name)}[/bold]",
                escape(str(standard.version or "")),
                escape(str(standard.owner or "")),
                str(len(standard.steps)),
                escape(repr(standard.applies_to))
                if standard.applies_to is not None
                else "[bright_black]every table[/bright_black]",
                f"[bright_black]{escape(str(files[standard.name]))}[/bright_black]",
            )
        n = len(standards)
        console.print()
        console.print(f"[bold]{n} standard{'s' if n != 1 else ''}[/bold]", highlight=False)
        console.print(table)

    except Exception as e:
        console.print(f"[red]Error:[/red] {escape(str(e))}", highlight=False)
        sys.exit(1)


@cli.command()
@click.argument("validation_file", required=False, callback=_validation_file_or_override)
@click.argument("overrides", nargs=-1)
@click.option(
    "--config-dir",
    type=click.Path(exists=True, file_okay=False),
    help="Directory of config groups to add to the search path",
)
def compose(
    validation_file: str | None, overrides: tuple[str, ...], config_dir: str | None
) -> None:
    """
    Compose a YAML configuration with Hydra and print the result.

    VALIDATION_FILE is a YAML config whose 'defaults:' list selects options from config
    groups. OVERRIDES select other options or set values. Without a VALIDATION_FILE, the
    config is made up of the groups selected in OVERRIDES.

    The output is a plain YAML config with nothing left to compose, so 'pb run' gives the
    same result for it as for the composed config. The exception is a config with
    '_target_' objects, which are only made when the composed config itself is run (a
    warning says when the output has one). This needs the 'hydra' extra.

    Examples:

    \b
    pb compose composed_config.yaml
    pb compose composed_config.yaml pointblank/thresholds=strict > plain_config.yaml
    pb compose pointblank/tbl=small_table pointblank/checks=[ids] --config-dir config
    """
    import yaml

    from pointblank.hydra import hydra_compose
    from pointblank.yaml import YAMLValidationError

    validation_file, override_list = _split_file_and_overrides(validation_file, overrides)

    if validation_file is None and not override_list:
        _show_concise_help("compose", None)
        return

    try:
        config = hydra_compose(validation_file, overrides=override_list, config_dir=config_dir)
    except (YAMLValidationError, ImportError) as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)

    click.echo(yaml.safe_dump(config, sort_keys=False), nl=False)

    if _has_target(config):
        click.echo(
            "Warning: the composed config has a '_target_', which is only made into its object "
            "when the config it was composed from is run, so run that config rather than this "
            "output (with --allow-python).",
            err=True,
        )


def _has_target(value: Any) -> bool:
    """Whether a config has a mapping with a `_target_` key, anywhere in it."""
    if isinstance(value, dict):
        return "_target_" in value or any(_has_target(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_target(item) for item in value)
    return False


def _print_unified_diff(diff: str) -> None:
    """Print a unified diff with basic color coding."""
    for line in diff.splitlines():
        if line.startswith(("+++", "---")):
            console.print(f"[bold]{line}[/bold]")
        elif line.startswith("@@"):
            console.print(f"[cyan]{line}[/cyan]")
        elif line.startswith("+"):
            console.print(f"[green]{line}[/green]")
        elif line.startswith("-"):
            console.print(f"[red]{line}[/red]")
        else:
            console.print(line)


@cli.command(name="edit")
@click.argument("validation_file", type=click.Path(exists=True), required=False)
@click.option(
    "--instruction",
    "-i",
    help="Plain-English description of the change to make to the plan.",
)
@click.option(
    "--model",
    "-m",
    help="Model to use, as provider:model (e.g., anthropic:claude-opus-4-8).",
)
@click.option(
    "--data",
    "data_source",
    type=str,
    help="Optional data source used for DataScan-informed edits and validation.",
)
@click.option("--output", "-o", type=click.Path(), help="Write the revised plan to this file.")
@click.option(
    "--yes", "-y", is_flag=True, help="Write the output file without asking for confirmation."
)
def edit(
    validation_file: str | None,
    instruction: str | None,
    model: str | None,
    data_source: str | None,
    output: str | None,
    yes: bool,
) -> None:
    """
    Edit an existing validation plan with a natural-language instruction (AI Validation Editor).

    VALIDATION_FILE is a Python (.py) or YAML (.yaml/.yml) file containing a validation plan.
    The instruction is sent, along with the current plan, to the specified model; the proposed
    change is shown as a diff for review and can optionally be written to a file.

    Examples:

    \b
    pb edit plan.py -i "add a not-null check on user_id" -m anthropic:claude-opus-4-8
    pb edit plan.yaml -i "tighten the price range to 0-1000" -m openai:gpt-6-luna --data sales.csv
    pb edit plan.py -i "drop the email regex check" -m anthropic:claude-opus-4-8 -o plan2.py -y
    """
    if not validation_file:
        console.print("[red]Error:[/red] VALIDATION_FILE is required.")
        sys.exit(1)
    if not instruction:
        console.print("[red]Error:[/red] --instruction/-i is required.")
        sys.exit(1)
    if not model:
        console.print("[red]Error:[/red] --model/-m is required (e.g., anthropic:claude-opus-4-8).")
        sys.exit(1)

    try:
        data = _load_data_source(data_source) if data_source else None

        console.print(f"[dim]Editing {validation_file} with {model}...[/dim]")
        edited = pb.EditValidation(
            validation=validation_file,
            instruction=instruction,
            model=model,
            data=data,
        )

        diff = edited.diff()
        if not diff.strip():
            console.print("[yellow]The model returned no changes to the plan.[/yellow]")
        else:
            console.print(Panel.fit("Proposed changes", border_style="cyan"))
            _print_unified_diff(diff)

        changes = edited.changed_steps()
        if changes:
            added = sum(1 for c in changes if c["action"] == "add")
            removed = sum(1 for c in changes if c["action"] == "remove")
            modified = sum(1 for c in changes if c["action"] == "modify")
            console.print(f"\n[bold]{added} added, {removed} removed, {modified} modified[/bold]")

        if not edited.validate_syntax():
            console.print(
                "[yellow]Warning:[/yellow] the revised plan did not pass the syntax check. "
                "Review it carefully before use."
            )

        if output:
            if not yes:
                click.confirm(f"Write the revised plan to {output}?", abort=True)
            Path(output).write_text(edited.to_code(), encoding="utf-8")
            console.print(f"[green]Wrote revised plan to {output}[/green]")

    except click.exceptions.Abort:
        console.print("[yellow]Aborted; no file written.[/yellow]")
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


def _format_missing_percentage(value: float) -> str:
    """Format missing value percentages for display.

    Args:
        value: The percentage value (0-100)

    Returns:
        Formatted string with proper percentage display
    """
    if value == 0.0:
        return "[green]●[/green]"  # Large green circle for no missing values
    elif value == 100.0:
        return "[red]●[/red]"  # Large red circle for completely missing values
    elif value < 1.0 and value > 0:
        return "<1%"  # Less than 1%
    elif value > 99.0 and value < 100.0:
        return ">99%"  # More than 99%
    else:
        return f"{int(round(value))}%"  # Round to nearest integer with % sign


@cli.command()
@click.argument("polars_expression", type=str, required=False)
@click.option("--edit", "-e", is_flag=True, help="Open editor for multi-line input")
@click.option("--file", "-f", type=click.Path(exists=True), help="Read query from file")
@click.option(
    "--editor", help="Editor to use for --edit mode (overrides $EDITOR and auto-detection)"
)
@click.option(
    "--output-format",
    "-o",
    type=click.Choice(["preview", "scan", "missing", "info"]),
    default="preview",
    help="Output format for the result",
)
@click.option("--preview-head", default=5, help="Number of head rows for preview")
@click.option("--preview-tail", default=5, help="Number of tail rows for preview")
@click.option("--output-html", type=click.Path(), help="Save HTML output to file")
@click.option(
    "--pipe", is_flag=True, help="Output data in a format suitable for piping to other pb commands"
)
@click.option(
    "--pipe-format",
    type=click.Choice(["parquet", "csv"]),
    default="parquet",
    help="Format for piped output (default: parquet)",
)
def pl(
    polars_expression: str | None,
    edit: bool,
    file: str | None,
    editor: str | None,
    output_format: str,
    preview_head: int,
    preview_tail: int,
    output_html: str | None,
    pipe: bool,
    pipe_format: str,
) -> None:
    """
    Execute Polars expressions and display results.

    Execute Polars DataFrame operations from the command line and display
    the results using Pointblank's visualization tools.

    POLARS_EXPRESSION should be a valid Polars expression that returns a DataFrame.
    The 'pl' module is automatically imported and available.

    Examples:

    \b
    # Direct expression
    pb pl "pl.read_csv('data.csv')"
    pb pl "pl.read_csv('data.csv').select(['name', 'age'])"
    pb pl "pl.read_csv('data.csv').filter(pl.col('age') > 25)"

    \b
    # Multi-line with editor (supports multiple statements)
    pb pl --edit

    \b
    # Multi-statement code example in editor:
    # csv = pl.read_csv('data.csv')
    # result = csv.select(['name', 'age']).filter(pl.col('age') > 25)

    \b
    # Multi-line with a specific editor
    pb pl --edit --editor nano
    pb pl --edit --editor code
    pb pl --edit --editor micro

    \b
    # From file
    pb pl --file query.py

    \b
    Piping to other pb commands
    pb pl "pl.read_csv('data.csv').head(20)" --pipe | pb validate --check rows-distinct
    pb pl --edit --pipe | pb preview --head 10
    pb pl --edit --pipe | pb scan --output-html report.html
    pb pl --edit --pipe | pb missing --output-html missing_report.html

    \b
    Use --output-format to change how results are displayed:
    pb pl "pl.read_csv('data.csv')" --output-format scan
    pb pl "pl.read_csv('data.csv')" --output-format missing
    pb pl "pl.read_csv('data.csv')" --output-format info

    Note: For multi-statement code, assign your final result to a variable like 'result', 'df',
    'data', or ensure it's the last expression.
    """
    try:
        # Check if Polars is available
        if not _is_lib_present("polars"):
            console.print("[red]Error:[/red] Polars is not installed")
            console.print("\nThe 'pb pl' command requires Polars to be installed.")
            console.print("Install it with: [cyan]pip install polars[/cyan]")
            console.print("\nTo check all dependency status, run: [cyan]pb requirements[/cyan]")
            sys.exit(1)

        import polars as pl

        # Determine the source of the query
        query_code = None

        if file:
            # Read from file
            query_code = Path(file).read_text()
        elif edit:
            # Determine which editor to use
            chosen_editor = editor or _get_best_editor()

            # When piping, send editor message to stderr
            if pipe:
                print(f"Using editor: {chosen_editor}", file=sys.stderr)
            else:
                console.print(f"[dim]Using editor: {chosen_editor}[/dim]")

            # Interactive editor with custom editor
            if chosen_editor == "code":
                # Special handling for VS Code
                query_code = _edit_with_vscode()
            else:
                # Use click.edit() for terminal editors
                query_code = click.edit(
                    "# Enter your Polars query here\n"
                    "# Example:\n"
                    "# pl.read_csv('data.csv').select(['name', 'age'])\n"
                    "# pl.read_csv('data.csv').filter(pl.col('age') > 25)\n"
                    "# \n"
                    "# The result should be a Polars DataFrame or LazyFrame\n"
                    "\n",
                    editor=chosen_editor,
                )

            if query_code is None:
                if pipe:
                    print("No query entered", file=sys.stderr)
                else:
                    console.print("[yellow]No query entered[/yellow]")
                sys.exit(1)
        elif polars_expression:
            # Direct argument
            query_code = polars_expression
        else:
            # Try to read from stdin (for piping)
            if not sys.stdin.isatty():
                # Data is being piped in
                query_code = sys.stdin.read().strip()
            else:
                # No input provided and stdin is a terminal - show concise help
                _show_concise_help("pl", None)
                return

        if not query_code or not query_code.strip():
            console.print("[red]Error:[/red] Empty query")
            sys.exit(1)

        # Execute the query
        with console.status("[bold green]Executing Polars expression..."):
            namespace = {
                "pl": pl,
                "polars": pl,
                "__builtins__": __builtins__,
            }

            try:
                # Check if this is a single expression or multiple statements
                if "\n" in query_code.strip() or any(
                    keyword in query_code
                    for keyword in [
                        " = ",
                        "import",
                        "for ",
                        "if ",
                        "def ",
                        "class ",
                        "with ",
                        "try:",
                    ]
                ):
                    # Multiple statements - use exec()
                    exec(query_code, namespace)

                    # Look for the result in the namespace
                    # Try common variable names first
                    result = None
                    for var_name in ["result", "df", "data", "table", "output"]:
                        if var_name in namespace:
                            result = namespace[var_name]
                            break

                    # If no common names found, look for any DataFrame/LazyFrame
                    if result is None:
                        for key, value in namespace.items():
                            if (
                                hasattr(value, "collect") or hasattr(value, "columns")
                            ) and not key.startswith("_"):
                                result = value
                                break

                    # If still no result, get the last assigned variable (excluding builtins)
                    if result is None:
                        # Get variables that were added to namespace (excluding our imports)
                        user_vars = {
                            k: v
                            for k, v in namespace.items()
                            if k not in ["pl", "polars", "__builtins__"] and not k.startswith("_")
                        }
                        if user_vars:
                            # Get the last variable (this is a heuristic)
                            last_var = list(user_vars.keys())[-1]
                            result = user_vars[last_var]

                    if result is None:
                        if pipe:
                            print(
                                "[red]Error:[/red] Could not find result variable", file=sys.stderr
                            )
                            print(
                                "[dim]Assign your final result to a variable like 'result', 'df', or 'data'[/dim]",
                                file=sys.stderr,
                            )
                            print(
                                "[dim]Or ensure your last line returns a DataFrame[/dim]",
                                file=sys.stderr,
                            )
                        else:
                            console.print("[red]Error:[/red] Could not find result variable")
                            console.print(
                                "[dim]Assign your final result to a variable like 'result', 'df', or 'data'[/dim]"
                            )
                            console.print("[dim]Or ensure your last line returns a DataFrame[/dim]")
                        sys.exit(1)

                else:
                    # Single expression - use eval()
                    result = eval(query_code, namespace)

                # Validate result
                if not hasattr(result, "collect") and not hasattr(result, "columns"):
                    if pipe:
                        print(
                            "[red]Error:[/red] Expression must return a Polars DataFrame or LazyFrame",
                            file=sys.stderr,
                        )
                        print(f"[dim]Got: {type(result)}[/dim]", file=sys.stderr)
                    else:
                        console.print(
                            "[red]Error:[/red] Expression must return a Polars DataFrame or LazyFrame"
                        )
                        console.print(f"[dim]Got: {type(result)}[/dim]")
                    sys.exit(1)

            except Exception as e:
                # When piping, send errors to stderr so they don't interfere with the pipe
                if pipe:
                    print(f"Error executing Polars expression: {e}", file=sys.stderr)
                    print(file=sys.stderr)

                    # Create a panel with the expression(s) for better readability
                    if "\n" in query_code.strip():
                        # Multi-line expression
                        print(f"Expression(s) provided:\n{query_code}", file=sys.stderr)
                    else:
                        # Single line expression
                        print(f"Expression provided: {query_code}", file=sys.stderr)
                else:
                    # Normal error handling when not piping
                    console.print(f"[red]Error executing Polars expression:[/red] {e}")
                    console.print()

                    # Create a panel with the expression(s) for better readability
                    if "\n" in query_code.strip():
                        # Multi-line expression
                        console.print(
                            Panel(
                                query_code,
                                title="Expression(s) provided",
                                border_style="red",
                                expand=False,
                                title_align="left",
                            )
                        )
                    else:
                        # Single line expression
                        console.print(
                            Panel(
                                query_code,
                                title="Expression provided",
                                border_style="red",
                                expand=False,
                                title_align="left",
                            )
                        )

                sys.exit(1)

        # Only print success message when not piping (so it doesn't interfere with pipe output)
        if not pipe:
            console.print("[green]✓[/green] Polars expression executed successfully")

        # Process output
        if pipe:
            # Output data for piping to other commands
            _handle_pl_pipe(result, pipe_format)
        elif output_format == "preview":
            _handle_pl_preview(result, preview_head, preview_tail, output_html)
        elif output_format == "scan":
            _handle_pl_scan(result, query_code, output_html)
        elif output_format == "missing":
            _handle_pl_missing(result, query_code, output_html)
        elif output_format == "info":
            _handle_pl_info(result, query_code, output_html)
        elif output_format == "validate":
            console.print("[yellow]Validation output format not yet implemented[/yellow]")
            console.print("Use 'pb validate' with a data file for now")

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


def _handle_pl_preview(result: Any, head: int, tail: int, output_html: str | None) -> None:
    """Handle preview output for Polars results."""
    try:
        # Create preview using existing preview function
        gt_table = pb.preview(
            data=result,
            n_head=head,
            n_tail=tail,
            show_row_numbers=True,
        )

        if output_html:
            html_content = gt_table.as_raw_html()
            Path(output_html).write_text(html_content, encoding="utf-8")
            console.print(f"[green]✓[/green] HTML saved to: {output_html}")
        else:
            # Get metadata for enhanced preview
            try:
                total_rows = pb.get_row_count(result)
                total_columns = pb.get_column_count(result)
                table_type = _get_tbl_type(result)

                preview_info = {
                    "total_rows": total_rows,
                    "total_columns": total_columns,
                    "head_rows": head,
                    "tail_rows": tail,
                    "is_complete": total_rows <= (head + tail),
                    "source_type": "Polars expression",
                    "table_type": table_type,
                }

                _rich_print_gt_table(gt_table, preview_info)
            except Exception:
                # Fallback to basic display
                _rich_print_gt_table(gt_table)

    except Exception as e:
        console.print(f"[red]Error creating preview:[/red] {e}")
        sys.exit(1)


def _handle_pl_scan(result: Any, expression: str, output_html: str | None) -> None:
    """Handle scan output for Polars results."""
    try:
        scan_result = pb.col_summary_tbl(data=result)

        if output_html:
            html_content = scan_result.as_raw_html()
            Path(output_html).write_text(html_content, encoding="utf-8")
            console.print(f"[green]✓[/green] Data scan report saved to: {output_html}")
        else:
            # Get metadata for enhanced scan display
            try:
                total_rows = pb.get_row_count(result)
                total_columns = pb.get_column_count(result)
                table_type = _get_tbl_type(result)

                _rich_print_scan_table(
                    scan_result,
                    expression,
                    "Polars expression",
                    table_type,
                    total_rows,
                    total_columns,
                )
            except Exception as e:
                console.print(f"[yellow]Could not display scan summary: {e}[/yellow]")

    except Exception as e:
        console.print(f"[red]Error creating scan:[/red] {e}")
        sys.exit(1)


def _handle_pl_missing(result: Any, expression: str, output_html: str | None) -> None:
    """Handle missing values output for Polars results."""
    try:
        missing_table = pb.missing_vals_tbl(data=result)

        if output_html:
            html_content = missing_table.as_raw_html()
            Path(output_html).write_text(html_content, encoding="utf-8")
            console.print(f"[green]✓[/green] Missing values report saved to: {output_html}")
        else:
            _rich_print_missing_table(missing_table, result)

    except Exception as e:
        console.print(f"[red]Error creating missing values report:[/red] {e}")
        sys.exit(1)


def _handle_pl_info(result: Any, expression: str, output_html: str | None) -> None:
    """Handle info output for Polars results."""
    try:
        # Get basic info
        tbl_type = _get_tbl_type(result)
        row_count = pb.get_row_count(result)
        col_count = pb.get_column_count(result)

        # Get column names and types
        if hasattr(result, "columns"):
            columns = list(result.columns)
        elif hasattr(result, "schema"):
            columns = list(result.schema.names)
        else:
            columns = []

        dtypes_dict = _get_column_dtypes(result, columns)

        if output_html:
            # Create a simple HTML info page
            # TODO: Implement an improved version of this in the Python API and then
            # use that here
            html_content = f"""
            <html><body>
            <h2>Polars Expression Info</h2>
            <p><strong>Expression:</strong> {expression}</p>
            <p><strong>Table Type:</strong> {tbl_type}</p>
            <p><strong>Rows:</strong> {row_count:,}</p>
            <p><strong>Columns:</strong> {col_count:,}</p>
            <h3>Column Details</h3>
            <ul>
            {"".join(f"<li>{col}: {dtypes_dict.get(col, '?')}</li>" for col in columns)}
            </ul>
            </body></html>
            """
            Path(output_html).write_text(html_content, encoding="utf-8")
            console.print(f"[green]✓[/green] HTML info saved to: {output_html}")
        else:
            # Display info table
            from rich.box import SIMPLE_HEAD

            info_table = Table(
                title="Polars Expression Info",
                show_header=True,
                header_style="bold magenta",
                box=SIMPLE_HEAD,
                title_style="bold cyan",
                title_justify="left",
            )
            info_table.add_column("Property", style="cyan", no_wrap=True)
            info_table.add_column("Value", style="green")

            info_table.add_row("Expression", expression)
            # Capitalize "polars" to "Polars" for consistency with pb info command
            display_tbl_type = (
                tbl_type.replace("polars", "Polars") if "polars" in tbl_type.lower() else tbl_type
            )
            info_table.add_row("Table Type", display_tbl_type)
            info_table.add_row("Rows", f"{row_count:,}")
            info_table.add_row("Columns", f"{col_count:,}")

            console.print()
            console.print(info_table)

            # Show column details
            if columns:
                console.print("\n[bold cyan]Column Details:[/bold cyan]")
                for col in columns[:10]:  # Show first 10 columns
                    dtype = dtypes_dict.get(col, "?")
                    console.print(f"  • {col}: [yellow]{dtype}[/yellow]")

                if len(columns) > 10:
                    console.print(f"  ... and {len(columns) - 10} more columns")

    except Exception as e:
        console.print(f"[red]Error creating info:[/red] {e}")
        sys.exit(1)


def _handle_pl_pipe(result: Any, pipe_format: str) -> None:
    """Handle piped output from Polars results."""
    try:
        import tempfile

        # Create a temporary file to store the data
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=f".{pipe_format}", prefix="pb_pipe_", delete=False
        ) as temp_file:
            temp_path = temp_file.name

        # Write the data to the temporary file
        if pipe_format == "parquet":
            if hasattr(result, "write_parquet"):
                # Polars
                result.write_parquet(temp_path)
            elif hasattr(result, "to_parquet"):
                # Pandas
                result.to_parquet(temp_path)
            else:
                # Convert to pandas and write
                import pandas as pd

                pd_result = pd.DataFrame(result)
                pd_result.to_parquet(temp_path)
        else:  # CSV
            if hasattr(result, "write_csv"):
                # Polars
                result.write_csv(temp_path)
            elif hasattr(result, "to_csv"):
                # Pandas
                result.to_csv(temp_path, index=False)
            else:
                # Convert to pandas and write
                import pandas as pd

                pd_result = pd.DataFrame(result)
                pd_result.to_csv(temp_path, index=False)

        # Output the temporary file path to stdout for the next command
        print(temp_path)

    except Exception as e:
        print(f"[red]Error creating pipe output:[/red] {e}", file=sys.stderr)
        sys.exit(1)


def _get_best_editor() -> str:
    """Detect the best available editor on the system."""

    # Check environment variable first
    if "EDITOR" in os.environ:
        return os.environ["EDITOR"]

    # Check for common editors in order of preference
    editors = [
        "code",  # VS Code
        "micro",  # Modern terminal editor
        "nano",  # User-friendly terminal editor
        "vim",  # Vim
        "vi",  # Vi (fallback)
    ]

    for editor in editors:
        if shutil.which(editor):
            return editor

    # Ultimate fallback
    return "nano"


def _edit_with_vscode() -> str | None:
    """Edit Polars query using VS Code."""
    import subprocess
    import tempfile

    # Create a temporary Python file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", prefix="pb_pl_", delete=False) as f:
        f.write("import polars as pl\n")
        f.write("\n")
        f.write("# Enter your Polars query here\n")
        f.write("# Examples:\n")
        f.write("# \n")
        f.write("# Single expression:\n")
        f.write("# pl.read_csv('data.csv').select(['name', 'age'])\n")
        f.write("# \n")
        f.write("# Multiple statements:\n")
        f.write("# csv = pl.read_csv('data.csv')\n")
        f.write("# result = csv.select(['name', 'age']).filter(pl.col('age') > 25)\n")
        f.write("# \n")
        f.write("# For multi-statement code, assign your final result to a variable\n")
        f.write("# like 'result', 'df', 'data', or just ensure it's the last line\n")
        f.write("# \n")
        f.write("# Save and then close this file in VS Code to execute the query\n")
        f.write("\n")
        temp_file = f.name

    try:
        # Open in VS Code and wait for it to close
        result = subprocess.run(
            ["code", "--wait", temp_file], capture_output=True, text=True, timeout=300
        )

        if result.returncode != 0:
            console.print(f"[yellow]VS Code exited with code {result.returncode}[/yellow]")

        # Read the edited content
        with open(temp_file, "r") as f:
            content = f.read()

        # Remove comments, empty lines, and import statements for cleaner execution
        lines = []
        for line in content.split("\n"):
            stripped = line.strip()
            if (
                stripped
                and not stripped.startswith("#")
                and not stripped.startswith("import polars")
                and not stripped.startswith("import polars as pl")
            ):
                lines.append(line)

        return "\n".join(lines) if lines else None

    except subprocess.TimeoutExpired:
        console.print("[red]Timeout:[/red] VS Code took too long to respond")
        return None
    except subprocess.CalledProcessError as e:
        console.print(f"[red]Error:[/red] Could not open VS Code: {e}")
        return None
    except FileNotFoundError:
        console.print("[red]Error:[/red] VS Code not found in PATH")
        return None
    finally:
        # Clean up
        Path(temp_file).unlink(missing_ok=True)


def _show_concise_help(command_name: str, ctx: click.Context | None) -> None:
    """Show concise help for a command when required arguments are missing."""

    if command_name == "info":
        console.print("[bold cyan]pb info[/bold cyan] - Display information about a data source")
        console.print()
        console.print("[bold yellow]Usage:[/bold yellow]")
        console.print("  pb info data.csv")
        console.print("  pb info small_table")
        console.print()
        console.print("[dim]Shows table type, dimensions, column names, and data types[/dim]")
        console.print()
        console.print(
            "[dim]Use [bold]pb info --help[/bold] for complete options and examples[/dim]"
        )

    elif command_name == "preview":
        console.print(
            "[bold cyan]pb preview[/bold cyan] - Preview a data table showing head and tail rows"
        )
        console.print()
        console.print("[bold yellow]Usage:[/bold yellow]")
        console.print("  pb preview data.csv")
        console.print("  pb preview data.parquet --head 10 --tail 5")
        console.print()
        console.print("[bold yellow]Key Options:[/bold yellow]")
        console.print("  --head N          Number of rows from the top (default: 5)")
        console.print("  --tail N          Number of rows from the bottom (default: 5)")
        console.print("  --columns LIST    Comma-separated list of columns to display")
        console.print("  --output-html     Save HTML output to file")
        console.print()
        console.print(
            "[dim]Use [bold]pb preview --help[/bold] for complete options and examples[/dim]"
        )

    elif command_name == "scan":
        console.print(
            "[bold cyan]pb scan[/bold cyan] - Generate a comprehensive data profile report"
        )
        console.print()
        console.print("[bold yellow]Usage:[/bold yellow]")
        console.print("  pb scan data.csv")
        console.print("  pb scan data.parquet --output-html report.html")
        console.print()
        console.print("[bold yellow]Key Options:[/bold yellow]")
        console.print("  --output-html     Save HTML scan report to file")
        console.print("  --columns LIST    Comma-separated list of columns to scan")
        console.print()
        console.print(
            "[dim]Use [bold]pb scan --help[/bold] for complete options and examples[/dim]"
        )

    elif command_name == "missing":
        console.print("[bold cyan]pb missing[/bold cyan] - Generate a missing values report")
        console.print()
        console.print("[bold yellow]Usage:[/bold yellow]")
        console.print("  pb missing data.csv")
        console.print("  pb missing data.parquet --output-html missing_report.html")
        console.print()
        console.print("[bold yellow]Key Options:[/bold yellow]")
        console.print("  --output-html     Save HTML output to file")
        console.print()
        console.print(
            "[dim]Use [bold]pb missing --help[/bold] for complete options and examples[/dim]"
        )

    elif command_name == "validate":
        console.print("[bold cyan]pb validate[/bold cyan] - Perform data validation checks")
        console.print()
        console.print("[bold yellow]Usage:[/bold yellow]")
        console.print("  pb validate data.csv")
        console.print("  pb validate data.csv --check col-vals-not-null --column email")
        console.print()
        console.print("[bold yellow]Key Options:[/bold yellow]")
        console.print("  --check TYPE      Validation check type (default: rows-distinct)")
        console.print("  --column COL      Column name for column-specific checks")
        console.print("  --show-extract    Show failing rows if validation fails")
        console.print("  --list-checks     List all available validation checks")
        console.print()
        console.print(
            "[dim]Use [bold]pb validate --help[/bold] for complete options and examples[/dim]"
        )

    elif command_name == "run":
        console.print("[bold cyan]pb run[/bold cyan] - Run a Pointblank validation script")
        console.print()
        console.print("[bold yellow]Usage:[/bold yellow]")
        console.print("  pb run validation_script.py")
        console.print("  pb run validation_script.py --data data.csv")
        console.print()
        console.print("[bold yellow]Key Options:[/bold yellow]")
        console.print("  --data SOURCE     Replace data source in validation objects")
        console.print("  --output-html     Save HTML validation report to file")
        console.print("  --show-extract    Show failing rows if validation fails")
        console.print("  --fail-on LEVEL   Exit with error on critical/error/warning/any")
        console.print()
        console.print("[dim]Use [bold]pb run --help[/bold] for complete options and examples[/dim]")

    elif command_name == "compose":
        console.print(
            "[bold cyan]pb compose[/bold cyan] - Compose a YAML configuration with Hydra and "
            "print the result"
        )
        console.print()
        console.print("[bold yellow]Usage:[/bold yellow]")
        console.print("  pb compose composed_config.yaml")
        console.print("  pb compose composed_config.yaml pointblank/thresholds=strict")
        console.print(
            "  pb compose pointblank/tbl=small_table pointblank/checks=\\[ids] --config-dir config"
        )
        console.print()
        console.print(
            "[dim]Use [bold]pb compose --help[/bold] for complete options and examples[/dim]"
        )

    elif command_name == "report":
        console.print(
            "[bold cyan]pb report[/bold cyan] - Report on many validation runs from results files"
        )
        console.print()
        console.print("[bold yellow]Usage:[/bold yellow]")
        console.print("  pb report results/")
        console.print('  pb report "results/*.json" --mode wide')
        console.print()
        console.print("[bold yellow]Key Options:[/bold yellow]")
        console.print("  --mode MODE       Report kind: summary (default), wide, or long")
        console.print("  --by tbl_name     One row for each table, with its latest run")
        console.print("  -o, --output-html Save the HTML report to file")
        console.print("  --fail-on LEVEL   Exit with error on critical/error/warning/any")
        console.print()
        console.print(
            "[dim]Use [bold]pb report --help[/bold] for complete options and examples[/dim]"
        )

    elif command_name == "standard apply":
        console.print(
            "[bold cyan]pb standard apply[/bold cyan] - Apply a standard (or a directory of "
            "standards) to the tables of a source"
        )
        console.print()
        console.print("[bold yellow]Usage:[/bold yellow]")
        console.print("  pb standard apply email-fields.yaml --source landing/")
        console.print("  pb standard apply standards/ --source duckdb:///warehouse.ddb")
        console.print()
        console.print("[bold yellow]Key Options:[/bold yellow]")
        console.print("  -s, --source SRC  The tables: a connection string, directory, or files")
        console.print("  -o, --output-html Save the HTML report to file")
        console.print("  --write-results   Write a results file for each table, for pb report")
        console.print("  --fail-on LEVEL   Exit with error on critical/error/warning/any")
        console.print()
        console.print(
            "[dim]Use [bold]pb standard apply --help[/bold] for complete options and examples[/dim]"
        )

    elif command_name == "standard tables":
        console.print(
            "[bold cyan]pb standard tables[/bold cyan] - List the tables that a standard applies to"
        )
        console.print()
        console.print("[bold yellow]Usage:[/bold yellow]")
        console.print("  pb standard tables email-fields.yaml --source landing/")
        console.print("  pb standard tables standards/ --source duckdb:///warehouse.ddb")
        console.print()
        console.print(
            "[dim]Use [bold]pb standard tables --help[/bold] for complete options and "
            "examples[/dim]"
        )

    elif command_name == "standard list":
        console.print("[bold cyan]pb standard list[/bold cyan] - List the standards of a directory")
        console.print()
        console.print("[bold yellow]Usage:[/bold yellow]")
        console.print("  pb standard list standards/")
        console.print()
        console.print(
            "[dim]Use [bold]pb standard list --help[/bold] for complete options and examples[/dim]"
        )

    elif command_name == "make-template":
        console.print(
            "[bold cyan]pb make-template[/bold cyan] - Create a validation script or YAML template"
        )
        console.print()
        console.print("[bold yellow]Usage:[/bold yellow]")
        console.print("  pb make-template my_validation.py    # Python script template")
        console.print("  pb make-template my_validation.yaml  # YAML config template")
        console.print()
        console.print("[dim]Creates sample templates with validation examples[/dim]")
        console.print("[dim]Edit the template and run with [bold]pb run[/bold][/dim]")
        console.print()
        console.print(
            "[dim]Use [bold]pb make-template --help[/bold] for complete options and examples[/dim]"
        )

    elif command_name == "pl":
        console.print(
            "[bold cyan]pb pl[/bold cyan] - Execute Polars expressions and display results"
        )
        console.print()
        console.print("[bold yellow]Usage:[/bold yellow]")
        console.print("  pb pl \"pl.read_csv('data.csv')\"")
        console.print("  pb pl --edit")
        console.print()
        console.print("[bold yellow]Key Options:[/bold yellow]")
        console.print("  --edit            Open editor for multi-line input")
        console.print("  --file FILE       Read query from file")
        console.print("  --output-format   Output format: preview, scan, missing, info")
        console.print("  --pipe            Output for piping to other pb commands")
        console.print()
        console.print("[dim]Use [bold]pb pl --help[/bold] for complete options and examples[/dim]")

    # Fix the exit call at the end
    if ctx is not None:
        ctx.exit(1)
    else:
        sys.exit(1)
