"""
Collect many interrogated validations and report on them together.
"""

from __future__ import annotations

import copy
import datetime
import glob
import hashlib
import html as html_module
import math
import unicodedata
import warnings
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, overload

import commonmark
from great_tables import GT, from_column, google_font, html, loc, style
from great_tables.gt import _get_column_of_values

from pointblank._constants import (
    DIMENSION_COLORS,
    DIMENSION_NAMES,
    RTL_LANGUAGES,
    SEVERITY_LEVEL_COLORS,
)
from pointblank._step_keys import (
    _is_current_measure_key,
    _is_current_step_key,
    _measure_key,
    _measure_name,
    _step_key,
    _step_measure,
)
from pointblank._constants_translations import NOTES_TEXT
from pointblank._report_text import _locale_marks
from pointblank._results_file import _read_runs
from pointblank._utils import _check_any_df_lib, _select_df_lib
from pointblank._utils_html import _create_table_type_html, _fmt_raw_html, _light_mode
from pointblank.pipeline import PipelineResult
from pointblank.validate import (
    Validate,
    _add_report_step_text,
    _aggregate_dimension_units,
    _compute_dimension_scores,
    _compute_health_score,
    _dimension_pill,
    _dimension_weights,
    _get_report_text,
    _health_score_color,
    _normalize_reporting_language,
    _segment_label,
    _step_counts_toward_passing,
    _validation_info_as_dict,
    global_config,
    read_file,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pointblank.validate import _ValidationInfo

__all__ = ["MultiValidate", "MultiValidateReport"]

_LEVELS = ("critical", "error", "warning")

_STATUS_COLORS = {
    "passed": SEVERITY_LEVEL_COLORS["green"],
    # Some test units failed but no threshold level was reached (as in the single report)
    "failed": SEVERITY_LEVEL_COLORS["green"] + "66",
    "warning": SEVERITY_LEVEL_COLORS["warning"],
    "error": SEVERITY_LEVEL_COLORS["error"],
    "critical": SEVERITY_LEVEL_COLORS["critical"],
}

# The statuses of runs, from the one that most needs attention
_STATUS_ORDER = ("critical", "error", "warning", "failed", "passed")

# The light fills of the cells of the wide report, in the hues of the status colors
_STATUS_FILLS = {
    "passed": SEVERITY_LEVEL_COLORS["green"] + "1F",
    "failed": SEVERITY_LEVEL_COLORS["green"] + "0F",
    "warning": SEVERITY_LEVEL_COLORS["warning"] + "33",
    "error": SEVERITY_LEVEL_COLORS["error"] + "33",
    "critical": SEVERITY_LEVEL_COLORS["critical"] + "26",
}

_MONO_FONT = "'IBM Plex Mono', monospace"

_CAPTION_STYLE = (
    "font-weight: 600; color: #888888; font-size: 10px; text-transform: uppercase; "
    "letter-spacing: 0.5px; margin-inline-end: 4px; vertical-align: middle;"
)
_VALUE_STYLE = (
    "font-family: 'IBM Plex Mono', monospace; font-size: 12px; color: #444444; "
    "vertical-align: middle;"
)

# The styles that can't be inline: the disclosure marker, and the hover and focus states
_REPORT_CSS = (
    ".pb-multi-validate details > summary { list-style: none; cursor: pointer; }"
    ".pb-multi-validate details > summary::-webkit-details-marker { display: none; }"
    ".pb-multi-validate details > summary:hover { background-color: #F5F7FA; }"
    ".pb-multi-validate details > summary:focus-visible "
    "{ outline: 2px solid #4D90FE; outline-offset: -2px; }"
    ".pb-multi-validate .pb-mv-chevron { transition: transform 0.15s ease; }"
    '.pb-multi-validate details[dir="rtl"] > summary .pb-mv-chevron { transform: scaleX(-1); }'
    ".pb-multi-validate details[open] > summary .pb-mv-chevron { transform: rotate(90deg); }"
    ".pb-multi-validate .pb-mv-strip a:hover { opacity: 0.7; }"
)

# The ids of the long report (the run sections that the strip links to, and the runs' tables)
# end in this, which is replaced with a key from the report's content when the report is done.
# Two reports on one page (or in one notebook) so have ids of their own, and the links of each
# go to its own sections, while a report has the same ids each time it's made
_ID_KEY = "PBMVKEY"

_CHEVRON = (
    '<svg class="pb-mv-chevron" width="10" height="10" viewBox="0 0 10 10" '
    'style="flex: none; display: block;" aria-hidden="true">'
    '<path d="M3.5 1.5 L7 5 L3.5 8.5" fill="none" stroke="#888888" stroke-width="1.6" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)


class MultiValidate:
    """
    Collect many interrogated validations and report on them together.

    A `MultiValidate` object holds a set of interrogated [`Validate`](`pointblank.Validate`)
    objects (the *runs*) and answers questions about all of them at once: what happened in each
    run (with [`get_tabular_report()`](`pointblank.MultiValidate.get_tabular_report`), which puts
    every run's report on one page, or makes a table of steps by runs or a table of runs), whether
    the whole set is OK (with
    [`all_passed()`](`pointblank.MultiValidate.all_passed`),
    [`above_threshold()`](`pointblank.MultiValidate.above_threshold`), and
    [`get_health_score()`](`pointblank.MultiValidate.get_health_score`)), how the scores of the
    data quality dimensions changed over the runs (with
    [`get_scorecard()`](`pointblank.MultiValidate.get_scorecard`)), and what all the results are as
    a single DataFrame (with [`get_dataframe()`](`pointblank.MultiValidate.get_dataframe`)).

    This is useful when many validations run separately, such as the jobs of an ETL process that
    each validate their own table, or the same validation run on a schedule. Each job can save its
    interrogated validation with [`write_results()`](`pointblank.write_results`), and a later step
    can collect the files with [`from_files()`](`pointblank.MultiValidate.from_files`) (or the
    `pb report` command) to make one report. A `MultiValidate` object never interrogates anything
    itself, so it only needs the results (not the tables that were validated).

    Parameters
    ----------
    *validations
        Interrogated `Validate` objects. A [`PipelineResult`](`pointblank.PipelineResult`) can be
        given as well, and it adds its source and target validations (those that were run).
    order
        The order of the runs. With `"time"` (the default), the runs are ordered by the time their
        interrogation ended, earliest first. With `"given"`, the runs keep the order they were
        given in (and runs added later with [`add()`](`pointblank.MultiValidate.add`) go at the
        end).

    Returns
    -------
    MultiValidate
        A `MultiValidate` object. Its length is the number of runs, and indexing it (e.g.,
        `multi[0]`) gives the `Validate` object of a run.

    Raises
    ------
    ValueError
        If a validation hasn't been interrogated.
    TypeError
        If an item isn't a `Validate` or `PipelineResult` object.

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_footer_timings=False, preview_incl_header=False)
    ```

    Let's validate two tables, as two separate jobs might, and collect the interrogated
    validations in a `MultiValidate` object.

    ```{python}
    import pointblank as pb

    small_table = pb.load_dataset(dataset="small_table")
    game_revenue = pb.load_dataset(dataset="game_revenue")

    validation_1 = (
        pb.Validate(data=small_table, tbl_name="small_table", thresholds=(0.1, 0.25))
        .col_vals_gt(columns="d", value=1000)
        .col_vals_not_null(columns="c")
        .interrogate()
    )

    validation_2 = (
        pb.Validate(data=game_revenue, tbl_name="game_revenue", thresholds=(0.1, 0.25))
        .col_vals_gt(columns="item_revenue", value=0)
        .col_vals_in_set(columns="item_type", set=["iap", "ad"])
        .interrogate()
    )

    multi = pb.MultiValidate(validation_1, validation_2)
    multi
    ```

    Displaying the object shows every run's validation report on one page. An overview at the
    top gives the number of runs, their overall health score, and a strip of status colors (one
    block for each run, linking to its section). Each run is in a
    section that can be opened or closed, and the line at the top of each section summarizes the
    run: its status, table, end time, number of steps passed and failed, health score, and the
    highest threshold level reached. The sections of runs with failing steps start open.

    The roll-up methods give a verdict for the whole set:

    ```{python}
    multi.above_threshold(level="error")
    ```

    It's `True` because the first step of the `small_table` run had more failing test units
    than its error threshold allows. And
    [`get_dataframe()`](`pointblank.MultiValidate.get_dataframe`) gives the results of every step
    of every run as one DataFrame, which is a good starting point for a dashboard or a log of
    results.
    """

    def __init__(
        self, *validations: Validate | PipelineResult, order: Literal["time", "given"] = "time"
    ):
        if order not in ("time", "given"):
            raise ValueError(f'`order=` must be "time" or "given", not {order!r}.')

        self.order: Literal["time", "given"] = order
        self._runs: list[Validate] = []
        self._add(validations, stacklevel=3)

    @classmethod
    def from_files(
        cls,
        files: str | Path | list[str | Path] | tuple[str | Path, ...],
        order: Literal["time", "given"] = "time",
    ) -> MultiValidate:
        """
        Collect validations saved with `write_results()` or `write_file()`.

        The `from_files()` method reads the results files written by
        [`write_results()`](`pointblank.write_results`) (with
        [`read_results()`](`pointblank.read_results`)) and the validations saved with
        [`write_file()`](`pointblank.write_file`) (with [`read_file()`](`pointblank.read_file`)),
        and collects them in a `MultiValidate` object. This is how the results of jobs that ran
        separately, perhaps on other machines, can be put in one report. The validations don't need
        to have been saved with their tables (`keep_tbl=True`), since the reports and the roll-up
        methods only use the results.

        :::{.callout-warning}
        The files of `write_file()` (`.pkl` files) are Python pickles, and reading one can run code
        that's in it. Only read them if you trust them, such as those written by your own jobs.
        Results files (`.json` files) are safe to read from any source.
        :::

        Parameters
        ----------
        files
            The files to read. This can be a path to a file, a directory (all of its `.json` and
            `.pkl` files are read), a glob pattern (e.g., `"results/*.json"`), or a list of paths
            to files. A `.json` file is read as a results file and any other file as a file of
            `write_file()` (as in `read_file()`, a path without an extension gets `.pkl`). The
            `.json` files of a directory or a pattern that aren't results files (or can't be read,
            e.g., one that's still being written) are skipped with a warning, but a file given by
            name must be a results file. A run that's in more than one results file (with the same
            run ID, e.g., a file that was copied) is read once, from the first of its files.
        order
            The order of the runs: `"time"` (the default) orders them by the time their
            interrogation ended, and `"given"` keeps the order of the files (for a directory or a
            pattern, the files are sorted by name).

        Returns
        -------
        MultiValidate
            A `MultiValidate` object with a run for each file.

        Raises
        ------
        FileNotFoundError
            If a directory or a pattern matches no files.
        ValueError
            If a file given by name isn't a results file, or if a results file was written in a
            later version of the format than this version of Pointblank can read.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Let's say that two jobs each validated a table and wrote the results to the `results`
        directory with `write_results()`.

        ```{python}
        import pointblank as pb
        import tempfile
        from pathlib import Path

        results = Path(tempfile.mkdtemp()) / "results"

        for tbl_name in ["small_table", "game_revenue"]:
            validation = (
                pb.Validate(data=pb.load_dataset(dataset=tbl_name), tbl_name=tbl_name)
                .row_count_match(count=2000)
                .interrogate()
            )
            pb.write_results(validation, filename=tbl_name, path=results)
        ```

        A later step of the process collects the results with a glob pattern (or just the
        directory) and checks the whole set:

        ```{python}
        multi = pb.MultiValidate.from_files(str(results / "*.json"))

        len(multi), multi.all_passed()
        ```

        Only `game_revenue` has 2,000 rows, so the set doesn't pass. Displaying `multi` (or its
        [`get_tabular_report()`](`pointblank.MultiValidate.get_tabular_report`)) would show why.
        """
        named: set[Path] = set()
        if isinstance(files, (list, tuple)):
            paths = [Path(file) for file in files]
            named.update(paths)
        else:
            path = Path(files)
            if path.is_dir():
                paths = sorted([*path.glob("*.json"), *path.glob("*.pkl")])
            elif any(char in str(files) for char in "*?["):
                paths = [Path(file) for file in sorted(glob.glob(str(files)))]
            else:
                paths = [path]
                named.add(path)

            if not paths:
                raise FileNotFoundError(f"No validation files were found with {str(files)!r}.")

        # The files of a directory or a pattern that aren't results files (or can't be read) are
        # skipped with a warning, and a run that's in several files is read once
        return cls(*_read_runs(paths, named=named, read_other=read_file), order=order)

    def add(self, *validations: Validate | PipelineResult) -> MultiValidate:
        """
        Add more validations.

        Parameters
        ----------
        *validations
            Interrogated `Validate` objects, or `PipelineResult` objects (which add their source
            and target validations).

        Returns
        -------
        MultiValidate
            The same `MultiValidate` object, with the validations added (so calls can be chained).

        Examples
        --------
        Runs can be added one at a time, as they finish:

        ```{python}
        import pointblank as pb

        multi = pb.MultiValidate()

        for dataset in ["small_table", "game_revenue"]:
            validation = (
                pb.Validate(data=pb.load_dataset(dataset=dataset), tbl_name=dataset)
                .col_count_match(count=8)
                .interrogate()
            )
            multi.add(validation)

        len(multi)
        ```

        With `order="time"` (the default), each added run is put in its place by the time its
        interrogation ended, so the order doesn't depend on when it was added.

        A run that's already in the object (the same `Validate` object, or a run with the same run
        ID, as when one results file is a copy of another) is skipped with a warning, so that it
        doesn't count twice.
        """
        return self._add(validations, stacklevel=3)

    def _add(
        self, validations: tuple[Validate | PipelineResult, ...], stacklevel: int
    ) -> MultiValidate:
        # Add the runs (for `__init__()` and `add()`; the warning points to the caller's line)

        # The runs already added, by object and by the run ID of their results file
        objects = {id(run) for run in self._runs}
        run_ids = {run_id for run in self._runs if (run_id := _results_run_id(run)) is not None}
        n_skipped = 0

        for item in validations:
            if isinstance(item, PipelineResult):
                runs = [
                    validation
                    for validation in (item.source_validation, item.target_validation)
                    if validation is not None
                ]
            elif isinstance(item, Validate):
                runs = [item]
            else:
                raise TypeError(
                    "A `MultiValidate` object takes `Validate` and `PipelineResult` objects, "
                    f"not a {type(item).__name__} object."
                )

            for validation in runs:
                if validation.time_end is None:
                    raise ValueError(
                        "Only interrogated validations can be added to a `MultiValidate` object; "
                        "call `interrogate()` on the validation first."
                    )
                run_id = _results_run_id(validation)
                if id(validation) in objects or run_id in run_ids:
                    n_skipped += 1
                    continue
                objects.add(id(validation))
                if run_id is not None:
                    run_ids.add(run_id)

                _update_step_keys(validation)
                self._runs.append(validation)

        if n_skipped:
            warnings.warn(
                f"{n_skipped} {'run was' if n_skipped == 1 else 'runs were'} skipped, since "
                f"{'it was' if n_skipped == 1 else 'they were'} already in the `MultiValidate` "
                "object (the same `Validate` object, or a run with the same run ID).",
                UserWarning,
                stacklevel=stacklevel,
            )

        if self.order == "time":
            # Python's sort is stable, so runs that ended at the same time keep the given order
            self._runs.sort(key=_run_time)

        return self

    def filter(
        self,
        tbl_name: str | list[str] | None = None,
        label: str | list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MultiValidate:
        """
        Keep the runs that match.

        The `filter()` method gives a new `MultiValidate` object with the runs whose table name,
        label, and metadata match all of the given conditions. This is useful for reporting on a
        part of the runs collected from a directory of results files, such as the runs of one
        table, or those of the production environment only.

        Parameters
        ----------
        tbl_name
            The table name of the runs to keep, or a list of table names (a run is kept if it has
            any of them).
        label
            The label of the runs to keep, or a list of labels.
        metadata
            A dictionary of metadata that the runs to keep must have: each of its keys must be in
            the metadata of the run (given with `write_results(metadata=)`), with the same value.
            A validation that wasn't read from a results file has no metadata, so it's only kept
            without `metadata=`.

        Returns
        -------
        MultiValidate
            A new `MultiValidate` object with the runs that match, in the same order and with the
            same `order=` setting. The runs aren't copied, and the original object is unchanged.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Let's say that a job validates the `small_table` dataset in two environments and writes
        the results with the environment in the metadata.

        ```{python}
        import pointblank as pb
        import tempfile

        results = tempfile.mkdtemp()

        for k, env in enumerate(["dev", "prod", "prod"], start=1):
            validation = (
                pb.Validate(data=pb.load_dataset(dataset="small_table"), tbl_name="small_table")
                .col_vals_gt(columns="d", value=100)
                .interrogate()
            )
            pb.write_results(validation, f"run_{k}", path=results, metadata={"env": env})

        multi = pb.MultiValidate.from_files(results)

        len(multi), len(multi.filter(metadata={"env": "prod"}))
        ```

        Of the three runs, two were in the production environment. The filtered object has all
        the reports and roll-up methods of any `MultiValidate` object, so
        `multi.filter(metadata={"env": "prod"}).all_passed()` checks the production runs only.
        """
        tbl_names = [tbl_name] if isinstance(tbl_name, str) else tbl_name
        labels = [label] if isinstance(label, str) else label
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError(f"`metadata=` must be a dictionary, not a {type(metadata).__name__}.")

        def matches(validation: Validate) -> bool:
            if tbl_names is not None and validation.tbl_name not in tbl_names:
                return False
            if labels is not None and validation.label not in labels:
                return False
            if metadata:
                run_metadata = (getattr(validation, "_results_file", None) or {}).get(
                    "metadata"
                ) or {}
                return all(
                    key in run_metadata and run_metadata[key] == value
                    for key, value in metadata.items()
                )
            return True

        return MultiValidate(
            *[validation for validation in self._runs if matches(validation)], order=self.order
        )

    def __len__(self) -> int:
        return len(self._runs)

    @overload
    def __getitem__(self, index: int) -> Validate: ...

    @overload
    def __getitem__(self, index: slice) -> list[Validate]: ...

    def __getitem__(self, index: int | slice) -> Validate | list[Validate]:
        return self._runs[index]

    def __iter__(self) -> Iterator[Validate]:
        return iter(self._runs)

    def __repr__(self) -> str:
        n = len(self._runs)
        lines = [f"MultiValidate ({n} validation{'' if n == 1 else 's'})"]
        for k, validation in enumerate(self._runs, start=1):
            n_steps = len(validation.validation_info)
            parts = [
                f"{k}. {_run_name(validation) or '(unnamed)'}",
                _format_time(validation),
                f"{n_steps} step{'' if n_steps == 1 else 's'}",
                _run_status(validation),
            ]
            lines.append("  " + "  ".join(parts))
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        if not self._runs:  # pragma: no cover
            return f"<pre>{html_module.escape(repr(self))}</pre>"  # pragma: no cover
        return self.get_tabular_report()._repr_html_()  # pragma: no cover

    @overload
    def get_tabular_report(
        self,
        mode: Literal["long"] = "long",
        title: str | None = ":default:",
        lang: str | None = None,
        locale: str | None = None,
        expand: Literal["failing", "above_threshold", "all", "none"] = "failing",
        incl_header: bool | None = None,
        incl_footer: bool | None = None,
        incl_footer_timings: bool | None = None,
        incl_footer_notes: bool | None = None,
        incl_dimensions: bool | None = None,
        max_runs: int | None = 20,
        by: Literal["tbl_name"] | None = None,
        values: Literal["fraction", "measure"] = "fraction",
    ) -> MultiValidateReport: ...

    @overload
    def get_tabular_report(
        self,
        mode: Literal["wide", "summary"],
        title: str | None = ":default:",
        lang: str | None = None,
        locale: str | None = None,
        expand: Literal["failing", "above_threshold", "all", "none"] = "failing",
        incl_header: bool | None = None,
        incl_footer: bool | None = None,
        incl_footer_timings: bool | None = None,
        incl_footer_notes: bool | None = None,
        incl_dimensions: bool | None = None,
        max_runs: int | None = 20,
        by: Literal["tbl_name"] | None = None,
        values: Literal["fraction", "measure"] = "fraction",
    ) -> GT: ...

    def get_tabular_report(
        self,
        mode: Literal["long", "wide", "summary"] = "long",
        title: str | None = ":default:",
        lang: str | None = None,
        locale: str | None = None,
        expand: Literal["failing", "above_threshold", "all", "none"] = "failing",
        incl_header: bool | None = None,
        incl_footer: bool | None = None,
        incl_footer_timings: bool | None = None,
        incl_footer_notes: bool | None = None,
        incl_dimensions: bool | None = None,
        max_runs: int | None = 20,
        by: Literal["tbl_name"] | None = None,
        values: Literal["fraction", "measure"] = "fraction",
    ) -> MultiValidateReport | GT:
        """
        Get a report on all runs: each run's report on one page, a table of steps by runs, or a
        table of runs.

        The `get_tabular_report()` method reports on all runs at once, in one of three ways:

        - `mode="long"` (the default) makes a page with the validation report of each run (from
        [`Validate.get_tabular_report()`](`pointblank.Validate.get_tabular_report`)), one after
        another under a shared title. This shows everything that happened in each run.
        - `mode="wide"` makes a single table with a row for each validation step and a column for
        each run, so that the results of a step can be followed from run to run. This shows how
        each step changed across the runs.
        - `mode="summary"` makes a single table with a row for each run (or, with `by="tbl_name"`,
        for each table), with the runs that most need attention first. This shows which runs to
        look at.

        ## The long report

        Each run's report is in a section that can be opened or closed, so that a page with many
        runs stays easy to read.

        Below the title, an overview gives the number of runs, the health score of all of them
        (see [`Validate.get_health_score()`](`pointblank.Validate.get_health_score`)), the times
        of the first and last runs, and a strip with a block for each run in its status color.
        The status color is like that of a step in the single report: green when every step
        passed, light green when some test units failed but no threshold level was reached, and
        the color of the highest threshold level reached otherwise. Clicking a block goes to the
        run's section.

        The line at the top of each section summarizes the run, so the runs that need attention
        can be found without opening every section. Its values are in columns that line up across
        the runs, under one row of column labels:

        - the status color, as a bar at the side of the section
        - the run number, the table type and name, and the label of the validation
        - the time the interrogation ended
        - the number of steps, and the number of those that passed and failed (zeros are grayed
        out, so that the counts that matter stand out)
        - the health score of the run, with a bar
        - the highest threshold level reached, if any

        ## The wide report

        The rows of the wide report are the validation steps, and its columns are the runs (each
        labeled by the time its interrogation ended, in UTC, and by its table name or label when
        those differ between the runs). A step is matched across the runs by its step key (see
        [`get_dataframe()`](`pointblank.MultiValidate.get_dataframe`)), so it stays in its row
        even when steps are added or removed between runs and its step number changes. The rows
        are in the order the steps first appear in, and each is labeled as in the single report:
        the step's method (with its brief), columns, and values.

        Each cell has the step's fraction of passing test units in that run, on the step's status
        color: green when every test unit passed, light green when some failed but no threshold
        level was reached, and the color of the highest threshold level reached otherwise. An em
        dash is for a step that was inactive in the run (on red, for one that couldn't be
        evaluated), and an empty cell for a step that the run didn't have. Hovering over a cell
        shows the run, the step number, and the numbers of test units.

        When the runs are of different tables, the steps are in a group for each table (by
        `tbl_name=` of `Validate`), so that steps of different tables never share a row. At the
        end of each row, two more columns sum up the step's history:

        - **trend**: a small chart of the fraction passed over all the runs, with a point for each
        run in the step's status color (and a gap for a run without a result)
        - **change**: the change in the fraction passed between the step's last two results, as an
        arrow and the size of the change (green for up, red for down, and `=` for no change)

        With many runs, only the most recent ones get a column (`max_runs=`, 20 by default), and
        a note below the table says how many were left out. The trend still covers all runs.

        ## The measures over time

        With `values="measure"`, the wide report shows what each step measured in each run,
        rather than its fraction of passing test units. Only the steps that measure a value of the
        table have rows: those of [`row_count_match()`](`pointblank.Validate.row_count_match`),
        [`col_count_match()`](`pointblank.Validate.col_count_match`),
        [`col_pct_null()`](`pointblank.Validate.col_pct_null`), and the aggregate methods (like
        [`col_sum_eq()`](`pointblank.Validate.col_sum_eq`)). Each cell has the row count, the
        column count, the percentage of Null values, or the sum, mean, or standard deviation of
        the column, on the step's status color as before. The tooltip of a cell gives the measure
        in full and what it was checked against, for a step with a baseline or an anomaly check
        (see `Validate(history=)`). The steps are matched across the runs by what they measure,
        so a step's measures stay in one row when what they're checked against changes (e.g.,
        when `row_count_match(count=2000)` becomes `row_count_match(count=pb.anomaly())`), as
        they do for `history=`.

        The trend is a chart of the measure, scaled to its values (rather than from 0 to 1). For a
        step with [`anomaly()`](`pointblank.anomaly`), the normal range of each run is a shaded
        band, so the runs that fell outside of it stand out; for a step with
        [`baseline()`](`pointblank.baseline`), the baseline of each run is a dashed line. The
        change column has the change in the measure between its last two results (in gray, since
        a measure going up or down isn't good or bad in itself).

        ## The summary report

        The summary report has a row for each run, with the values of the summary line of the
        long report: the status color (as a bar at the side of the row), the run number, the table
        type and name, the label, the time the interrogation ended, the numbers of steps and of
        those that passed and failed, the health score, and the highest threshold level reached.
        The rows are sorted by status, so that the runs that most need attention come first: those
        that reached the critical level, then the error level, then the warning level, then those
        with failing test units, and last those where every step passed (runs with the same status
        stay in their order). Below the title, a tally gives the number of runs with each status,
        and the times of the first and last runs.

        With `by="tbl_name"`, there's a row for each table (by `tbl_name=` of `Validate`) instead,
        with the values of the table's latest run (the last in the order of the `MultiValidate`
        object), the number of runs of the table, and a trend of the health scores of all of them.
        The runs without a `tbl_name=` share a row. This is a status board for a set of tables that are checked over and over: one look shows
        which tables are failing now, and whether that's new.

        Parameters
        ----------
        mode
            The kind of report: `"long"` (the default) for each run's report on one page,
            `"wide"` for a table of steps by runs, or `"summary"` for a table of runs.
        title
            The title at the top of the report. The default, `":default:"`, gives a title in the
            language of the report ("Pointblank Validations" in English). Use `":none:"` (or
            `None`) for no title, `":tbl_name:"` for the name of the table (in the long report, this
            gives each run's report the name of its table as its title instead of a shared title;
            in the wide and summary reports, it's the name of the runs' table, if they all have the
            same one),
            or any other text (which can have Markdown).
        lang
            The language of the report, as a two-letter code (e.g., `"fr"`, or one of the codes
            accepted by `Validate(lang=)`). By default, each run's report in the long report is in
            the language set for its validation, and the rest of the report (the shared title, and
            all of the wide and summary reports) is in that of the first run.
        locale
            The locale for formatting the numbers in the report. By default, it's that of each
            run's validation (the first run's, for the wide report), or the value of `lang=` if
            that's given.
        expand
            For the long report, which sections start open: those of runs with any failing step
            (`"failing"`, the default), those of runs that reached a threshold level
            (`"above_threshold"`), `"all"`, or `"none"`.
        incl_header, incl_footer, incl_footer_timings, incl_footer_notes, incl_dimensions
            For the long report, options for each run's report, as in
            `Validate.get_tabular_report()`. By default, they come from the global configuration
            (see [`config()`](`pointblank.config`)). The summary line of each run has its health
            score either way. The wide report uses `incl_header=` (for its title) and
            `incl_footer=` (for its note on the runs left out), and the summary report uses
            `incl_header=` (for its title and tally).
        max_runs
            For the wide report, the largest number of runs to show (the most recent ones, the last
            in the order of the `MultiValidate` object). The default is `20`, and `None` shows all
            runs.
        by
            For the summary report, `None` (the default) for a row for each run, or `"tbl_name"`
            for a row for each table, with the values of its latest run.
        values
            For the wide report, what the cells show: `"fraction"` (the default) for the fraction
            of passing test units, or `"measure"` for the value the step measured (e.g., the row
            count), for the steps that measure one (see *The measures over time*, above).

        Returns
        -------
        MultiValidateReport | GT
            For the long report, a `MultiValidateReport` object, which displays the reports in a
            notebook (or a Quarto document). Its `as_raw_html()` method gives the HTML text (with
            `make_page=True`, as a complete HTML page), and `write_html(path)` writes the page to a
            file. For the wide and summary reports, a GT table (from the Great Tables package),
            which can be styled further or saved like any other.

        Raises
        ------
        ValueError
            If there are no runs, if `mode=`, `expand=`, `lang=`, `max_runs=`, `by=`, or `values=`
            isn't valid, or if `values="measure"` is used with a report other than the wide one.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Let's run the same validation on a table on three days. The third day's table has a
        problem in column `a`.

        ```{python}
        import pointblank as pb
        import polars as pl

        def check(tbl, label):
            return (
                pb.Validate(data=tbl, tbl_name="readings", label=label, thresholds=(1, 2, 3))
                .col_vals_not_null(columns="a")
                .col_vals_gt(columns="a", value=0)
                .interrogate()
            )

        multi = pb.MultiValidate(
            check(pl.DataFrame({"a": [1, 2, 3]}), label="Monday"),
            check(pl.DataFrame({"a": [4, 5, 6]}), label="Tuesday"),
            check(pl.DataFrame({"a": [7, None, -1]}), label="Wednesday"),
        )

        multi.get_tabular_report(title="Readings, **this week**")
        ```

        Only Wednesday's section starts open, since it's the only run with failing steps. Its
        summary line shows that it reached the error level, so it's the run to look at. To
        save the page and share it, use `write_html()`:

        ```python
        multi.get_tabular_report().write_html("readings.html")
        ```

        The reports can also be in another language than the one the validations were made with,
        through `lang=` (here, in Spanish with `lang="es"`):

        ```{python}
        multi.get_tabular_report(lang="es", expand="none")
        ```

        With `expand="none"`, every section starts closed and the page is just the summary lines:
        a compact view of the whole set of runs.

        To follow each step across the days, use the wide report:

        ```{python}
        multi.get_tabular_report(mode="wide")
        ```

        Both steps passed on Monday and Tuesday. On Wednesday, the null value made the
        `col_vals_not_null()` step reach the warning level, and the `col_vals_gt()` step passed for
        only a third of the values (the null value and `-1` failed), reaching the error level. The
        change column shows the drop of each step from Tuesday.

        To see which runs need attention, use the summary report:

        ```{python}
        multi.get_tabular_report(mode="summary")
        ```

        Wednesday's run is at the top, since it's the only one that reached a threshold level.
        With runs of several tables, `by="tbl_name"` gives a row for each table instead. Here, a
        run of a second table is added:

        ```{python}
        sensors = (
            pb.Validate(data=pl.DataFrame({"id": [1, 2]}), tbl_name="sensors", label="Wednesday")
            .col_vals_not_null(columns="id")
            .interrogate()
        )

        multi.add(sensors).get_tabular_report(mode="summary", by="tbl_name")
        ```

        The `readings` row has the values of Wednesday's run, with the number of runs (`3`) and a
        trend of their health scores, and the `sensors` row has those of its only run.
        """
        if mode not in ("long", "wide", "summary"):
            raise ValueError(f'`mode=` must be "long", "wide", or "summary", not {mode!r}.')

        if by not in (None, "tbl_name"):
            raise ValueError(f'`by=` must be None or "tbl_name", not {by!r}.')

        if values not in ("fraction", "measure"):
            raise ValueError(f'`values=` must be "fraction" or "measure", not {values!r}.')

        if values == "measure" and mode != "wide":
            raise ValueError('`values="measure"` is only for the wide report (`mode="wide"`).')

        if not self._runs:
            raise ValueError("There are no validations in the `MultiValidate` object to report.")

        if expand not in ("failing", "above_threshold", "all", "none"):
            raise ValueError(
                '`expand=` must be one of "failing", "above_threshold", "all", or "none", '
                f"not {expand!r}."
            )

        if max_runs is not None and (
            isinstance(max_runs, bool) or not isinstance(max_runs, int) or max_runs < 1
        ):
            raise ValueError(f"`max_runs=` must be a positive integer or None, not {max_runs!r}.")

        if lang is not None:
            lang = _normalize_reporting_language(lang=lang)

        if mode == "summary":
            return self._summary_report(
                title=title,
                lang=lang if lang is not None else self._runs[0]._normalized_lang(),
                by=by,
                incl_header=(
                    global_config.report_incl_header if incl_header is None else incl_header
                ),
            )

        if mode == "wide":
            first = self._runs[0]
            if locale is None:
                locale = lang if lang is not None else first._normalized_locale()
            return self._wide_report(
                title=title,
                lang=lang if lang is not None else first._normalized_lang(),
                locale=locale,
                max_runs=max_runs,
                incl_header=(
                    global_config.report_incl_header if incl_header is None else incl_header
                ),
                incl_footer=(
                    global_config.report_incl_footer if incl_footer is None else incl_footer
                ),
                values=values,
            )

        # The shared title is in the language of the report (or that of the first run)
        title_lang = lang if lang is not None else self._runs[0]._normalized_lang()
        if title is None or title in (":none:", ":tbl_name:"):
            title_html = ""
        elif title == ":default:":
            title_html = html_module.escape(self._default_title(title_lang))
        else:
            title_html = commonmark.commonmark(title)

        page_title = (
            self._default_title(title_lang) if title is None or title.startswith(":") else title
        )

        # The values at the end of the summary lines are in columns of fixed widths, so that they
        # line up across the runs under one set of column labels (in the language of the page)
        captions = {
            "time": "",
            "steps": _get_report_text("report_col_steps", title_lang),
            "pass": _get_report_text("report_col_pass", title_lang),
            "fail": _get_report_text("report_col_fail", title_lang),
            "health": _get_report_text("report_health_score", title_lang),
            "level": "",
        }
        widths = {
            "time": 170,
            "steps": max(56, _caption_width(captions["steps"])),
            "pass": max(56, _caption_width(captions["pass"])),
            "fail": max(56, _caption_width(captions["fail"])),
            "health": max(124, _caption_width(captions["health"])),
            "level": 88,
        }

        sections = []
        for k, validation in enumerate(self._runs, start=1):
            # Report on a shallow copy, so that the run's own language and locale aren't changed
            run = copy.copy(validation)
            if lang is not None:
                run.lang = lang
                run.locale = locale if locale is not None else lang
            elif locale is not None:
                run.locale = locale

            report = run.get_tabular_report(
                title=":tbl_name:" if title == ":tbl_name:" else ":none:",
                incl_header=incl_header,
                incl_footer=incl_footer,
                incl_footer_timings=incl_footer_timings,
                incl_footer_notes=incl_footer_notes,
                incl_dimensions=incl_dimensions,
            )

            # Each report needs its own ID, so that the reports' styles and SVG IDs don't clash
            report_html = report.with_id(f"pb_tbl_{k}_{_ID_KEY}").as_raw_html()

            status = _run_status(validation)
            if expand == "failing":
                is_open = status != "passed"
            elif expand == "above_threshold":
                is_open = status in _LEVELS
            else:
                is_open = expand == "all"

            summary_html = _run_summary_html(
                validation=validation,
                k=k,
                status=status,
                widths=widths,
                lang=run._normalized_lang(),
            )
            sections.append(
                f'<details{" open" if is_open else ""} id="pb-mv-run-{k}-{_ID_KEY}"'
                f"{_dir_attr(run._normalized_lang())} "
                f'style="border-inline-start: 4px solid {_STATUS_COLORS[status]}; '
                'border-bottom: 1px solid #E6E6E6;">'
                f"<summary>{summary_html}</summary>"
                '<div style="padding: 8px 16px 20px 16px; background-color: #FAFAFA; '
                f'border-top: 1px solid #EEEEEE;">{report_html}</div>'
                "</details>"
            )

        title_block = (
            f"<div{_dir_attr(title_lang)} "
            'style="font-size: 24px; color: #333333; padding: 10px 16px 6px 16px;">'
            f"{title_html}</div>"
            if title_html
            else ""
        )

        # The column labels of the summary lines
        header_html = (
            f"<div{_dir_attr(title_lang)} "
            'style="display: flex; align-items: center; padding: 6px 12px 6px 16px; '
            'border-bottom: 1px solid #D3D3D3;">'
            + _cells_html(
                {
                    key: f'<span style="{_CAPTION_STYLE} margin-inline-end: 0;">'
                    f"{html_module.escape(caption)}</span>"
                    for key, caption in captions.items()
                },
                widths=widths,
            )
            + "</div>"
        )

        # (The report is light on a dark page too, since its colors are those of a light report)
        html = (
            '<div class="pb-multi-validate" style="font-family: \'IBM Plex Sans\', '
            "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; "
            "color: #333333; background-color: #FFFFFF; color-scheme: light; "
            'max-width: 1200px; margin: 0 auto;">'
            f"<style>{_REPORT_CSS}</style>"
            f"{title_block}"
            f"{self._overview_html(lang=title_lang)}"
            f"{header_html}{''.join(sections)}</div>"
        )
        html = html.replace(_ID_KEY, hashlib.sha1(html.encode("utf-8")).hexdigest()[:8])

        return MultiValidateReport(html=html, title=page_title, lang=title_lang)

    def _default_title(self, lang: str) -> str:
        # The title of the reports with `title=":default:"` (and of the page of the long report)
        return _get_report_text("pointblank_multi_validation_title_text", lang)

    def _overview_html(self, lang: str) -> str:
        # The band at the top of the report: the number of runs, the health score of all of them,
        # and a strip with a block for each run (in its status color, linking to its section)
        def tile(caption: str, value: str) -> str:
            return (
                '<div style="flex: none;">'
                f'<div style="{_CAPTION_STYLE} margin-inline-end: 0;">{caption}</div>'
                '<div style="font-size: 22px; font-weight: 600; line-height: 1.3; '
                f'font-variant-numeric: tabular-nums;">{value}</div>'
                "</div>"
            )

        # Without any test units to score, there's no health score to show
        steps = [step for validation in self._runs for step in validation.validation_info]
        if _aggregate_dimension_units(steps):
            score = _compute_health_score(steps, dimension_weights=_dimension_weights())
            score_html = f'<span style="color: {_health_score_color(score)};">{score:g}%</span>'
        else:
            score_html = '<span style="color: #AAAAAA;">&mdash;</span>'

        blocks = []
        for k, validation in enumerate(self._runs, start=1):
            status = _run_status(validation)
            name = _run_name(validation)
            tooltip = f"{k}{f'. {name}' if name else ''} ({_status_label(status, lang)})"
            blocks.append(
                f'<a href="#pb-mv-run-{k}-{_ID_KEY}" title="{html_module.escape(tooltip)}" '
                'style="flex: 1 1 0; min-width: 3px; max-width: 40px; height: 20px; '
                f'border-radius: 3px; background-color: {_STATUS_COLORS[status]};"></a>'
            )

        # The times of the first and last runs to end (the runs may be in the order given)
        times = sorted(_format_time(validation) for validation in self._runs)
        span = times[0] if times[0] == times[-1] else f"{times[0]} &ndash; {times[-1]}"

        strip = (
            '<div style="flex: 1 1 240px; min-width: 0;">'
            '<div style="margin-bottom: 4px;">'
            f'<span dir="ltr" style="{_VALUE_STYLE} color: #888888; font-size: 11px;">'
            f"{span}</span></div>"
            '<div class="pb-mv-strip" style="display: flex; gap: 2px;">'
            f"{''.join(blocks)}</div>"
            "</div>"
        )

        return (
            f"<div{_dir_attr(lang)} "
            'style="display: flex; align-items: flex-end; flex-wrap: wrap; gap: 32px; '
            'padding: 8px 16px 18px 16px;">'
            f"{tile(_get_report_text('report_col_runs', lang), str(len(self._runs)))}"
            f"{tile(_get_report_text('report_health_score', lang), score_html)}"
            f"{strip}"
            "</div>"
        )

    def _wide_report(
        self,
        title: str | None,
        lang: str,
        locale: str,
        max_runs: int | None,
        incl_header: bool,
        incl_footer: bool,
        values: Literal["fraction", "measure"] = "fraction",
    ) -> GT:
        # The wide report: a row for each step (matched across the runs by its key) and a column
        # for each of the most recent runs, then the trend and change columns; with
        # `values="measure"`, a row for each step that measures a value, with its measures
        _check_any_df_lib(method_used="get_tabular_report")
        df_lib = _select_df_lib(preference="polars")

        runs = self._runs
        is_rtl = lang in RTL_LANGUAGES
        before = "right" if is_rtl else "left"

        first_shown = 0 if max_runs is None else max(0, len(runs) - max_runs)
        shown = range(first_shown, len(runs))
        run_cols = [f"run_{k + 1}" for k in shown]

        by_measure = values == "measure"
        rows = [
            row
            for row in _wide_rows(runs, by_measure=by_measure)
            if any(k in row.steps for k in shown)
        ]
        if by_measure:
            rows = [row for row in rows if _is_measure_row(row, runs)]

        # With the runs of several tables, the steps of each table are a group of rows
        tbl_names = list(dict.fromkeys(row.tbl_name for row in rows))
        grouped = len(tbl_names) > 1
        if grouped:
            rows.sort(key=lambda row: tbl_names.index(row.tbl_name))

        # The text of the STEP, COLUMNS, and VALUES cells, as in the single report (each row
        # gets that of the step in the latest run that has it)
        step_text: dict[int, dict[str, Any]] = {}

        def text_of(k: int) -> dict[str, Any]:
            if k not in step_text:
                info = _validation_info_as_dict(runs[k].validation_info)
                _add_report_step_text(
                    validation_info=runs[k].validation_info,
                    validation_info_dict=info,
                    lang=lang,
                    locale=locale,
                    interrogation_performed=True,
                    escape_text=getattr(runs[k], "_results_only", False),
                )
                step_text[k] = info
            return step_text[k]

        # With `values="measure"`, each result is a measure (and what it was checked against)
        measures: list[list[_Measure | None]] = []
        if by_measure:
            measures = [_row_measures(row, runs) for row in rows]
            results = [
                [None if m is None else (m.status, m.value) for m in row_measures]
                for row_measures in measures
            ]
        else:
            results = [_row_results(row, runs) for row in rows]
        changes = [_last_change(row_results) for row_results in results]
        marks = _locale_marks(locale)

        # All the fractions in the table are formatted at once (the measures are formatted one
        # by one, with the locale's marks)
        numbers = {0.01}
        for row_results, change in zip(results, changes):
            if by_measure:
                break
            for k in shown:
                result = row_results[k]
                if result is not None and result[1] is not None:
                    numbers.add(result[1])
            if change is not None:
                numbers.update((change[1], change[3], abs(change[3] - change[1])))
        formatted = dict(zip(sorted(numbers), _format_numbers(sorted(numbers), locale, df_lib)))

        step_label = _get_report_text("report_col_step", lang)
        range_label = _get_report_text("anomaly_label", lang)
        baseline_label = _get_report_text("baseline_label", lang)
        names = _run_names(runs[first_shown:])

        data: dict[str, list[str]] = {
            "group": [],
            "type_upd": [],
            "columns_upd": [],
            "values_upd": [],
            **{col: [] for col in run_cols},
            "trend": [],
            "change": [],
        }

        for i_row, (row, row_results, change) in enumerate(zip(rows, results, changes)):
            latest = max(row.steps)
            text = text_of(latest)
            j = row.steps[latest]
            measure_name = _measure_name(runs[latest].validation_info[j].assertion_type)

            def full(value: float, measure_name: str | None = measure_name) -> str:
                return _measure_text(value, measure_name, marks)

            def short(value: float, measure_name: str | None = measure_name) -> str:
                return _measure_text(value, measure_name, marks, short=True)

            data["group"].append(row.tbl_name or "")
            data["type_upd"].append(text["type_upd"][j])
            data["columns_upd"].append(text["columns_upd"][j])
            data["values_upd"].append(text["values_upd"][j])

            for k, col in zip(shown, run_cols):
                result = row_results[k]
                if result is None:
                    # The run doesn't have the step
                    data[col].append("")
                    continue

                status, value = result
                step = runs[k].validation_info[row.steps[k]]
                name = _run_name(runs[k])
                tooltip = [
                    f"{k + 1}. {name}" if name else f"{k + 1}",
                    _format_time(runs[k]),
                    f"{step_label} {step.i}",
                ]
                if status in _STATUS_COLORS and by_measure:
                    measure = measures[i_row][k]
                    assert measure is not None
                    tooltip[-1] += (
                        f": {full(value)} ({_status_label(status, lang)})"
                        if value is not None
                        else f" ({_status_label(status, lang)})"
                    )
                    if measure.lower is not None and measure.upper is not None:
                        tooltip.append(
                            f"{full(measure.lower)} – {full(measure.upper)} ({range_label})"
                        )
                    elif measure.baseline is not None:
                        tooltip.append(f"{full(measure.baseline)} ({baseline_label})")
                    data[col].append(
                        _result_cell_html(
                            status=status,
                            text=short(value) if value is not None else "&mdash;",
                            tooltip="\n".join(tooltip),
                        )
                    )
                elif status in _STATUS_COLORS:
                    tooltip[-1] += (
                        f": {step.n_passed} / {step.n} ({_status_label(status, lang)})"
                        if step.n is not None
                        else f" ({_status_label(status, lang)})"
                    )
                    data[col].append(
                        _result_cell_html(
                            status=status,
                            text=formatted[value] if value is not None else "&mdash;",
                            tooltip="\n".join(tooltip),
                        )
                    )
                else:
                    data[col].append(
                        _no_result_cell_html(
                            eval_error=status == "eval_error", tooltip="\n".join(tooltip)
                        )
                    )

            data["trend"].append(
                _trend_svg(
                    row_results,
                    first_shown=first_shown,
                    is_rtl=is_rtl,
                    measures=measures[i_row] if by_measure else None,
                )
            )
            data["change"].append(
                _measure_change_html(change, text=full, short_text=short)
                if by_measure
                else _change_html(change, formatted)
            )

        if not rows:
            # Without any steps, the table has a row that says so
            for col in data:
                data[col].append("")
            data["type_upd"][0] = _get_report_text(
                "no_measure_steps_text" if by_measure else "no_validation_steps_text", lang
            )

        if not grouped:
            data.pop("group")

        column_order = [col for col in data if col != "group"]
        if is_rtl:
            column_order.reverse()

        gt_tbl = (
            _fmt_raw_html(_light_mode(GT(df_lib.DataFrame(data), id="pb_wide_tbl")))
            .opt_table_font(font=google_font(name="IBM Plex Sans"))
            .opt_align_table_header(align=before)
            .tab_style(style=style.css("height: 40px;"), locations=loc.body())
            .tab_style(
                style=style.text(weight="bold", color="#666666"), locations=loc.column_labels()
            )
            .tab_style(
                style=style.text(size="28px", weight="bold", align=before, color="#444444"),
                locations=loc.title(),
            )
            .tab_style(
                style=style.text(
                    color="black", font=google_font(name="IBM Plex Mono"), size="11px"
                ),
                locations=loc.body(columns=["type_upd", "columns_upd", "values_upd"]),
            )
            .tab_style(
                style=style.borders(sides=before, color="#E5E5E5", style="dashed"),
                locations=loc.body(columns=["columns_upd", "values_upd"]),
            )
            .tab_style(
                style=style.css("white-space: nowrap; text-overflow: ellipsis; overflow: hidden;"),
                locations=loc.body(columns=["columns_upd", "values_upd"]),
            )
            .tab_style(
                style=style.borders(sides=before, color="#D3D3D3", style="solid"),
                locations=loc.body(columns=[run_cols[0], "trend"]),
            )
            .tab_style(
                style=style.css("padding-left: 3px; padding-right: 3px;"),
                locations=loc.body(columns=run_cols),
            )
            .tab_style(
                style=style.text(align=before),
                locations=[loc.title(), loc.subtitle(), loc.footer()],
            )
            .tab_spanner(label=_get_report_text("report_col_runs", lang), columns=run_cols)
            .cols_label(
                cases={
                    "type_upd": _get_report_text("report_col_step", lang),
                    "columns_upd": _get_report_text("report_col_columns", lang),
                    "values_upd": _get_report_text("report_col_values", lang),
                    **{
                        col: html(_run_label_html(runs[k], k=k, name=names[k - first_shown]))
                        for k, col in zip(shown, run_cols)
                    },
                    "trend": _get_report_text("report_col_trend", lang),
                    "change": _get_report_text("report_col_change", lang),
                }
            )
            .cols_width(
                cases={
                    "type_upd": "190px",
                    "columns_upd": "120px",
                    "values_upd": "120px",
                    **{col: "74px" for col in run_cols},
                    "trend": "112px",
                    "change": "80px",
                }
            )
            .cols_align(align="center", columns=[*run_cols, "trend", "change"])
            .cols_align(align=before, columns=["type_upd", "columns_upd", "values_upd"])
            .cols_move_to_start(columns=column_order)
            .tab_options(table_font_size="90%")
        )

        if grouped:
            gt_tbl = gt_tbl.tab_stub(groupname_col="group").tab_style(
                style=style.text(weight="bold", color="#444444", size="12px"),
                locations=loc.row_groups(),
            )

        if incl_header:
            title_html = _wide_title_html(
                title=title, tbl_names=tbl_names, lang=lang, default=self._default_title(lang)
            )
            gt_tbl = gt_tbl.tab_header(
                title=html(title_html),
                subtitle=html(_wide_subtitle_html(runs=runs[first_shown:], lang=lang)),
            )

        if incl_footer and first_shown > 0:
            note = _get_report_text("multi_validation_runs_shown_text", lang).format(
                shown=len(shown), total=len(runs)
            )
            gt_tbl = gt_tbl.tab_source_note(
                source_note=html(
                    f'<span{_dir_attr(lang)} style="font-size: 12px; color: #666666;">'
                    f"{html_module.escape(note)}</span>"
                )
            )

        # Quarto would otherwise restyle the table (Great Tables 0.17.0 and later can stop that)
        if version("great_tables") >= "0.17.0":
            gt_tbl = gt_tbl.tab_options(quarto_disable_processing=True)

        return gt_tbl

    def _summary_report(
        self, title: str | None, lang: str, by: Literal["tbl_name"] | None, incl_header: bool
    ) -> GT:
        # The summary report: a row for each run (or, by table, for the latest run of each
        # table), with the runs that most need attention first
        _check_any_df_lib(method_used="get_tabular_report")
        df_lib = _select_df_lib(preference="polars")

        runs = self._runs
        is_rtl = lang in RTL_LANGUAGES
        before = "right" if is_rtl else "left"

        groups = _summary_groups(runs, by=by)
        statuses = [_run_status(runs[group[-1]]) for group in groups]
        order = sorted(range(len(groups)), key=lambda g: _STATUS_ORDER.index(statuses[g]))

        data: dict[str, list[str]] = {
            "status_color": [],
            "run": [],
            "tbl": [],
            "label": [],
            "runs": [],
            "time": [],
            "steps": [],
            "pass": [],
            "fail": [],
            "health": [],
            "trend": [],
            "level": [],
        }

        for g in order:
            group, status = groups[g], statuses[g]
            k = group[-1]
            validation = runs[k]
            n_steps, n_pass, n_fail = _step_counts(validation)
            name = _run_name(validation)

            data["status_color"].append(_STATUS_COLORS[status])
            data["run"].append(
                f'<span title="{html_module.escape(name)}" style="font-family: {_MONO_FONT}; '
                f'font-size: 12px; font-weight: 600; color: #888888;">{k + 1}</span>'
            )
            data["tbl"].append(_table_html(validation))
            data["label"].append(html_module.escape(validation.label) if validation.label else "")
            data["runs"].append(_count_html(len(group)))
            data["time"].append(
                f'<span dir="ltr" title="{_format_time(validation)}" '
                f'style="{_VALUE_STYLE} color: #777777; font-size: 11px; white-space: nowrap;">'
                f"{_format_time(validation)}</span>"
            )
            data["steps"].append(_count_html(n_steps))
            data["pass"].append(_count_html(n_pass))
            data["fail"].append(_count_html(n_fail, emphasize=True))
            data["health"].append(_health_html(_run_health_score(validation)))

            # The health score of each run of the table, in the run's status color
            history: list[tuple[str, float | None] | None] = []
            for j in group:
                score = _run_health_score(runs[j])
                history.append((_run_status(runs[j]), None if score is None else score / 100))
            data["trend"].append(_trend_svg(history, first_shown=0, is_rtl=is_rtl))
            data["level"].append(_level_html(status))

        if by is None:
            data.pop("runs")
            data.pop("trend")
        else:
            data.pop("run")

        column_order = list(data)
        if is_rtl:
            column_order.reverse()

        labels = {
            "status_color": "",
            "run": "",
            "tbl": _get_report_text("report_col_table", lang),
            "label": _get_report_text("report_col_label", lang),
            "runs": _get_report_text("report_col_runs", lang),
            "time": _get_report_text("report_col_time", lang),
            "steps": _get_report_text("report_col_steps", lang),
            "pass": _get_report_text("report_col_pass", lang),
            "fail": _get_report_text("report_col_fail", lang),
            "health": _get_report_text("report_health_score", lang).upper(),
            "trend": _get_report_text("report_col_trend", lang),
            "level": _get_report_text("report_col_level", lang),
        }
        widths = {
            "status_color": "4px",
            "run": "36px",
            "tbl": "210px",
            "label": "200px",
            "runs": "64px",
            "time": "180px",
            "steps": "64px",
            "pass": "64px",
            "fail": "64px",
            "health": "130px",
            "trend": "112px",
            "level": "96px",
        }
        centered = ["run", "runs", "steps", "pass", "fail", "trend", "level"]

        # The narrow columns grow to fit long translated labels
        for col in ("runs", "steps", "pass", "fail", "level", "health"):
            widths[col] = f"{max(int(widths[col][:-2]), _caption_width(labels[col]) + 14)}px"

        gt_tbl = (
            _fmt_raw_html(_light_mode(GT(df_lib.DataFrame(data), id="pb_summary_tbl")))
            .opt_table_font(font=google_font(name="IBM Plex Sans"))
            .opt_align_table_header(align=before)
            .tab_style(style=style.css("height: 40px;"), locations=loc.body())
            .tab_style(
                style=style.text(weight="bold", color="#666666"), locations=loc.column_labels()
            )
            .tab_style(
                style=style.text(size="28px", weight="bold", align=before, color="#444444"),
                locations=loc.title(),
            )
            .tab_style(
                style=style.fill(color=from_column(column="status_color")),
                locations=loc.body(columns="status_color"),
            )
            .tab_style(
                style=style.text(color="transparent", size="0px"),
                locations=loc.body(columns="status_color"),
            )
            .tab_style(
                style=style.css("white-space: nowrap; text-overflow: ellipsis; overflow: hidden;"),
                locations=loc.body(columns=["tbl", "label"]),
            )
            .tab_style(
                style=style.text(size="13px", color="#333333"),
                locations=loc.body(columns="label"),
            )
            .tab_style(
                style=style.borders(sides=before, color="#D3D3D3", style="solid"),
                locations=loc.body(columns=["time", "health"]),
            )
            .tab_style(
                style=style.text(align=before),
                locations=[loc.title(), loc.subtitle()],
            )
            .cols_label(cases={col: label for col, label in labels.items() if col in data})
            .cols_width(cases={col: width for col, width in widths.items() if col in data})
            .cols_align(align="center", columns=[col for col in centered if col in data])
            .cols_align(align=before, columns=["tbl", "label", "time", "health"])
            .cols_move_to_start(columns=column_order)
            .tab_options(table_font_size="90%")
        )

        if incl_header:
            tbl_names = list(dict.fromkeys(validation.tbl_name for validation in runs))
            gt_tbl = gt_tbl.tab_header(
                title=html(
                    _wide_title_html(
                        title=title,
                        tbl_names=tbl_names,
                        lang=lang,
                        default=self._default_title(lang),
                    )
                ),
                subtitle=html(_summary_subtitle_html(runs=runs, statuses=statuses, lang=lang)),
            )

        # Quarto would otherwise restyle the table (Great Tables 0.17.0 and later can stop that)
        if version("great_tables") >= "0.17.0":
            gt_tbl = gt_tbl.tab_options(quarto_disable_processing=True)

        return gt_tbl

    def get_dataframe(
        self,
        shape: Literal["long", "wide", "summary", "dimensions"] = "long",
        tbl_type: Literal["polars", "pandas", "duckdb"] = "polars",
        by: Literal["tbl_name"] | None = None,
    ) -> Any:
        """
        Get the results of every step of every run as a DataFrame.

        By default, the `get_dataframe()` method stacks the results of the runs (from
        [`Validate.get_dataframe_report()`](`pointblank.Validate.get_dataframe_report`)) in one
        table, with a row for each step of each run. With `shape="wide"`, it gives the table that
        the wide report shows instead: a row for each step, and a column for each run. With
        `shape="summary"`, it gives the table that the summary report shows: a row for each run
        (or for each table), and with `shape="dimensions"`, the scores of the data quality
        dimensions of each run. All four are described below.

        ## The long table

        The first columns say which run the row is from:

        - `run`: the run number (`1` is the first run, in the order of the `MultiValidate` object)
        - `tbl_name`: the name of the run's table (`tbl_name=` of `Validate`)
        - `label`: the label of the run's validation
        - `time_end`: when the run's interrogation ended (in UTC)
        - `step_key`: a key that identifies the step across runs

        The next columns are those of `get_dataframe_report()`, from `active` and `step_number`
        to `segmented`, followed by `segment`: the step's segment, as `column / value` (`None` for
        a step that isn't segmented), as in the wide table. This table is the place to start for a
        dashboard, a log of results, or an analysis of how the results change between runs.

        The last four columns are for the steps that measure a value of the table, like the row
        count of [`row_count_match()`](`pointblank.Validate.row_count_match`), the fraction of
        Null values of [`col_pct_null()`](`pointblank.Validate.col_pct_null`), or the sum of
        [`col_sum_eq()`](`pointblank.Validate.col_sum_eq`):

        - `measure`: the value that the step measured in the run
        - `baseline`: the value of the step's [`baseline()`](`pointblank.baseline`), or the center
          of the normal range of its [`anomaly()`](`pointblank.anomaly`)
        - `baseline_lower` and `baseline_upper`: the ends of the normal range of an `anomaly()`

        They're `None` for the other steps, and `baseline` is `None` for a step that was checked
        against a fixed value (or that had no baseline yet). With these columns, the measures of a
        step can be followed over the runs, as in the wide report with `values="measure"`.

        The step key is the same for steps that check the same thing in different runs, even if
        they have different step numbers (because steps were added or removed between the runs),
        so it's what to group by to follow a step over the runs. It's a hash of the step's method,
        columns, values, `na_pass=`, `pre=` function (by its source code), and segment. Other
        arguments, like the thresholds and the brief, don't change it, so they can be edited
        without breaking the history of the step. A step with a column selector or `segments=` is
        checked as a step for each column and segment, and each of those has its own key.

        ## The wide table

        With `shape="wide"`, the steps of the runs are matched by their step keys (within each
        table), as in the wide report of
        [`get_tabular_report()`](`pointblank.MultiValidate.get_tabular_report`), so there's a row
        for each step, in the order the steps first appear. Its columns are:

        - `tbl_name`: the name of the table of the runs that have the step
        - `step_key`: the step's key (a step without a key has a row of its own)
        - `step_description`: the step's validation method (e.g., `"col_vals_gt"`)
        - `columns`: the column the step checks (the names separated by commas, for a step on
          several columns)
        - `segment`: the step's segment, as `column / value` (`None` for a step that isn't
          segmented)
        - `run_1`, `run_2`, ...: the fraction of test units that passed in each run

        A run's value is `None` if the run doesn't have the step, or if the step has no result in
        it (because it was inactive or couldn't be evaluated). The text columns are from the latest
        run that has the step.

        ## The summary table

        With `shape="summary"`, there's a row for each run, in the order of the `MultiValidate`
        object, with the values of the summary report of
        [`get_tabular_report()`](`pointblank.MultiValidate.get_tabular_report`). Its columns are:

        - `run`, `tbl_name`, `label`, and `time_end`: as in the long table
        - `status`: the status of the run, as `"critical"`, `"error"`, or `"warning"` (the highest
          threshold level reached), `"failed"` (for a run with failing test units that didn't
          reach a threshold level), or `"passed"`
        - `steps`, `steps_passed`, and `steps_failed`: the number of steps, and of those where
          every test unit passed and where some failed
        - `health_score`: the health score of the run, from `0` to `100` (see
          [`Validate.get_health_score()`](`pointblank.Validate.get_health_score`)), or `None` for
          a run without any test units

        With `by="tbl_name"`, there's a row for each table instead (in the order the tables first
        appear), with the values of the table's latest run. The `run` column is replaced by
        `runs` (the number of runs of the table) and `latest_run` (the run number of its latest
        run). The runs without a `tbl_name=` share a row.

        ## The dimensions table

        With `shape="dimensions"`, there's a row for each data quality dimension of each run (in
        the order of the runs), with the dimension's score in the run, as in the scorecard of
        [`get_scorecard()`](`pointblank.MultiValidate.get_scorecard`). Its columns are:

        - `run`, `tbl_name`, `label`, and `time_end`: as in the long table
        - `dimension`: the dimension (e.g., `"completeness"`)
        - `n_passed` and `n`: the numbers of passing and of all test units of the run's steps in
          the dimension
        - `score`: the dimension's score, from `0` to `100` (the share of its test units that
          passed, as in [`Validate.get_dimension_scores()`](`pointblank.Validate.get_dimension_scores`))

        A run has a row for each dimension of its steps that have a result (an inactive step, or
        one that couldn't be evaluated, has none). With this table, the scores of the dimensions
        can be followed over the runs in a chart or a dashboard.

        Parameters
        ----------
        shape
            The shape of the table: `"long"` (the default) for a row for each step of each run,
            `"wide"` for a row for each step and a column for each run, `"summary"` for a row for
            each run, or `"dimensions"` for a row for each data quality dimension of each run.
        tbl_type
            The type of table to return: `"polars"` (the default), `"pandas"`, or `"duckdb"` (an
            Ibis table, as in `get_dataframe_report()`).
        by
            For the summary table, `None` (the default) for a row for each run, or `"tbl_name"`
            for a row for each table, with the values of its latest run.

        Returns
        -------
        Any
            A table with a row for each step of each run (or, with `shape="wide"`, a row for each
            step, with `shape="summary"`, a row for each run or table, and with
            `shape="dimensions"`, a row for each dimension of each run).

        Raises
        ------
        ValueError
            If `shape=`, `tbl_type=`, or `by=` isn't one of the allowed values, or if there are no
            runs.

        Examples
        --------
        Here are two runs of a validation with one step:

        ```{python}
        import pointblank as pb
        import polars as pl

        runs = [
            pb.Validate(data=pl.DataFrame({"a": a}), tbl_name="readings")
            .col_vals_gt(columns="a", value=0)
            .interrogate()
            for a in ([1, 2, 3], [4, -5, 6])
        ]

        results = pb.MultiValidate(*runs).get_dataframe()

        results.select("run", "tbl_name", "step_number", "units", "pass_n", "failed_n")
        ```

        Since it's a regular DataFrame, it can be filtered and summarized like any other. For
        example, `results.filter(~pl.col("all_units_passed"))` gives just the steps that had
        failing test units, with the run each one is in.

        Now suppose that a step was added at the start of the validation before the second run,
        so the `col_vals_gt()` step is step 1 in the first run and step 2 in the second:

        ```{python}
        first = (
            pb.Validate(data=pl.DataFrame({"a": [1, 2, 3]}))
            .col_vals_gt(columns="a", value=0)
            .interrogate()
        )
        second = (
            pb.Validate(data=pl.DataFrame({"a": [4, -5, 6]}))
            .col_vals_not_null(columns="a")
            .col_vals_gt(columns="a", value=0)
            .interrogate()
        )

        results = pb.MultiValidate(first, second).get_dataframe()

        (
            results.group_by("step_key", maintain_order=True)
            .agg(pl.col("step_number"), pl.col("failed_n"))
        )
        ```

        Grouping by `step_key` puts the `col_vals_gt()` steps of both runs together (with step
        numbers `1` and `2`), and the new `col_vals_not_null()` step, which only the second run
        has, in a group of its own.

        The wide table does that matching already, with a row for each step and a column for each
        run:

        ```{python}
        pb.MultiValidate(first, second).get_dataframe(shape="wide").drop("step_key")
        ```

        The `col_vals_gt()` step's fraction passed went from `1.0` in the first run to about
        `0.67` in the second. The `col_vals_not_null()` step has `null` for the first run, since
        that run doesn't have it.

        The summary table has a row for each run:

        ```{python}
        (
            pb.MultiValidate(first, second)
            .get_dataframe(shape="summary")
            .select("run", "status", "steps", "steps_failed", "health_score")
        )
        ```

        The second run has a failing step (with no thresholds set, its status is `"failed"`), so
        its health score is lower. Filtering on `status` is a quick way to find the runs that need
        a closer look.

        The dimensions table has the score of each dimension in each run:

        ```{python}
        (
            pb.MultiValidate(first, second)
            .get_dataframe(shape="dimensions")
            .select("run", "dimension", "n_passed", "n", "score")
        )
        ```

        The first run has only the validity step, and the second has a completeness step as well
        (all three values of `a` are there), while its validity score dropped to about 67%.
        """
        if shape not in ("long", "wide", "summary", "dimensions"):
            raise ValueError(
                f'`shape=` must be "long", "wide", "summary", or "dimensions", not {shape!r}.'
            )

        if by not in (None, "tbl_name"):
            raise ValueError(f'`by=` must be None or "tbl_name", not {by!r}.')

        if tbl_type not in ("polars", "pandas", "duckdb"):
            raise ValueError(
                f'`tbl_type=` must be "polars", "pandas", or "duckdb", not {tbl_type!r}.'
            )

        if not self._runs:
            raise ValueError("There are no validations in the `MultiValidate` object.")

        if shape == "wide":
            return self._wide_dataframe(tbl_type)

        if shape == "summary":
            return self._summary_dataframe(tbl_type, by=by)

        if shape == "dimensions":
            return self._dimensions_dataframe(tbl_type)

        run_info = [
            {
                "run": k,
                "tbl_name": validation.tbl_name,
                "label": validation.label,
                "time_end": _run_time(validation),
            }
            for k, validation in enumerate(self._runs, start=1)
        ]
        # The key of each step, by step number
        step_keys = [
            {step.i: step.sha1 for step in validation.validation_info} for validation in self._runs
        ]
        # The segment of each step (as `column / value`), by step number
        segments = [
            {
                step.i: None if step.segments is None else _segment_label(step.segments)
                for step in validation.validation_info
            }
            for validation in self._runs
        ]
        # The measure of each step and what it was checked against, by step number (only the
        # numbers that aren't `None`)
        measures: list[dict[str, dict[int, float]]] = []
        for validation in self._runs:
            numbers: dict[str, dict[int, float]] = {name: {} for name in _MEASURE_COLS}
            for step in validation.validation_info:
                for name, number in zip(_MEASURE_COLS, _step_measures(step)):
                    if number is not None and step.i is not None:
                        numbers[name][step.i] = float(number)
            measures.append(numbers)
        reports = [validation.get_dataframe_report(tbl_type=tbl_type) for validation in self._runs]

        if tbl_type == "polars":
            import polars as pl

            frames = []
            for info, keys, segs, numbers, report in zip(
                run_info, step_keys, segments, measures, reports
            ):
                frames.append(
                    report.select(
                        pl.lit(info["run"], dtype=pl.Int64).alias("run"),
                        pl.lit(info["tbl_name"], dtype=pl.String).alias("tbl_name"),
                        pl.lit(info["label"], dtype=pl.String).alias("label"),
                        pl.lit(info["time_end"], dtype=pl.Datetime("us", "UTC")).alias("time_end"),
                        pl.col("step_number")
                        .replace_strict(keys, default=None, return_dtype=pl.String)
                        .alias("step_key"),
                        pl.all(),
                        pl.col("step_number")
                        .replace_strict(segs, default=None, return_dtype=pl.String)
                        .alias("segment"),
                        *(
                            pl.col("step_number")
                            .replace_strict(numbers[name], default=None, return_dtype=pl.Float64)
                            .alias(name)
                            for name in _MEASURE_COLS
                        ),
                    )
                )
            return pl.concat(frames, how="vertical")

        if tbl_type == "pandas":
            import pandas as pd

            frames = []
            for info, keys, segs, numbers, report in zip(
                run_info, step_keys, segments, measures, reports
            ):
                frame = report.copy()
                for position, (name, value) in enumerate(info.items()):
                    frame.insert(position, name, value)
                frame.insert(len(info), "step_key", frame["step_number"].map(keys))
                frame["segment"] = frame["step_number"].map(segs).astype(object)
                for name in _MEASURE_COLS:
                    frame[name] = frame["step_number"].map(numbers[name]).astype("float64")
                frames.append(frame)
            return pd.concat(frames, ignore_index=True)

        import ibis

        tables = []
        for info, keys, segs, numbers, report in zip(
            run_info, step_keys, segments, measures, reports
        ):
            # The measures are joined from a table (rather than written into the query as
            # literals, which DuckDB reads as decimals, losing some of their digits)
            step_numbers = [i for i in keys if i is not None]
            measure_tbl = ibis.memtable(
                {
                    "_step": step_numbers,
                    **{
                        name: [numbers[name].get(i) for i in step_numbers] for name in _MEASURE_COLS
                    },
                },
                schema={"_step": "int64", **{name: "float64" for name in _MEASURE_COLS}},
            )
            report = report.left_join(measure_tbl, report.step_number == measure_tbl._step).drop(
                "_step"
            )
            cases = [(report.step_number == i, key) for i, key in keys.items() if key is not None]
            segment_cases = [
                (report.step_number == i, segment)
                for i, segment in segs.items()
                if segment is not None and i is not None
            ]
            columns = {name: report[name] for name in report.columns}
            # The segment goes after the columns of `get_dataframe_report()` (before the measures)
            n_report = len(columns) - len(_MEASURE_COLS)
            tables.append(
                report.select(
                    run=ibis.literal(info["run"], type="int64"),
                    tbl_name=ibis.literal(info["tbl_name"], type="string"),
                    label=ibis.literal(info["label"], type="string"),
                    time_end=ibis.literal(info["time_end"], type="timestamp('UTC')"),
                    step_key=(
                        ibis.cases(*cases, else_=ibis.null("string"))
                        if cases
                        else ibis.null("string")
                    ),
                    **dict(list(columns.items())[:n_report]),
                    segment=(
                        ibis.cases(*segment_cases, else_=ibis.null("string"))
                        if segment_cases
                        else ibis.null("string")
                    ),
                    **dict(list(columns.items())[n_report:]),
                )
            )
        # A union doesn't keep the order of the rows, so it's restored
        return ibis.union(*tables).order_by(["run", "step_number"])

    def _wide_dataframe(self, tbl_type: str) -> Any:
        # A row for each step (matched by key across the runs, as in the wide report), and a
        # column with each run's fraction passed
        runs = self._runs
        rows = _wide_rows(runs)

        data: dict[str, list[Any]] = {
            name: [] for name in ("tbl_name", "step_key", "step_description", "columns", "segment")
        }
        run_cols = [f"run_{k + 1}" for k in range(len(runs))]
        for name in run_cols:
            data[name] = []

        for row in rows:
            # The step's text is from the latest run that has it
            k = max(row.steps)
            step = runs[k].validation_info[row.steps[k]]
            column = step.column
            data["tbl_name"].append(row.tbl_name)
            data["step_key"].append(row.step_key)
            data["step_description"].append(step.assertion_type)
            data["columns"].append(
                ", ".join(str(x) for x in column)
                if isinstance(column, (list, tuple))
                else (None if column is None else str(column))
            )
            data["segment"].append(None if step.segments is None else _segment_label(step.segments))
            for name, result in zip(run_cols, _row_results(row, runs)):
                data[name].append(None if result is None else result[1])

        if tbl_type == "polars":
            import polars as pl

            schema: dict[str, Any] = {name: pl.String for name in data}
            schema.update({name: pl.Float64 for name in run_cols})
            return pl.DataFrame(data, schema=schema)

        if tbl_type == "pandas":
            import pandas as pd

            frame = pd.DataFrame(
                {name: pd.Series(values, dtype=object) for name, values in data.items()}
            )
            frame[run_cols] = frame[run_cols].astype("float64")
            return frame

        import ibis

        ibis_schema = {name: "string" for name in data}
        ibis_schema.update({name: "float64" for name in run_cols})
        return ibis.memtable(data, schema=ibis_schema)

    def _summary_dataframe(self, tbl_type: str, by: Literal["tbl_name"] | None) -> Any:
        # A row for each run (or, by table, for the latest run of each table), in the order of
        # the runs, with the values of the summary report
        runs = self._runs
        names = ["run", "tbl_name", "label", "time_end", "status"]
        if by is not None:
            names = ["tbl_name", "runs", "latest_run", "label", "time_end", "status"]
        names += ["steps", "steps_passed", "steps_failed", "health_score"]
        data: dict[str, list[Any]] = {name: [] for name in names}

        for values in _summary_rows(runs, by=by):
            for name in names:
                data[name].append(values[name])

        int_cols = [name for name in ("run", "runs", "latest_run") if name in data]
        int_cols += ["steps", "steps_passed", "steps_failed"]
        str_cols = ["tbl_name", "label", "status"]

        if tbl_type == "polars":
            import polars as pl

            schema: dict[str, Any] = {name: pl.Int64 for name in int_cols}
            schema.update({name: pl.String for name in str_cols})
            schema.update({"time_end": pl.Datetime("us", "UTC"), "health_score": pl.Float64})
            return pl.DataFrame(data, schema={name: schema[name] for name in names})

        if tbl_type == "pandas":
            import pandas as pd

            frame = pd.DataFrame(data)
            frame[int_cols] = frame[int_cols].astype("int64")
            frame[str_cols] = frame[str_cols].astype(object)
            frame["time_end"] = pd.to_datetime(frame["time_end"], utc=True)
            frame["health_score"] = frame["health_score"].astype("float64")
            return frame

        import ibis

        ibis_schema = {name: "int64" for name in int_cols}
        ibis_schema.update({name: "string" for name in str_cols})
        ibis_schema.update({"time_end": "timestamp('UTC')", "health_score": "float64"})
        return ibis.memtable(data, schema={name: ibis_schema[name] for name in names})

    def _dimensions_dataframe(self, tbl_type: str) -> Any:
        # A row for each dimension of each run, with the dimension's test units and score
        names = ["run", "tbl_name", "label", "time_end", "dimension", "n_passed", "n", "score"]
        data: dict[str, list[Any]] = {name: [] for name in names}

        for k, validation in enumerate(self._runs, start=1):
            units = _aggregate_dimension_units(validation.validation_info)
            scores = _compute_dimension_scores(validation.validation_info)
            dimensions = [d for d in DIMENSION_NAMES if d in units]
            dimensions += [d for d in units if d not in DIMENSION_NAMES]
            for dimension in dimensions:
                n_passed, n = units[dimension]
                data["run"].append(k)
                data["tbl_name"].append(validation.tbl_name)
                data["label"].append(validation.label)
                data["time_end"].append(_run_time(validation))
                data["dimension"].append(dimension)
                data["n_passed"].append(n_passed)
                data["n"].append(n)
                data["score"].append(scores[dimension])

        int_cols = ["run", "n_passed", "n"]
        str_cols = ["tbl_name", "label", "dimension"]

        if tbl_type == "polars":
            import polars as pl

            schema: dict[str, Any] = {name: pl.Int64 for name in int_cols}
            schema.update({name: pl.String for name in str_cols})
            schema.update({"time_end": pl.Datetime("us", "UTC"), "score": pl.Float64})
            return pl.DataFrame(data, schema={name: schema[name] for name in names})

        if tbl_type == "pandas":
            import pandas as pd

            frame = pd.DataFrame(data, columns=names)
            frame[int_cols] = frame[int_cols].astype("int64")
            frame[str_cols] = frame[str_cols].astype(object)
            frame["time_end"] = pd.to_datetime(frame["time_end"], utc=True)
            frame["score"] = frame["score"].astype("float64")
            return frame

        import ibis

        ibis_schema = {name: "int64" for name in int_cols}
        ibis_schema.update({name: "string" for name in str_cols})
        ibis_schema.update({"time_end": "timestamp('UTC')", "score": "float64"})
        return ibis.memtable(data, schema={name: ibis_schema[name] for name in names})

    def all_passed(self) -> bool:
        """
        Determine if every step of every run passed.

        A run passes when [`Validate.all_passed()`](`pointblank.Validate.all_passed`) is `True`
        for it: every active step was evaluated and had no failing test units. Thresholds don't
        affect this; for a verdict based on threshold levels, use
        [`above_threshold()`](`pointblank.MultiValidate.above_threshold`).

        Returns
        -------
        bool
            `True` if every run passed (or if there are no runs), `False` otherwise.

        Examples
        --------
        Of these two runs, the second has a failing test unit:

        ```{python}
        import pointblank as pb
        import polars as pl

        multi = pb.MultiValidate(
            *[
                pb.Validate(data=pl.DataFrame({"a": a})).col_vals_gt(columns="a", value=0).interrogate()
                for a in ([1, 2, 3], [4, -5, 6])
            ]
        )

        multi.all_passed()
        ```

        So the set as a whole doesn't pass.
        """
        return all(validation.all_passed() for validation in self._runs)

    def above_threshold(self, level: str = "warning") -> bool:
        """
        Determine if any run reached a threshold level.

        Parameters
        ----------
        level
            The threshold level: `"warning"` (the default), `"error"`, or `"critical"`.

        Returns
        -------
        bool
            `True` if a step of any run reached the threshold level, `False` otherwise.

        Raises
        ------
        ValueError
            If `level=` isn't a threshold level.

        Examples
        --------
        Here, the second run reaches the warning level (one failing test unit), but not the error
        level (two):

        ```{python}
        import pointblank as pb
        import polars as pl

        multi = pb.MultiValidate(
            *[
                pb.Validate(data=pl.DataFrame({"a": a}), thresholds=(1, 2))
                .col_vals_gt(columns="a", value=0)
                .interrogate()
                for a in ([1, 2, 3], [4, -5, 6])
            ]
        )

        multi.above_threshold(level="warning"), multi.above_threshold(level="error")
        ```

        A job that collects the results can use this to decide whether to stop or to alert
        someone.
        """
        level = _check_level(level)
        return any(validation.above_threshold(level=level) for validation in self._runs)

    def get_health_score(
        self, by: Literal["run", "tbl_name", "label"] | None = None
    ) -> float | dict[Any, float]:
        """
        Get the health score of all runs together, or of each run or table.

        The health score (see [`Validate.get_health_score()`](`pointblank.Validate.get_health_score`))
        is the share of test units that passed, as a percentage from `0` to `100`. Here, it's
        computed over the steps of all runs, so a run with more test units counts for more. With
        `by=`, there's a score for each run, each table, or each label instead.

        Parameters
        ----------
        by
            How to group the runs: `None` (the default) for a single score over all runs, `"run"`
            for a score for each run (by run number), `"tbl_name"` for a score for each table name
            (over all runs of the table), or `"label"` for a score for each label.

        Returns
        -------
        float | dict[Any, float]
            The health score, or a dictionary of scores by run number, table name, or label. A
            group without steps that can be scored is left out of the dictionary.

        Examples
        --------
        Here are two runs for one table and one run for another:

        ```{python}
        import pointblank as pb
        import polars as pl

        def check(a, tbl_name):
            return (
                pb.Validate(data=pl.DataFrame({"a": a}), tbl_name=tbl_name)
                .col_vals_gt(columns="a", value=0)
                .interrogate()
            )

        multi = pb.MultiValidate(
            check([1, 2, 3, 4], "orders"),
            check([1, 2, 3, -4], "orders"),
            check([-1, 2], "customers"),
        )

        multi.get_health_score()
        ```

        Eight of the ten test units passed. By table, the score is the share over the runs of each
        table:

        ```{python}
        multi.get_health_score(by="tbl_name")
        ```

        The `orders` table passed seven of its eight test units, and `customers` one of two.
        """
        if by not in (None, "run", "tbl_name", "label"):
            raise ValueError(f'`by=` must be None, "run", "tbl_name", or "label", not {by!r}.')

        weights = _dimension_weights()

        if by is None:
            steps = [step for validation in self._runs for step in validation.validation_info]
            return _compute_health_score(steps, dimension_weights=weights)

        return {
            key: _compute_health_score(steps, dimension_weights=weights)
            for key, steps in _steps_by(self._runs, by).items()
            if _aggregate_dimension_units(steps)
        }

    def get_dimension_scores(
        self, by: Literal["run", "tbl_name", "label"] | None = None
    ) -> dict[Any, Any]:
        """
        Get the score of each data quality dimension over all runs, or for each run or table.

        Each step of a validation has a data quality dimension (like `"completeness"` or
        `"validity"`), and a dimension's score is the share of its test units that passed, as a
        percentage from `0` to `100` (see
        [`Validate.get_dimension_scores()`](`pointblank.Validate.get_dimension_scores`)). Here,
        the scores are computed over the steps of all runs, so a run with more test units counts
        for more. With `by=`, there are scores for each run, each table, or each label instead,
        and `by="run"` gives the scores of each run, to follow how each dimension changed from run
        to run.

        Parameters
        ----------
        by
            How to group the runs: `None` (the default) for the scores over all runs, `"run"` for
            the scores of each run (by run number), `"tbl_name"` for the scores of each table name
            (over all runs of the table), or `"label"` for the scores of each label.

        Returns
        -------
        dict[Any, Any]
            A dictionary of the score of each dimension, or, with `by=`, a dictionary of such
            dictionaries by run number, table name, or label. A group without steps that can be
            scored is left out.

        Examples
        --------
        Here are three nightly runs of a validation of an `orders` table, with a check for
        missing emails (completeness) and a check that the amounts are positive (validity):

        ```{python}
        import pointblank as pb
        import polars as pl

        def check(n_missing, n_negative):
            orders = pl.DataFrame(
                {
                    "email": [None] * n_missing + ["a@example.com"] * (100 - n_missing),
                    "amount": [-1.0] * n_negative + [20.0] * (100 - n_negative),
                }
            )
            return (
                pb.Validate(data=orders, tbl_name="orders")
                .col_vals_not_null(columns="email")
                .col_vals_gt(columns="amount", value=0)
                .interrogate()
            )

        multi = pb.MultiValidate(check(1, 0), check(2, 1), check(1, 6))

        multi.get_dimension_scores(by="run")
        ```

        Completeness stays at 98% to 99% in every run, while validity drops to 94% in the third
        run, when six of the amounts are negative. Over all the runs together, the scores are the
        shares of the test units of all three:

        ```{python}
        multi.get_dimension_scores()
        ```

        For a chart of the scores over the runs, use
        [`get_scorecard()`](`pointblank.MultiValidate.get_scorecard`), or
        `get_dataframe(shape="dimensions")` for a table of them.
        """
        if by not in (None, "run", "tbl_name", "label"):
            raise ValueError(f'`by=` must be None, "run", "tbl_name", or "label", not {by!r}.')

        if by is None:
            steps = [step for validation in self._runs for step in validation.validation_info]
            return _compute_dimension_scores(steps)

        return {
            key: _compute_dimension_scores(steps)
            for key, steps in _steps_by(self._runs, by).items()
            if _aggregate_dimension_units(steps)
        }

    def get_scorecard(self, title: str | None = ":default:", lang: str | None = None) -> GT:
        """
        Get a scorecard of the data quality dimensions, with how each one changed over the runs.

        The scorecard has a row for each data quality dimension of the runs (like completeness or
        validity), with the score of the latest run, a small chart of the score over all the runs,
        and the change from the run before. It answers the questions a single run's scorecard (see
        [`Validate.get_scorecard()`](`pointblank.Validate.get_scorecard`)) can't: is this score
        normal for the table, and did it just change?

        Each row has:

        - **dimension**: the dimension, as a badge in its color
        - **score**: the dimension's score in the latest run (the share of its test units that
          passed), as a bar and a percentage, or an em dash if the latest run has no steps in the
          dimension
        - **trend**: the score in each run that has the dimension, from the first run to the
          latest; the chart goes from 100% at the top down to the lowest score rounded down to a
          multiple of 10% (90% at the highest), so that a drop of a few points stands out
        - **change**: the change in the score from the run before (of those with the dimension)
          to the latest run, in percentage points, in green for a rise and red for a drop (with
          both scores and their run numbers in the tooltip)
        - **units**: the numbers of passing and of all test units of the dimension in the latest
          run

        The runs are grouped by table (`tbl_name=` of `Validate`), and the latest run of a table
        is its last in the order of the `MultiValidate` object (as in the summary report of
        [`get_tabular_report()`](`pointblank.MultiValidate.get_tabular_report`)). With one table,
        the header has the health score of its latest run. With several, each table has a group
        of rows, and its label has that health score.

        Parameters
        ----------
        title
            The title of the scorecard. The default, `":default:"`, gives a title in the language
            of the scorecard, with the name of the table if all runs have the same one. Use
            `":tbl_name:"` for just the name of the table, `":none:"` (or `None`) for no title, or
            provide your own text (which can have Markdown).
        lang
            The language of the scorecard, as a two-letter code (e.g., `"fr"`). By default, it's
            the language of the first run.

        Returns
        -------
        GT
            A GT table (from the Great Tables package), which can be styled further or saved like
            any other.

        Raises
        ------
        ValueError
            If there are no runs, or if `lang=` isn't a supported language.

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Here's a week of nightly runs of a validation of an `orders` table, with a check for
        missing emails (completeness), a check that the amounts are positive (validity), and a
        check for duplicate rows (uniqueness). On the last night, some of the amounts are
        negative:

        ```{python}
        import pointblank as pb
        import polars as pl

        def orders_on(night, n_missing, n_negative):
            orders = pl.DataFrame(
                {
                    "id": range(1000),
                    "email": [None] * n_missing + ["a@example.com"] * (1000 - n_missing),
                    "amount": [-1.0] * n_negative + [20.0] * (1000 - n_negative),
                }
            )
            return (
                pb.Validate(data=orders, tbl_name="orders", label=f"Night {night}")
                .col_vals_not_null(columns="email")
                .col_vals_gt(columns="amount", value=0)
                .rows_distinct()
                .interrogate()
            )

        missing = [10, 12, 9, 11, 10, 13, 12]
        negative = [2, 1, 3, 2, 2, 1, 59]

        multi = pb.MultiValidate(
            *[orders_on(night, m, n) for night, (m, n) in enumerate(zip(missing, negative), start=1)]
        )
        ```

        ```{python}
        #| echo: false
        #| output: false
        # The runs above all ended a moment ago; give them the times of the nightly runs of a week
        import datetime

        for k, run in enumerate(multi._runs):
            run.time_end = datetime.datetime(2026, 11, 23 + k, 2, 0, tzinfo=datetime.timezone.utc)
        ```

        Its scorecard has a row for each of the three dimensions:

        ```{python}
        multi.get_scorecard()
        ```

        Validity was about 99.8% every night, and fell by 5.8 points on the last one, which the
        trend and the change show at a glance. Completeness moved by a fraction of a point, as
        it does from night to night. The same scores are in
        [`get_dimension_scores(by="run")`](`pointblank.MultiValidate.get_dimension_scores`) and in
        `get_dataframe(shape="dimensions")`, for a chart or a dashboard of your own.

        See Also
        --------
        MultiValidate.get_dimension_scores : Get the scores of the dimensions, by run or table.
        Validate.get_scorecard : Get a scorecard of the dimensions of a single run.
        """
        if not self._runs:
            raise ValueError("There are no validations in the `MultiValidate` object.")

        if lang is not None:
            lang = _normalize_reporting_language(lang=lang)
        else:
            lang = self._runs[0]._normalized_lang()

        return _multi_scorecard(self._runs, title=title, lang=lang)

    def assert_passing(self) -> None:
        """
        Raise an `AssertionError` if any step of any run failed.

        This is [`Validate.assert_passing()`](`pointblank.Validate.assert_passing`) for all runs at
        once: if any run doesn't pass (see
        [`all_passed()`](`pointblank.MultiValidate.all_passed`)), an `AssertionError` lists the
        failing steps, grouped by run. Use it to fail a CI job or a test with one call after
        collecting the results.

        Returns
        -------
        None

        Raises
        ------
        AssertionError
            If a step of any run failed.

        Examples
        --------
        The second of these runs has a failing step:

        ```{python}
        import pointblank as pb
        import polars as pl

        multi = pb.MultiValidate(
            *[
                pb.Validate(data=pl.DataFrame({"a": a}), tbl_name=name)
                .col_vals_gt(columns="a", value=0)
                .interrogate()
                for a, name in (([1, 2], "orders"), ([3, -4], "customers"))
            ]
        )

        try:
            multi.assert_passing()
        except AssertionError as e:
            print(e)
        ```

        The message names each failing run, by its number and table name, with the steps that
        failed in it.
        """
        failures = []
        for k, validation in enumerate(self._runs, start=1):
            try:
                validation.assert_passing()
            except AssertionError as e:
                failures.append(_run_failure(k, validation, str(e)))

        if failures:
            raise AssertionError("The following assertions failed:\n" + "\n".join(failures))

    def assert_below_threshold(self, level: str = "warning", message: str | None = None) -> None:
        """
        Raise an `AssertionError` if any run reached a threshold level.

        This is [`Validate.assert_below_threshold()`](`pointblank.Validate.assert_below_threshold`)
        for all runs at once: if a step of any run reached the threshold level, an
        `AssertionError` lists those steps, grouped by run.

        Parameters
        ----------
        level
            The threshold level: `"warning"` (the default), `"error"`, or `"critical"`.
        message
            A message for the `AssertionError`. By default, the message lists the steps that
            reached the level.

        Returns
        -------
        None

        Raises
        ------
        AssertionError
            If a step of any run reached the threshold level.
        ValueError
            If `level=` isn't a threshold level.

        Examples
        --------
        The second of these runs reaches the warning level:

        ```{python}
        import pointblank as pb
        import polars as pl

        multi = pb.MultiValidate(
            *[
                pb.Validate(data=pl.DataFrame({"a": a}), tbl_name=name, thresholds=(1, 2))
                .col_vals_gt(columns="a", value=0)
                .interrogate()
                for a, name in (([1, 2], "orders"), ([3, -4], "customers"))
            ]
        )

        multi.assert_below_threshold(level="error")

        try:
            multi.assert_below_threshold(level="warning")
        except AssertionError as e:
            print(e)
        ```

        No run reached the error level, so the first assertion passes, and the second fails for
        the `customers` run.
        """
        level = _check_level(level)

        failures = []
        for k, validation in enumerate(self._runs, start=1):
            try:
                validation.assert_below_threshold(level=level)
            except AssertionError as e:
                failures.append(_run_failure(k, validation, str(e)))

        if failures:
            raise AssertionError(
                message
                if message
                else (
                    f"The following steps exceeded the {level} threshold level:\n"
                    + "\n".join(failures)
                )
            )


class MultiValidateReport:
    """
    The validation reports of the runs of a `MultiValidate` object, on one page.

    This is what [`MultiValidate.get_tabular_report()`](`pointblank.MultiValidate.get_tabular_report`)
    returns. It displays the page in a notebook or a Quarto document, and its methods give the
    page as HTML text or write it to a file.
    """

    def __init__(self, html: str, title: str, lang: str = "en"):
        self._html = html
        self._title = title
        # The language of the page (that of the title and the column labels)
        self._lang = lang

    def __repr__(self) -> str:
        return f"MultiValidateReport({self._title!r})"

    def _repr_html_(self) -> str:
        return self._html

    def as_raw_html(self, make_page: bool = False) -> str:
        """
        Get the HTML text of the reports.

        Parameters
        ----------
        make_page
            Whether to make a complete HTML page (with `<html>`, `<head>`, and `<body>`
            elements). By default, the HTML is a fragment that can be put in another page.

        Returns
        -------
        str
            The HTML text.
        """
        if not make_page:
            return self._html

        return (
            "<!DOCTYPE html>\n"
            f'<html lang="{self._lang}"{_dir_attr(self._lang)}>\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{html_module.escape(self._title)}</title>\n"
            '</head>\n<body style="margin: 24px 16px;">\n'
            f"{self._html}\n"
            "</body>\n</html>\n"
        )

    def write_html(self, path: str | Path) -> None:
        """
        Write the reports to an HTML file.

        The file is a complete HTML page, so it can be opened in a browser or shared as it is.

        Parameters
        ----------
        path
            The path of the file to write.

        Returns
        -------
        None
        """
        Path(path).write_text(self.as_raw_html(make_page=True), encoding="utf-8")


def _update_step_keys(validation: Validate) -> None:
    # A validation interrogated by an earlier version of Pointblank (e.g., read from a file) may
    # have no step keys, or keys computed in another way, so they're computed again: the keys of
    # all runs must be computed the same way to match the steps (and the same goes for the keys and
    # values of the measures, which earlier versions didn't record). A validation read from a
    # results file keeps the keys of the file, since its steps can't be computed again exactly
    if getattr(validation, "_results_only", False):
        return
    for step in validation.validation_info:
        if not _is_current_step_key(step.sha1):
            step.sha1 = _step_key(step)
        if not _is_current_measure_key(step.measure_key):
            step.measure_key = _measure_key(step)
        if step.measure is None:
            step.measure = _step_measure(step)


def _run_time(validation: Validate) -> datetime.datetime:
    # The end time of the interrogation, in UTC (older saved validations may have a naive time)
    time_end = validation.time_end
    if time_end is None:  # pragma: no cover
        return datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)  # pragma: no cover
    if time_end.tzinfo is None:
        return time_end.replace(tzinfo=datetime.timezone.utc)
    return time_end.astimezone(datetime.timezone.utc)


def _format_time(validation: Validate) -> str:
    return _run_time(validation).strftime("%Y-%m-%d %H:%M:%S UTC")


def _run_name(validation: Validate) -> str:
    # The table name and label of a run, as far as they're known
    return ", ".join(part for part in (validation.tbl_name, validation.label) if part)


def _run_status(validation: Validate) -> str:
    # The highest threshold level reached, else whether every step passed
    for level in _LEVELS:
        if validation.above_threshold(level=level):
            return level
    return "passed" if validation.all_passed() else "failed"


def _dir_attr(lang: str) -> str:
    return ' dir="rtl"' if lang in RTL_LANGUAGES else ""


def _check_level(level: str) -> str:
    level = level.lower()
    if level not in _LEVELS:
        raise ValueError(
            f"Invalid threshold level: {level}. Must be one of 'warning', 'error', or 'critical'."
        )
    return level


def _run_failure(k: int, validation: Validate, message: str) -> str:
    # A run's lines of an assertion message (without its first line), under the run's name
    name = _run_name(validation)
    lines = message.splitlines()[1:]
    return f"Run {k}{f' ({name})' if name else ''}:\n" + "\n".join(
        f"  {line}" if line.startswith("- ") else f"  - {line}" for line in lines
    )


def _status_label(status: str, lang: str) -> str:
    # A short name for a run's status (the threshold levels aren't translated in the reports)
    if status == "passed":
        return _get_report_text("report_col_pass", lang)
    if status == "failed":
        return _get_report_text("report_col_fail", lang)
    return status.upper()


def _caption_width(caption: str) -> int:
    # An estimate of the width (in pixels) of a column label, so that its column can fit it
    return 12 + sum(11 if unicodedata.east_asian_width(char) in "WF" else 7 for char in caption)


def _cells_html(cells: dict[str, str], widths: dict[str, int]) -> str:
    # The cells at the end of a summary line (or of the line of column labels); the health
    # scores are aligned at the start, so that their bars line up
    def align(key: str) -> str:
        if key == "health":
            return "text-align: start; padding-inline-start: 12px;"
        return "text-align: center;"

    return (
        '<div style="display: flex; align-items: center; margin-inline-start: auto;">'
        + "".join(
            f'<div style="flex: none; box-sizing: border-box; width: {widths[key]}px; '
            f'{align(key)}">{content}</div>'
            for key, content in cells.items()
        )
        + "</div>"
    )


def _step_counts(validation: Validate) -> tuple[int, int, int]:
    # The numbers of steps, steps that passed, and steps that failed (of those that count)
    steps = validation.validation_info
    counted = [step for step in steps if _step_counts_toward_passing(step)]
    n_pass = sum(1 for step in counted if step.all_passed)
    return len(steps), n_pass, len(counted) - n_pass


def _run_health_score(validation: Validate) -> float | None:
    # The health score of a run (`None` without any test units to score)
    steps = validation.validation_info
    if not _aggregate_dimension_units(steps):
        return None
    return _compute_health_score(steps, dimension_weights=_dimension_weights())


def _count_html(n: int, emphasize: bool = False) -> str:
    # Zeros are grayed out, so that the counts that matter stand out
    color = "#BBBBBB" if n == 0 else "#333333"
    weight = " font-weight: 600;" if emphasize and n > 0 else ""
    return f'<span style="{_VALUE_STYLE} font-size: 13px; color: {color};{weight}">{n}</span>'


def _health_html(score: float | None) -> str:
    # A health score with a small bar (an em dash without a score)
    if score is None:
        return '<span style="color: #BBBBBB;">&mdash;</span>'
    color = _health_score_color(score)
    return (
        '<span style="display: inline-flex; align-items: center; gap: 6px;">'
        '<span style="display: inline-block; width: 44px; height: 6px; border-radius: 3px; '
        'background-color: #E8E8E8; overflow: hidden;">'
        f'<span style="display: block; height: 100%; width: {min(score, 100):g}%; '
        f'background-color: {color};"></span></span>'
        f'<span style="{_VALUE_STYLE} color: {color}; font-weight: 600;">{score:g}%</span>'
        "</span>"
    )


def _level_html(status: str) -> str:
    # The highest threshold level reached, as a badge (nothing below the warning level)
    if status not in _LEVELS:
        return ""
    return (
        f'<span style="background-color: {SEVERITY_LEVEL_COLORS[status]}; color: white; '
        "font-weight: bold; padding: 2px 10px; font-size: 10px; border-radius: 2px; "
        f'letter-spacing: 0.5px;">{status.upper()}</span>'
    )


def _run_not_applicable(validation: Validate) -> bool:
    # Whether none of a run's steps apply to its table (each is an inactive step with a "Not
    # applicable" note, as in the validations of a `Standard`)
    steps = validation.validation_info
    return bool(steps) and all(step.notes and "not_applicable" in step.notes for step in steps)


def _not_applicable_html(lang: str) -> str:
    # A gray badge for a run that none of its steps apply to, with the localized words as its
    # tooltip
    words = NOTES_TEXT["step_not_applicable"]
    words = words.get(lang, words["en"])
    return (
        f'<span title="{html_module.escape(words)}" style="color: #777777; '
        "border: 1px solid #BBBBBB; font-weight: bold; padding: 1px 8px; font-size: 10px; "
        'border-radius: 2px; letter-spacing: 0.5px;">N/A</span>'
    )


def _estate_overview_html(
    runs: list[Validate], errors: dict[str, Exception], passed: bool, lang: str
) -> str:
    # The band at the top of the report of a standard's results: whether every table passed, the
    # numbers of tables that passed, failed, weren't applicable, and couldn't be read, the health
    # score of all of them, and a strip with a block for each table (linking to its section)
    def text(key: str) -> str:
        return html_module.escape(_get_report_text(key, lang))

    def tile(caption: str, n: int, color: str = "#333333") -> str:
        return (
            '<div style="flex: none;">'
            f'<div style="{_CAPTION_STYLE} margin-inline-end: 0;">{caption}</div>'
            '<div style="font-size: 22px; font-weight: 600; line-height: 1.3; '
            f'font-variant-numeric: tabular-nums; color: {color if n else "#BBBBBB"};">{n}</div>'
            "</div>"
        )

    not_applicable = [validation for validation in runs if _run_not_applicable(validation)]
    applicable = [validation for validation in runs if not _run_not_applicable(validation)]
    n_pass = sum(1 for validation in applicable if validation.all_passed())
    n_fail = len(applicable) - n_pass
    n_tables = len(runs) + len(errors)

    # The verdict, as a badge in the status color
    verdict = _get_report_text("report_col_pass" if passed else "report_col_fail", lang)
    verdict_color = _STATUS_COLORS["passed"] if passed else SEVERITY_LEVEL_COLORS["critical"]
    verdict_html = (
        '<div style="flex: none; align-self: center;">'
        f'<span style="background-color: {verdict_color}; color: white; font-weight: 700; '
        "font-size: 14px; letter-spacing: 1px; padding: 5px 14px; border-radius: 3px; "
        f'text-transform: uppercase;">{html_module.escape(verdict)}</span></div>'
    )

    tiles = [
        tile(text("report_col_tables"), n_tables),
        tile(text("report_col_pass"), n_pass, color=_STATUS_COLORS["passed"]),
        tile(text("report_col_fail"), n_fail, color=SEVERITY_LEVEL_COLORS["critical"]),
    ]
    if not_applicable:
        words = NOTES_TEXT["step_not_applicable"]
        tiles.append(tile(html_module.escape(words.get(lang, words["en"])), len(not_applicable)))
    if errors:
        tiles.append(
            tile(text("report_tables_unreadable"), len(errors), SEVERITY_LEVEL_COLORS["critical"])
        )

    # Without any test units to score, there's no health score to show
    steps = [step for validation in runs for step in validation.validation_info]
    if _aggregate_dimension_units(steps):
        score = _compute_health_score(steps, dimension_weights=_dimension_weights())
        score_html = f'<span style="color: {_health_score_color(score)};">{score:g}%</span>'
    else:
        score_html = '<span style="color: #AAAAAA;">&mdash;</span>'
    tiles.append(
        '<div style="flex: none;">'
        f'<div style="{_CAPTION_STYLE} margin-inline-end: 0;">{text("report_health_score")}</div>'
        '<div style="font-size: 22px; font-weight: 600; line-height: 1.3; '
        f'font-variant-numeric: tabular-nums;">{score_html}</div>'
        "</div>"
    )

    # A table that isn't applicable is gray, and one that couldn't be read is striped (and links
    # to the list of those tables)
    block_style = "flex: 1 1 0; min-width: 3px; max-width: 40px; height: 20px; border-radius: 3px; "
    blocks = []
    for k, validation in enumerate(runs, start=1):
        if _run_not_applicable(validation):
            label, color = "N/A", "#CCCCCC"
        else:
            status = _run_status(validation)
            label, color = _status_label(status, lang), _STATUS_COLORS[status]
        tooltip = f"{k}. {validation.tbl_name or ''} ({label})"
        blocks.append(
            f'<a href="#pb-mv-run-{k}-{_ID_KEY}" title="{html_module.escape(tooltip)}" '
            f'style="{block_style}background-color: {color};"></a>'
        )
    critical = SEVERITY_LEVEL_COLORS["critical"]
    for name in errors:
        tooltip = f"{name} ({_get_report_text('report_tables_unreadable', lang)})"
        blocks.append(
            f'<a href="#pb-mv-unreadable-{_ID_KEY}" title="{html_module.escape(tooltip)}" '
            f'style="{block_style}background: repeating-linear-gradient(45deg, {critical}, '
            f"{critical} 3px, #FFFFFF 3px, #FFFFFF 5px); border: 1px solid {critical}; "
            'box-sizing: border-box;"></a>'
        )

    span = ""
    if runs:
        times = sorted(_format_time(validation) for validation in runs)
        span = times[0] if times[0] == times[-1] else f"{times[0]} &ndash; {times[-1]}"

    strip = (
        '<div style="flex: 1 1 240px; min-width: 0;">'
        '<div style="margin-bottom: 4px;">'
        f'<span dir="ltr" style="{_VALUE_STYLE} color: #888888; font-size: 11px;">'
        f"{span}</span></div>"
        '<div class="pb-mv-strip" style="display: flex; gap: 2px;">'
        f"{''.join(blocks)}</div>"
        "</div>"
    )

    band = (
        f"<div{_dir_attr(lang)} "
        'style="display: flex; align-items: flex-end; flex-wrap: wrap; gap: 32px; '
        'padding: 8px 16px 18px 16px;">'
        f"{verdict_html}{''.join(tiles)}{strip}"
        "</div>"
    )
    if not errors:
        return band

    # The tables that couldn't be read have no section, so they're listed with their errors
    items = []
    for name, error in errors.items():
        message = f"{type(error).__name__}: {error}"
        if len(message) > 300:
            message = message[:297] + "..."
        items.append(
            '<div style="display: flex; gap: 12px; align-items: baseline; padding: 3px 0;">'
            f'<code style="flex: none; font-size: 13px;">{html_module.escape(name)}</code>'
            f'<span dir="ltr" style="{_VALUE_STYLE} color: #777777; font-size: 11px; '
            f'overflow-wrap: anywhere;">{html_module.escape(message)}</span>'
            "</div>"
        )
    unreadable = (
        f'<div id="pb-mv-unreadable-{_ID_KEY}"{_dir_attr(lang)} '
        f'style="margin: 0 0 12px 0; padding: 8px 16px; border-inline-start: 4px solid {critical}; '
        'background-color: #FFF6F4;">'
        f'<div style="{_CAPTION_STYLE} margin-bottom: 4px;">{text("report_tables_unreadable")}</div>'
        f"{''.join(items)}</div>"
    )
    return band + unreadable


def _table_html(validation: Validate) -> str:
    # The table type badge and the table name (just the name for a table type without a badge)
    tbl_name = html_module.escape(validation.tbl_name) if validation.tbl_name else None
    table_html = _create_table_type_html(
        tbl_type=validation._report_tbl_type(), tbl_name=tbl_name, font_size="10px"
    )
    if table_html:
        return table_html
    if tbl_name:
        return f'<span style="font-weight: 600; font-size: 13px;">{tbl_name}</span>'
    return ""


def _steps_by(
    runs: list[Validate], by: Literal["run", "tbl_name", "label"]
) -> dict[Any, list[Any]]:
    # The steps of the runs, by run number, table name, or label
    groups: dict[Any, list[Any]] = {}
    for k, validation in enumerate(runs, start=1):
        key = k if by == "run" else getattr(validation, by)
        groups.setdefault(key, []).extend(validation.validation_info)
    return groups


def _summary_groups(runs: list[Validate], by: Literal["tbl_name"] | None) -> list[list[int]]:
    # The runs of each row of the summary (by run index, in order): a run, or the runs of a table
    if by is None:
        return [[k] for k in range(len(runs))]
    groups: dict[str | None, list[int]] = {}
    for k, validation in enumerate(runs):
        groups.setdefault(validation.tbl_name, []).append(k)
    return list(groups.values())


def _summary_rows(runs: list[Validate], by: Literal["tbl_name"] | None) -> list[dict[str, Any]]:
    # The values of each row of the summary (a run, or the latest run of a table), in the order
    # of the runs; `group` has the indexes of the row's runs
    rows = []
    for group in _summary_groups(runs, by=by):
        k = group[-1]
        validation = runs[k]
        n_steps, n_pass, n_fail = _step_counts(validation)
        rows.append(
            {
                "run": k + 1,
                "latest_run": k + 1,
                "runs": len(group),
                "group": group,
                "tbl_name": validation.tbl_name,
                "label": validation.label,
                "time_end": _run_time(validation),
                "status": _run_status(validation),
                "steps": n_steps,
                "steps_passed": n_pass,
                "steps_failed": n_fail,
                "health_score": _run_health_score(validation),
            }
        )
    return rows


def _summary_subtitle_html(runs: list[Validate], statuses: list[str], lang: str) -> str:
    # The number of rows with each status (as small blocks in the status colors), and the times
    # of the first and last runs
    parts = []
    for status in _STATUS_ORDER:
        n = statuses.count(status)
        if n:
            parts.append(
                '<span style="display: inline-flex; align-items: center; gap: 4px; '
                'margin-inline-end: 14px; vertical-align: middle;">'
                '<span style="display: inline-block; width: 10px; height: 10px; '
                f'border-radius: 2px; background-color: {_STATUS_COLORS[status]};"></span>'
                f'<span style="{_VALUE_STYLE} font-size: 12px; font-weight: 600;">{n}</span>'
                f'<span style="{_CAPTION_STYLE} margin-inline-end: 0;">'
                f"{html_module.escape(_status_label(status, lang))}</span></span>"
            )

    times = sorted(_format_time(validation) for validation in runs)
    span = times[0] if times[0] == times[-1] else f"{times[0]} &ndash; {times[-1]}"
    parts.append(
        f'<span dir="ltr" style="font-family: {_MONO_FONT}; font-size: 11px; color: #888888; '
        f'vertical-align: middle; margin-inline-start: 6px;">{span}</span>'
    )

    return (
        f'<div{_dir_attr(lang)} style="padding-top: 8px; padding-bottom: 4px;">'
        f"{''.join(parts)}</div>"
    )


def _run_summary_html(
    validation: Validate, k: int, status: str, widths: dict[str, int], lang: str = "en"
) -> str:
    # The line that summarizes a run, at the top of its section of the report
    n_steps, n_pass, n_fail = _step_counts(validation)

    # The run number, table, and label (the label is cut short if there isn't room for it)
    start = [
        _CHEVRON,
        '<span style="flex: none; min-width: 1.6em; text-align: end; '
        "font-family: 'IBM Plex Mono', monospace; font-size: 12px; font-weight: 600; "
        f'color: #888888;">{k}</span>',
    ]

    table_html = _table_html(validation)
    if table_html:
        start.append(f'<span style="flex: none;">{table_html}</span>')

    if validation.label:
        start.append(
            '<span style="min-width: 0; overflow: hidden; text-overflow: ellipsis; '
            'white-space: nowrap; font-size: 14px; color: #333333;">'
            f"{html_module.escape(validation.label)}</span>"
        )

    cells = {
        "time": (
            f'<span dir="ltr" style="{_VALUE_STYLE} color: #777777; font-size: 11px;">'
            f"{_format_time(validation)}</span>"
        ),
        "steps": _count_html(n_steps),
        "pass": _count_html(n_pass),
        "fail": _count_html(n_fail, emphasize=True),
        "health": _health_html(_run_health_score(validation)),
        "level": _not_applicable_html(lang)
        if _run_not_applicable(validation)
        else _level_html(status),
    }

    return (
        '<div style="display: flex; align-items: center; gap: 10px; padding: 9px 12px;">'
        '<div style="display: flex; align-items: center; gap: 10px; min-width: 0;">'
        f"{''.join(start)}</div>"
        f"{_cells_html(cells, widths=widths)}"
        "</div>"
    )


def _results_run_id(validation: Validate) -> str | None:
    # The run ID of a run read from a results file (`None` for other runs)
    return (getattr(validation, "_results_file", None) or {}).get("run_id")


@dataclass
class _WideRow:
    # A row of the wide report: a step, and its position in each run that has it (by run index)
    tbl_name: str | None
    step_key: str | None
    steps: dict[int, int] = field(default_factory=dict)


def _wide_rows(runs: list[Validate], by_measure: bool = False) -> list[_WideRow]:
    # Match the steps of the runs by their keys (within each table), in the order they first
    # appear; a key that's in a run more than once (the same check made twice) is matched by its
    # order in the run, and a step without a key gets a row of its own. With `by_measure=True`,
    # the steps that measure a value are matched by their measure keys, so that the measures of a
    # step stay in one row when what they're checked against changes (e.g., from a fixed count to
    # an `anomaly()`)
    rows: list[_WideRow] = []
    found: dict[tuple[str | None, str, int], _WideRow] = {}

    for k, validation in enumerate(runs):
        seen: dict[str, int] = {}
        for j, step in enumerate(validation.validation_info):
            row = None
            key = step.sha1
            if by_measure and getattr(step, "measure_key", None) is not None:
                key = f"measure:{step.measure_key}"
            if key is not None:
                n = seen.get(key, 0)
                seen[key] = n + 1
                row = found.get((validation.tbl_name, key, n))
                if row is None:
                    row = found[(validation.tbl_name, key, n)] = _WideRow(
                        tbl_name=validation.tbl_name, step_key=step.sha1
                    )
                    rows.append(row)
            else:
                row = _WideRow(tbl_name=validation.tbl_name, step_key=None)
                rows.append(row)
            row.steps[k] = j

    return rows


def _step_status(step: Any) -> str:
    # The status of a step in a run, as in the single report; a step without results is
    # "inactive" (or "eval_error", if it couldn't be evaluated)
    if step.eval_error:
        return "eval_error"
    if not step.active or step.all_passed is None:
        return "inactive"
    if step.all_passed:
        return "passed"
    for level in _LEVELS:
        if getattr(step, level):
            return level
    return "failed"


def _row_results(row: _WideRow, runs: list[Validate]) -> list[tuple[str, float | None] | None]:
    # The status and fraction passed of a row's step in each run (`None` for a run without it)
    results: list[tuple[str, float | None] | None] = [None] * len(runs)
    for k, j in row.steps.items():
        step = runs[k].validation_info[j]
        status = _step_status(step)
        results[k] = (status, step.f_passed if status in _STATUS_COLORS else None)
    return results


def _last_change(
    results: list[tuple[str, float | None] | None],
) -> tuple[int, float, int, float] | None:
    # The last two results of a step: the run index and fraction passed of each
    values = [(k, r[1]) for k, r in enumerate(results) if r is not None and r[1] is not None]
    if len(values) < 2:
        return None
    (k_prev, f_prev), (k_last, f_last) = values[-2], values[-1]
    return k_prev, f_prev, k_last, f_last


class _Measure(NamedTuple):
    # A step's measure in a run, with what it was checked against: the normal range of an
    # `anomaly()` (`lower` and `upper`), or the value of a `baseline()`
    status: str
    value: float | None
    lower: float | None = None
    upper: float | None = None
    baseline: float | None = None


def _is_measure_row(row: _WideRow, runs: list[Validate]) -> bool:
    # Whether a row's step measures a value of the table (as `row_count_match()` does)
    latest = max(row.steps)
    return _measure_name(runs[latest].validation_info[row.steps[latest]].assertion_type) is not None


def _row_measures(row: _WideRow, runs: list[Validate]) -> list[_Measure | None]:
    # The status and measure of a row's step in each run (`None` for a run without it)
    results: list[_Measure | None] = [None] * len(runs)
    for k, j in row.steps.items():
        step = runs[k].validation_info[j]
        status = _step_status(step)
        value = step.measure if status in _STATUS_COLORS else None
        base, lower, upper = _step_baseline(step)
        if isinstance(step.baseline, dict) and "method" in step.baseline:
            # The center of the range isn't shown, only the range
            base = None
        results[k] = _Measure(status, value, lower, upper, base)
    return results


_MEASURE_COLS = ("measure", "baseline", "baseline_lower", "baseline_upper")


def _step_measures(step: _ValidationInfo) -> tuple[float | None, ...]:
    # The values of the measure columns of the long table for a step
    return (step.measure, *_step_baseline(step))


def _step_baseline(step: _ValidationInfo) -> tuple[float | None, float | None, float | None]:
    # What a step's measure was checked against: the value of its `baseline()` (or the center of
    # its `anomaly()` range), and the ends of the `anomaly()` range (`None` without them)
    baseline = step.baseline
    if not isinstance(baseline, dict) or baseline.get("value") is None:
        return None, None, None
    value = baseline["value"]
    if "method" in baseline:
        return value, baseline.get("lower"), baseline.get("upper")
    if step.assertion_type in ("row_count_match", "col_count_match"):
        # The count is checked as a whole number
        value = int(round(value))
    return value, None, None


def _number_text(value: float, short: bool, max_decimals: int | None = None) -> str:
    # A number in Python's format (e.g., `1,832.09`), with about four significant digits and at
    # least two decimals (as for the value of a baseline in the single report), or with
    # `short=True`, with at most about four significant digits (and large numbers made compact,
    # e.g., `1.83M`); `max_decimals=` limits the decimals of a short number (but a small number
    # keeps its first significant digit)
    value = float(value)
    if not math.isfinite(value):
        return str(value)
    # A number too small for the decimals (or, short, too large for the units) is written in
    # scientific notation (e.g., `1.5e-9` rather than `0`)
    if value != 0 and (abs(value) < 1e-6 or (short and abs(value) >= 1e15)):
        return _scientific_text(value)
    # (the value as rounded, so that 99999.5 is `100K` rather than `100,000`)
    if short and round(abs(value)) >= 1e5:
        exp = min(4, int(math.log10(abs(value)) // 3))
        for _ in range(2):
            scaled = value / 10 ** (3 * exp)
            text = f"{scaled:.{max(0, 2 - math.floor(math.log10(abs(scaled))))}f}"
            if abs(float(text)) < 1000:
                break
            # A number that rounds up to 1,000 of its unit gets the next unit (and one that
            # rounds up to 1,000T is too large for the units)
            if exp == 4:
                return _scientific_text(value)
            exp += 1
        return _drop_zeros(text) + "KMBT"[exp - 1]
    if value.is_integer() and abs(value) < 1e15:
        return f"{int(value):,}"
    magnitude = math.floor(math.log10(abs(value)))
    decimals = min(max(0, 3 - magnitude) if short else max(2, 3 - magnitude), 10)
    if short and max_decimals is not None:
        decimals = min(decimals, max(max_decimals, -magnitude))
    return _drop_zeros(f"{value:,.{decimals}f}")


def _drop_zeros(text: str) -> str:
    return text.rstrip("0").rstrip(".") if "." in text else text


def _scientific_text(value: float) -> str:
    # A number in scientific notation with about four significant digits (e.g., `1.5e-9`)
    mantissa, exponent = f"{value:.3e}".split("e")
    return f"{_drop_zeros(mantissa)}e{int(exponent)}"


def _measure_text(
    value: float, measure: str | None, marks: tuple[str, str], short: bool = False
) -> str:
    # A measure in the locale (e.g., `1,032`, or `2.44%` for a fraction of nulls), given the
    # locale's thousands separator and decimal mark
    suffix, max_decimals = "", None
    if measure == "pct_null":
        # A short percentage has at most two decimals (e.g., `0.1%` rather than `0.09785%`)
        value, suffix, max_decimals = value * 100, "%", 2
    sep, dec = marks
    text = _number_text(value, short=short, max_decimals=max_decimals)
    return text.replace(",", "\0").replace(".", dec).replace("\0", sep) + suffix


def _format_numbers(values: list[float], locale: str, df_lib: Any) -> list[str]:
    # Format numbers with two decimals in the locale, all in one table (rather than one for each)
    gt_tbl = GT(df_lib.DataFrame({"value": values})).fmt_number(
        columns="value", decimals=2, locale=locale
    )
    return _get_column_of_values(gt_tbl, column_name="value", context="html")


def _run_names(runs: list[Validate]) -> list[str]:
    # The table name and label of each run, but only those that differ between the runs (to tell
    # the runs' columns apart)
    attrs = [attr for attr in ("tbl_name", "label") if len({getattr(v, attr) for v in runs}) > 1]
    return [", ".join(str(getattr(v, attr)) for attr in attrs if getattr(v, attr)) for v in runs]


def _run_label_html(validation: Validate, k: int, name: str) -> str:
    # The label of a run's column: the run number, its name (if needed), and its end time
    time_end = _run_time(validation)
    full_name = _run_name(validation)
    tooltip = f"{k + 1}. {full_name}\n" if full_name else ""
    name_html = (
        '<div style="max-width: 68px; margin: 0 auto; overflow: hidden; '
        "text-overflow: ellipsis; white-space: nowrap; font-size: 11px; font-weight: 600; "
        f'color: #333333;">{html_module.escape(name)}</div>'
        if name
        else ""
    )
    return (
        f'<div title="{html_module.escape(tooltip + _format_time(validation))}" '
        'style="line-height: 1.3; font-weight: normal;">'
        f'<div style="font-size: 10px; font-weight: 600; color: #888888;">{k + 1}</div>'
        f"{name_html}"
        f'<div dir="ltr" style="font-family: {_MONO_FONT}; font-size: 10px; color: #666666; '
        'white-space: nowrap;">'
        f"{time_end:%Y-%m-%d}<br>{time_end:%H:%M:%S}</div>"
        "</div>"
    )


def _result_cell_html(status: str, text: str, tooltip: str) -> str:
    # A step's result in a run: the fraction passed, on a fill and with a bar in the status color
    # (the text of a passing step is lighter, so that the failures stand out)
    passed = status == "passed"
    return (
        f'<span title="{html_module.escape(tooltip)}" style="display: inline-block; '
        "box-sizing: border-box; min-width: 50px; padding: 3px 6px; border-radius: 3px; "
        f"border-inline-start: 4px solid {_STATUS_COLORS[status]}; "
        f"background-color: {_STATUS_FILLS[status]}; font-family: {_MONO_FONT}; "
        f"font-size: 11px; font-weight: {400 if passed else 600}; "
        f"color: {'#666666' if passed else '#222222'}; line-height: 1.4; "
        f'font-variant-numeric: tabular-nums;">{text}</span>'
    )


def _no_result_cell_html(eval_error: bool, tooltip: str) -> str:
    # A step without a result in a run: inactive, or not evaluated because of an error
    if eval_error:
        return (
            f'<span title="{html_module.escape(tooltip)}" style="display: inline-block; '
            "box-sizing: border-box; min-width: 50px; padding: 3px 6px; border-radius: 3px; "
            "border-inline-start: 4px solid #B22222; background-color: #FFC1C159; "
            f'font-family: {_MONO_FONT}; font-size: 11px; color: #B22222; line-height: 1.4;">'
            "&mdash;</span>"
        )
    return f'<span title="{html_module.escape(tooltip)}" style="color: #BBBBBB;">&mdash;</span>'


def _trend_svg(
    results: list[tuple[str, float | None] | None],
    first_shown: int,
    is_rtl: bool,
    measures: list[_Measure | None] | None = None,
    color: str | None = None,
    scale: tuple[float, float] | None = None,
) -> str:
    # A small chart of a step's fraction passed over the runs that have it, with a point in the
    # status color for each result (a run where the step has no result breaks the line); if some
    # runs were left out of the table, a dotted line separates them from those in it. With
    # `measures=`, it's a chart of the step's measure instead, scaled to the measure's values,
    # with the normal range of an `anomaly()` as a band and the value of a `baseline()` as a
    # dashed line. With `color=`, every point has that color, and with `scale=`, the chart goes
    # from its lower to its upper value (rather than from 0 to 1)
    runs_with_step = [k for k, result in enumerate(results) if result is not None]
    if not any(results[k][1] is not None for k in runs_with_step):  # type: ignore[index]
        return ""

    width, height, pad = 96, 30, 4
    m = len(runs_with_step)

    lo, hi = scale if scale is not None else (0.0, 1.0)
    if measures is not None:
        numbers = [
            number
            for k in runs_with_step
            for number in measures[k][1:]  # type: ignore[index]
            if number is not None
        ]
        lo, hi = min(numbers), max(numbers)
        if hi == lo:
            # A measure that didn't change is a line across the middle
            spread = abs(lo) * 0.1 or 1
            lo, hi = lo - spread, hi + spread

    def x(i: int) -> float:
        return pad + (width - 2 * pad) * (i / (m - 1) if m > 1 else 0.5)

    def y(f: float) -> float:
        return pad + (height - 2 * pad) * (hi - f) / (hi - lo)

    if measures is None:
        # A dashed line at the bottom and the top (where every test unit passed)
        parts = [
            f'<line x1="{pad}" y1="{y(f):.1f}" x2="{width - pad}" y2="{y(f):.1f}" '
            'stroke="#E6E6E6" stroke-width="1" stroke-dasharray="2 2"/>'
            for f in (lo, hi)
        ]
    else:
        parts = _baseline_trend_parts(
            [measures[k] for k in runs_with_step],  # type: ignore[misc]
            x=x,
            y=y,
        )

    n_hidden = sum(1 for k in runs_with_step if k < first_shown)
    if 0 < n_hidden < m:
        left = (x(n_hidden - 1) + x(n_hidden)) / 2
        parts.append(
            f'<line x1="{left:.1f}" y1="0" x2="{left:.1f}" y2="{height}" stroke="#C8C8C8" '
            'stroke-width="1" stroke-dasharray="1 2"/>'
        )

    lines: list[list[str]] = [[]]
    points = []
    for i, k in enumerate(runs_with_step):
        status, value = results[k]  # type: ignore[misc]
        if value is None:
            lines.append([])
            continue
        lines[-1].append(f"{x(i):.1f},{y(value):.1f}")
        points.append((x(i), y(value), status))

    for line in lines:
        if len(line) > 1:
            parts.append(
                f'<polyline points="{" ".join(line)}" fill="none" stroke="#B0B0B0" '
                'stroke-width="1.2" stroke-linejoin="round"/>'
            )

    radius = 2.4 if m <= 10 else 1.8 if m <= 25 else 1.3
    for cx, cy, status in points:
        fill = color or _STATUS_COLORS[status]
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius}" fill="{fill}" '
            f'stroke="{fill[:7]}" stroke-width="0.6"/>'
        )

    content = "".join(parts)
    if is_rtl:
        # Time goes from right to left, as the columns do
        content = f'<g transform="translate({width} 0) scale(-1 1)">{content}</g>'

    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'style="display: block; margin: 0 auto;" aria-hidden="true">{content}</svg>'
    )


def _baseline_trend_parts(
    measures: list[_Measure], x: Callable[[int], float], y: Callable[[float], float]
) -> list[str]:
    # The parts of the chart of a measure for what the measure was checked against in each run:
    # the normal ranges as a band, and the baselines as a dashed line (a run alone, without the
    # run before or after it, gets a short band or line of its own)
    parts = []
    bands: list[list[tuple[float, float, float]]] = [[]]
    lines: list[list[tuple[float, float]]] = [[]]
    for i, measure in enumerate(measures):
        if measure.lower is not None and measure.upper is not None:
            bands[-1].append((x(i), y(measure.upper), y(measure.lower)))
        else:
            bands.append([])
        if measure.baseline is not None:
            lines[-1].append((x(i), y(measure.baseline)))
        else:
            lines.append([])

    for band in bands:
        if len(band) == 1:
            cx, top, bottom = band[0]
            band = [(cx - 3, top, bottom), (cx + 3, top, bottom)]
        if band:
            points = [(px, top) for px, top, _ in band]
            points += [(px, bottom) for px, _, bottom in reversed(band)]
            parts.append(
                f'<polygon points="{" ".join(f"{px:.1f},{py:.1f}" for px, py in points)}" '
                f'fill="{SEVERITY_LEVEL_COLORS["green"]}" fill-opacity="0.18"/>'
            )

    for line in lines:
        if len(line) == 1:
            cx, cy = line[0]
            line = [(cx - 3, cy), (cx + 3, cy)]
        if line:
            parts.append(
                f'<polyline points="{" ".join(f"{px:.1f},{py:.1f}" for px, py in line)}" '
                'fill="none" stroke="#909090" stroke-width="1" stroke-dasharray="3 2"/>'
            )

    return parts


def _measure_change_html(
    change: tuple[int, float, int, float] | None,
    text: Callable[[float], str],
    short_text: Callable[[float], str],
) -> str:
    # The change in a measure between the last two results of a step, as an arrow and its size
    # (gray, since a measure going up or down isn't good or bad in itself), with the two results
    # and their runs in the tooltip
    if change is None:
        return ""

    k_prev, prev, k_last, last = change
    tooltip = f"{text(prev)} → {text(last)} ({k_prev + 1} → {k_last + 1})"

    if last == prev:
        symbol, size = '<span style="font-size: 13px;">=</span>', ""
    else:
        arrow = "&#9650;" if last > prev else "&#9660;"
        size = short_text(abs(last - prev))
        symbol = f'<span style="font-size: 9px;">{arrow}</span>'

    return (
        f'<span title="{html_module.escape(tooltip)}" style="font-family: {_MONO_FONT}; '
        f'font-size: 11px; font-weight: 600; color: #777777; white-space: nowrap;">'
        f"{symbol}{'&nbsp;' + size if size else ''}</span>"
    )


def _change_html(change: tuple[int, float, int, float] | None, formatted: dict[float, str]) -> str:
    # The change in the fraction passed between the last two results of a step, as an arrow and
    # its size (with the two results and their runs in the tooltip)
    if change is None:
        return ""

    k_prev, f_prev, k_last, f_last = change
    tooltip = f"{formatted[f_prev]} → {formatted[f_last]} ({k_prev + 1} → {k_last + 1})"

    size = abs(f_last - f_prev)
    if size == 0:
        symbol, color, text = '<span style="font-size: 13px;">=</span>', "#999999", ""
    else:
        arrow = "&#9650;" if f_last > f_prev else "&#9660;"
        symbol = f'<span style="font-size: 9px;">{arrow}</span>'
        color = SEVERITY_LEVEL_COLORS["green" if f_last > f_prev else "critical"]
        # A change too small to show with two decimals is shown as less than 0.01
        text = formatted[size] if size >= 0.005 else f"&lt;{formatted[0.01]}"

    return (
        f'<span title="{html_module.escape(tooltip)}" style="font-family: {_MONO_FONT}; '
        f'font-size: 11px; font-weight: 600; color: {color}; white-space: nowrap;">'
        f"{symbol}{'&nbsp;' + text if text else ''}</span>"
    )


def _wide_title_html(
    title: str | None, tbl_names: list[str | None], lang: str, default: str | None = None
) -> str:
    if title is None or title == ":none:":
        return ""
    if title == ":default:":
        if default is None:
            default = _get_report_text("pointblank_multi_validation_title_text", lang)
        return html_module.escape(default)
    if title == ":tbl_name:":
        if len(tbl_names) == 1 and tbl_names[0]:
            return f"<code>{html_module.escape(tbl_names[0])}</code>"
        return ""
    return commonmark.commonmark(title) or ""


def _wide_subtitle_html(runs: list[Validate], lang: str) -> str:
    # The table (if all the runs in the table are of the same one) and the times of the runs
    parts = []
    if len({validation.tbl_name for validation in runs}) == 1:
        tbl_name = runs[-1].tbl_name
        table_html = _create_table_type_html(
            tbl_type=runs[-1]._report_tbl_type(),
            tbl_name=html_module.escape(tbl_name) if tbl_name else None,
        )
        if table_html:
            parts.append(table_html)

    times = sorted(_format_time(validation) for validation in runs)
    span = times[0] if times[0] == times[-1] else f"{times[0]} &ndash; {times[-1]}"
    parts.append(
        f'<span dir="ltr" style="font-family: {_MONO_FONT}; font-size: 11px; color: #888888; '
        f'vertical-align: middle;">{span}</span>'
    )

    return (
        f'<div{_dir_attr(lang)} style="padding-top: 8px; padding-bottom: 4px;">'
        f"{''.join(parts)}</div>"
    )


def _multi_scorecard(runs: list[Validate], title: str | None, lang: str) -> GT:
    # The scorecard of the runs: a row for each dimension of a table, with the score of the
    # table's latest run, a trend of the score over the table's runs, and the change from the run
    # before (a group of rows for each table, if there are several)
    _check_any_df_lib(method_used="get_scorecard")
    df_lib = _select_df_lib(preference="polars")

    is_rtl = lang in RTL_LANGUAGES
    before, after = ("right", "left") if is_rtl else ("left", "right")
    health_label = _get_report_text("report_health_score", lang)

    groups = _summary_groups(runs, by="tbl_name")
    tbl_names = [runs[group[-1]].tbl_name for group in groups]
    title_html = _scorecard_title_html(title=title, tbl_names=tbl_names, lang=lang)

    data: dict[str, list[str]] = {
        "group": [],
        "dimension": [],
        "score": [],
        "trend": [],
        "change": [],
        "units": [],
    }
    for group in groups:
        steps = [runs[k].validation_info for k in group]
        units = [_aggregate_dimension_units(run_steps) for run_steps in steps]
        scores = [_compute_dimension_scores(run_steps) for run_steps in steps]
        found = list(dict.fromkeys(dimension for agg in units for dimension in agg))
        dimensions = [d for d in DIMENSION_NAMES if d in found]
        dimensions += [d for d in found if d not in DIMENSION_NAMES]

        latest = runs[group[-1]]
        health = _run_health_score(latest)
        group_label = latest.tbl_name or ""
        if health is not None:
            health_text = f"{health_label}: {health:g}%"
            group_label = f"{group_label} · {health_text}" if group_label else health_text
        if is_rtl:
            # The label is right-to-left text (even with a table name in it)
            group_label = f"\u2067{group_label}\u2069"

        for dimension in dimensions:
            color = DIMENSION_COLORS.get(dimension, DIMENSION_COLORS["unknown"])
            run_scores = [run_scores.get(dimension) for run_scores in scores]
            shown = [score for score in run_scores if score is not None]

            # The trend goes from 100% down to the lowest score rounded down to a multiple of 10%
            # (90% at the highest), so that a drop of a few points shows
            lo = min(0.9, math.floor(min(shown) / 10) / 10)
            results: list[tuple[str, float | None] | None] = [
                None if score is None else ("passed", score / 100) for score in run_scores
            ]

            data["group"].append(group_label)
            data["dimension"].append(_dimension_pill(dimension, lang))
            data["trend"].append(
                _trend_svg(results, first_shown=0, is_rtl=is_rtl, color=color, scale=(lo, 1.0))
            )

            last_score = run_scores[-1]
            if last_score is None:
                # The latest run has no steps in the dimension
                data["score"].append('<span style="color: #BBBBBB;">&mdash;</span>')
                data["change"].append("")
                data["units"].append('<span style="color: #BBBBBB;">&mdash;</span>')
                continue

            n_passed, n = units[-1][dimension]
            data["score"].append(_score_bar_html(last_score, color=color, lang=lang))
            data["units"].append(f"{n_passed} / {n}")

            earlier = [
                (k, score) for k, score in zip(group[:-1], run_scores[:-1]) if score is not None
            ]
            change = None
            if earlier:
                k_prev, prev = earlier[-1]
                change = (k_prev, prev, group[-1], last_score)
            data["change"].append(_score_change_html(change))

    if not data["dimension"]:
        # Without any steps that can be scored, the scorecard has a row that says so
        gt_tbl = (
            _light_mode(
                GT(
                    df_lib.DataFrame(
                        {"scorecard": [_get_report_text("no_validation_steps_text", lang)]}
                    ),
                    id="pb_scorecard",
                )
            )
            .opt_table_font(font=google_font(name="IBM Plex Sans"))
            .cols_label(cases={"scorecard": ""})
            .tab_style(style=style.text(color="#666666", weight="bold"), locations=loc.body())
        )
        if title_html:
            gt_tbl = gt_tbl.tab_header(title=html(title_html))
        if version("great_tables") >= "0.17.0":
            gt_tbl = gt_tbl.tab_options(quarto_disable_processing=True)
        return gt_tbl

    grouped = len(groups) > 1
    if not grouped:
        data.pop("group")

    column_order = [col for col in data if col != "group"]
    if is_rtl:
        column_order.reverse()

    labels = {
        "dimension": _get_report_text("report_col_dimension", lang),
        "score": _get_report_text("report_col_score", lang),
        "trend": _get_report_text("report_col_trend", lang),
        "change": _get_report_text("report_col_change", lang),
        "units": _get_report_text("report_col_units", lang),
    }
    widths = {
        "dimension": "130px",
        "score": "170px",
        "trend": "112px",
        "change": "80px",
        "units": "100px",
    }

    # The narrow columns grow to fit long translated labels
    for col in ("change", "units"):
        widths[col] = f"{max(int(widths[col][:-2]), _caption_width(labels[col]) + 14)}px"

    gt_tbl = (
        _fmt_raw_html(
            _light_mode(GT(df_lib.DataFrame(data), id="pb_scorecard")),
            columns=["dimension", "score", "trend", "change", "units"],
        )
        .opt_table_font(font=google_font(name="IBM Plex Sans"))
        .opt_align_table_header(align=before)
        .tab_style(style=style.css("height: 40px;"), locations=loc.body())
        .tab_style(style=style.text(weight="bold", color="#666666"), locations=loc.column_labels())
        .tab_style(
            style=style.text(size="24px", weight="bold", align=before, color="#444444"),
            locations=loc.title(),
        )
        .tab_style(style=style.text(align=before), locations=[loc.title(), loc.subtitle()])
        .tab_style(
            style=style.text(color="black", font=google_font(name="IBM Plex Mono"), size="12px"),
            locations=loc.body(columns="units"),
        )
        .tab_style(
            style=style.borders(sides=before, color="#D3D3D3", style="solid"),
            locations=loc.body(columns="trend"),
        )
        .cols_label(cases=labels)
        .cols_width(cases=widths)
        .cols_align(align=before, columns=["dimension", "score"])
        .cols_align(align="center", columns=["trend", "change"])
        .cols_align(align=after, columns="units")
        .cols_move_to_start(columns=column_order)
        .tab_options(table_font_size="90%")
    )

    if grouped:
        gt_tbl = gt_tbl.tab_stub(groupname_col="group").tab_style(
            style=style.text(weight="bold", color="#444444", size="12px", align=before),
            locations=loc.row_groups(),
        )

    gt_tbl = gt_tbl.tab_header(
        title=html(title_html),
        subtitle=html(
            _scorecard_subtitle_html(
                runs=runs, health=None if grouped else _run_health_score(runs[-1]), lang=lang
            )
        ),
    )

    # Quarto would otherwise restyle the table (Great Tables 0.17.0 and later can stop that)
    if version("great_tables") >= "0.17.0":
        gt_tbl = gt_tbl.tab_options(quarto_disable_processing=True)

    return gt_tbl


def _scorecard_title_html(title: str | None, tbl_names: list[str | None], lang: str) -> str:
    scorecard_title = html_module.escape(_get_report_text("report_dimension_scores", lang))
    tbl_name = tbl_names[0] if len(tbl_names) == 1 else None
    if title is None or title == ":none:":
        return ""
    if title == ":default:":
        if tbl_name:
            return f"{scorecard_title} &mdash; <code>{html_module.escape(tbl_name)}</code>"
        return scorecard_title
    if title == ":tbl_name:":
        return f"<code>{html_module.escape(tbl_name)}</code>" if tbl_name else scorecard_title
    return commonmark.commonmark(title) or ""


def _scorecard_subtitle_html(runs: list[Validate], health: float | None, lang: str) -> str:
    # The health score of the latest run (with the runs of a single table) and the times of the
    # first and last runs
    parts = []
    if health is not None:
        parts.append(
            '<span style="font-weight: 600; color: #444444; font-size: 13px; '
            'vertical-align: middle;">'
            f"{html_module.escape(_get_report_text('report_health_score', lang))}:</span> "
            f'<span style="font-weight: 700; font-size: 22px; vertical-align: middle; '
            f'margin-inline-end: 14px; color: {_health_score_color(health)};">{health:g}%</span>'
        )

    times = sorted(_format_time(validation) for validation in runs)
    span = times[0] if times[0] == times[-1] else f"{times[0]} &ndash; {times[-1]}"
    parts.append(
        f'<span dir="ltr" style="font-family: {_MONO_FONT}; font-size: 11px; color: #888888; '
        f'vertical-align: middle;">{span}</span>'
    )

    return (
        f'<div{_dir_attr(lang)} style="padding-top: 4px; padding-bottom: 4px;">'
        f"{''.join(parts)}</div>"
    )


def _score_bar_html(score: float, color: str, lang: str) -> str:
    # A dimension's score as a bar in the dimension's color and a percentage
    return (
        f'<div{_dir_attr(lang)} style="display: flex; align-items: center; gap: 8px;">'
        '<div style="background: #EEEEEE; border-radius: 4px; width: 100px; height: 12px; '
        'overflow: hidden; flex: none;">'
        f'<div style="background: {color}; width: {min(score, 100):g}%; height: 100%;"></div>'
        f'</div><span style="{_VALUE_STYLE} color: #444444; font-weight: 600;">{score:g}%</span>'
        "</div>"
    )


def _score_change_html(change: tuple[int, float, int, float] | None) -> str:
    # The change in a dimension's score between the last two runs that have the dimension, in
    # percentage points (with the two scores and their runs in the tooltip)
    if change is None:
        return ""

    k_prev, prev, k_last, last = change
    tooltip = f"{prev:g}% → {last:g}% ({k_prev + 1} → {k_last + 1})"

    size = round(abs(last - prev), 2)
    if size == 0:
        symbol, color, text = '<span style="font-size: 13px;">=</span>', "#999999", ""
    else:
        arrow = "&#9650;" if last > prev else "&#9660;"
        symbol = f'<span style="font-size: 9px;">{arrow}</span>'
        color = SEVERITY_LEVEL_COLORS["green" if last > prev else "critical"]
        text = f"{size:g}"

    return (
        f'<span title="{html_module.escape(tooltip)}" style="font-family: {_MONO_FONT}; '
        f'font-size: 11px; font-weight: 600; color: {color}; white-space: nowrap;">'
        f"{symbol}{'&nbsp;' + text if text else ''}</span>"
    )
