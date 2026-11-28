"""
Collect many interrogated validations and report on them together.
"""

from __future__ import annotations

import copy
import datetime
import glob
import html as html_module
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import commonmark

from pointblank._constants import RTL_LANGUAGES, SEVERITY_LEVEL_COLORS
from pointblank._step_keys import _is_current_step_key, _step_key
from pointblank._utils_html import _create_table_type_html
from pointblank.pipeline import PipelineResult
from pointblank.validate import (
    Validate,
    _aggregate_dimension_units,
    _compute_health_score,
    _dimension_weights,
    _get_report_text,
    _health_score_color,
    _normalize_reporting_language,
    _step_counts_toward_passing,
    read_file,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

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
    every run's report on one page), whether the whole set is OK (with
    [`all_passed()`](`pointblank.MultiValidate.all_passed`),
    [`above_threshold()`](`pointblank.MultiValidate.above_threshold`), and
    [`get_health_score()`](`pointblank.MultiValidate.get_health_score`)), and what all the results
    are as a single DataFrame (with [`get_dataframe()`](`pointblank.MultiValidate.get_dataframe`)).

    This is useful when many validations run separately, such as the jobs of an ETL process that
    each validate their own table, or the same validation run on a schedule. Each job can save its
    interrogated validation with [`write_file()`](`pointblank.write_file`), and a later step can
    collect the files with [`from_files()`](`pointblank.MultiValidate.from_files`) to make one
    report. A `MultiValidate` object never interrogates anything itself, so it only needs the
    results (not the tables that were validated).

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

        self.order = order
        self._runs: list[Validate] = []
        self.add(*validations)

    @classmethod
    def from_files(
        cls,
        files: str | Path | list[str | Path] | tuple[str | Path, ...],
        order: Literal["time", "given"] = "time",
    ) -> MultiValidate:
        """
        Collect validations saved with `write_file()`.

        The `from_files()` method reads validations saved with
        [`write_file()`](`pointblank.write_file`) (with [`read_file()`](`pointblank.read_file`))
        and collects them in a `MultiValidate` object. This is how the results of jobs that ran
        separately, perhaps on other machines, can be put in one report. The validations don't need
        to have been saved with their tables (`keep_tbl=True`), since the reports and the roll-up
        methods only use the results.

        :::{.callout-warning}
        The files are Python pickles, and reading one can run code that's in it. Only read files
        that you trust, such as those written by your own jobs.
        :::

        Parameters
        ----------
        files
            The files to read. This can be a path to a file, a directory (all of its `.pkl` files
            are read), a glob pattern (e.g., `"results/*.pkl"`), or a list of paths to files. As
            in `read_file()`, a path without an extension gets `.pkl`.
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

        Examples
        --------
        ```{python}
        #| echo: false
        #| output: false
        import pointblank as pb
        pb.config(report_incl_footer_timings=False, preview_incl_header=False)
        ```

        Let's say that two jobs each validated a table and saved the interrogated validation to the
        `results` directory with `write_file()`.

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
            pb.write_file(validation, filename=tbl_name, path=results, quiet=True)
        ```

        A later step of the process collects the saved validations with a glob pattern (or just
        the directory) and checks the whole set:

        ```{python}
        multi = pb.MultiValidate.from_files(str(results / "*.pkl"))

        len(multi), multi.all_passed()
        ```

        Only `game_revenue` has 2,000 rows, so the set doesn't pass. Displaying `multi` (or its
        [`get_tabular_report()`](`pointblank.MultiValidate.get_tabular_report`)) would show why.
        """
        if isinstance(files, (list, tuple)):
            paths = [Path(file) for file in files]
        else:
            path = Path(files)
            if path.is_dir():
                paths = sorted(path.glob("*.pkl"))
            elif any(char in str(files) for char in "*?["):
                paths = [Path(file) for file in sorted(glob.glob(str(files)))]
            else:
                paths = [path]

            if not paths:
                raise FileNotFoundError(f"No validation files were found with {str(files)!r}.")

        return cls(*[read_file(path) for path in paths], order=order)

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
        """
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
                _update_step_keys(validation)
                self._runs.append(validation)

        if self.order == "time":
            # Python's sort is stable, so runs that ended at the same time keep the given order
            self._runs.sort(key=_run_time)

        return self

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

    def get_tabular_report(
        self,
        title: str | None = ":default:",
        lang: str | None = None,
        locale: str | None = None,
        expand: Literal["failing", "above_threshold", "all", "none"] = "failing",
        incl_header: bool | None = None,
        incl_footer: bool | None = None,
        incl_footer_timings: bool | None = None,
        incl_footer_notes: bool | None = None,
        incl_dimensions: bool | None = None,
    ) -> MultiValidateReport:
        """
        Get the validation reports of all runs, on one page.

        The `get_tabular_report()` method makes a page with the validation report of each run
        (from [`Validate.get_tabular_report()`](`pointblank.Validate.get_tabular_report`)), one
        after another under a shared title. Each report is in a section that can be opened or
        closed, so that a page with many runs stays easy to read.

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

        Parameters
        ----------
        title
            The title at the top of the page. The default, `":default:"`, gives a title in the
            language of the report ("Pointblank Validations" in English). Use `":none:"` (or
            `None`) for no title, `":tbl_name:"` to have no shared title but give each run's report
            the name of its table as its title, or any other text (which can have Markdown).
        lang
            The language of the reports, as a two-letter code (e.g., `"fr"`, or one of the codes
            accepted by `Validate(lang=)`). By default, each run's report is in the language set
            for its validation, and the shared title is in that of the first run.
        locale
            The locale for formatting the numbers in the reports. By default, it's that of each
            run's validation, or the value of `lang=` if that's given.
        expand
            Which sections start open: those of runs with any failing step (`"failing"`, the
            default), those of runs that reached a threshold level (`"above_threshold"`), `"all"`,
            or `"none"`.
        incl_header, incl_footer, incl_footer_timings, incl_footer_notes, incl_dimensions
            Options for each run's report, as in `Validate.get_tabular_report()`. By default, they
            come from the global configuration (see [`config()`](`pointblank.config`)). The
            summary line of each run has its health score either way.

        Returns
        -------
        MultiValidateReport
            An object that displays the reports in a notebook (or a Quarto document). Its
            `as_raw_html()` method gives the HTML text (with `make_page=True`, as a complete
            HTML page), and `write_html(path)` writes the page to a file.

        Raises
        ------
        ValueError
            If there are no runs, or if `expand=` or `lang=` isn't valid.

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
        """
        if not self._runs:
            raise ValueError("There are no validations in the `MultiValidate` object to report.")

        if expand not in ("failing", "above_threshold", "all", "none"):
            raise ValueError(
                '`expand=` must be one of "failing", "above_threshold", "all", or "none", '
                f"not {expand!r}."
            )

        if lang is not None:
            lang = _normalize_reporting_language(lang=lang)

        # The shared title is in the language of the report (or that of the first run)
        title_lang = lang if lang is not None else self._runs[0]._normalized_lang()
        if title is None or title in (":none:", ":tbl_name:"):
            title_html = ""
        elif title == ":default:":
            title_html = html_module.escape(
                _get_report_text("pointblank_multi_validation_title_text", title_lang)
            )
        else:
            title_html = commonmark.commonmark(title)

        page_title = (
            _get_report_text("pointblank_multi_validation_title_text", title_lang)
            if title is None or title.startswith(":")
            else title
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
            report_html = report.with_id(f"pb_tbl_{k}").as_raw_html()

            status = _run_status(validation)
            if expand == "failing":
                is_open = status != "passed"
            elif expand == "above_threshold":
                is_open = status in _LEVELS
            else:
                is_open = expand == "all"

            summary_html = _run_summary_html(
                validation=validation, k=k, status=status, widths=widths
            )
            sections.append(
                f'<details{" open" if is_open else ""} id="pb-mv-run-{k}"'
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

        html = (
            '<div class="pb-multi-validate" style="font-family: \'IBM Plex Sans\', '
            "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; "
            'color: #333333; max-width: 1200px; margin: 0 auto;">'
            f"<style>{_REPORT_CSS}</style>"
            f"{title_block}"
            f"{self._overview_html(lang=title_lang)}"
            f"{header_html}{''.join(sections)}</div>"
        )

        return MultiValidateReport(html=html, title=page_title)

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
                f'<a href="#pb-mv-run-{k}" title="{html_module.escape(tooltip)}" '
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

    def get_dataframe(self, tbl_type: Literal["polars", "pandas", "duckdb"] = "polars") -> Any:
        """
        Get the results of every step of every run as a DataFrame.

        The `get_dataframe()` method stacks the results of the runs (from
        [`Validate.get_dataframe_report()`](`pointblank.Validate.get_dataframe_report`)) in one
        table, with a row for each step of each run. The first columns say which run the row is
        from:

        - `run`: the run number (`1` is the first run, in the order of the `MultiValidate` object)
        - `tbl_name`: the name of the run's table (`tbl_name=` of `Validate`)
        - `label`: the label of the run's validation
        - `time_end`: when the run's interrogation ended (in UTC)
        - `step_key`: a key that identifies the step across runs

        The other columns are those of `get_dataframe_report()`, from `active` and `step_number`
        to `segmented`. This table is the place to start for a dashboard, a log of results, or an
        analysis of how the results change between runs.

        The step key is the same for steps that check the same thing in different runs, even if
        they have different step numbers (because steps were added or removed between the runs),
        so it's what to group by to follow a step over the runs. It's a hash of the step's method,
        columns, values, `na_pass=`, `pre=` function (by its source code), and segment. Other
        arguments, like the thresholds and the brief, don't change it, so they can be edited
        without breaking the history of the step. A step with a column selector or `segments=` is
        checked as a step for each column and segment, and each of those has its own key.

        Parameters
        ----------
        tbl_type
            The type of table to return: `"polars"` (the default), `"pandas"`, or `"duckdb"` (an
            Ibis table, as in `get_dataframe_report()`).

        Returns
        -------
        Any
            A table with a row for each step of each run.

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
        """
        if tbl_type not in ("polars", "pandas", "duckdb"):
            raise ValueError(
                f'`tbl_type=` must be "polars", "pandas", or "duckdb", not {tbl_type!r}.'
            )

        if not self._runs:
            raise ValueError("There are no validations in the `MultiValidate` object.")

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
        reports = [validation.get_dataframe_report(tbl_type=tbl_type) for validation in self._runs]

        if tbl_type == "polars":
            import polars as pl

            frames = []
            for info, keys, report in zip(run_info, step_keys, reports):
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
                    )
                )
            return pl.concat(frames, how="vertical")

        if tbl_type == "pandas":
            import pandas as pd

            frames = []
            for info, keys, report in zip(run_info, step_keys, reports):
                frame = report.copy()
                for position, (name, value) in enumerate(info.items()):
                    frame.insert(position, name, value)
                frame.insert(len(info), "step_key", frame["step_number"].map(keys))
                frames.append(frame)
            return pd.concat(frames, ignore_index=True)

        import ibis

        tables = []
        for info, keys, report in zip(run_info, step_keys, reports):
            cases = [(report.step_number == i, key) for i, key in keys.items() if key is not None]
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
                    **{name: report[name] for name in report.columns},
                )
            )
        # A union doesn't keep the order of the rows, so it's restored
        return ibis.union(*tables).order_by(["run", "step_number"])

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

        groups: dict[Any, list[Any]] = {}
        for k, validation in enumerate(self._runs, start=1):
            key = k if by == "run" else getattr(validation, by)
            groups.setdefault(key, []).extend(validation.validation_info)

        return {
            key: _compute_health_score(steps, dimension_weights=weights)
            for key, steps in groups.items()
            if _aggregate_dimension_units(steps)
        }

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

    def __init__(self, html: str, title: str):
        self._html = html
        self._title = title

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
            '<html>\n<head>\n<meta charset="utf-8">\n'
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
    # all runs must be computed the same way to match the steps
    for step in validation.validation_info:
        if not _is_current_step_key(step.sha1):
            step.sha1 = _step_key(step)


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


def _run_summary_html(validation: Validate, k: int, status: str, widths: dict[str, int]) -> str:
    # The line that summarizes a run, at the top of its section of the report
    steps = validation.validation_info
    counted = [step for step in steps if _step_counts_toward_passing(step)]
    n_pass = sum(1 for step in counted if step.all_passed)
    n_fail = len(counted) - n_pass

    # The run number, table, and label (the label is cut short if there isn't room for it)
    start = [
        _CHEVRON,
        '<span style="flex: none; min-width: 1.6em; text-align: end; '
        "font-family: 'IBM Plex Mono', monospace; font-size: 12px; font-weight: 600; "
        f'color: #888888;">{k}</span>',
    ]

    tbl_name = html_module.escape(validation.tbl_name) if validation.tbl_name else None
    table_html = _create_table_type_html(
        tbl_type=validation._report_tbl_type(), tbl_name=tbl_name, font_size="10px"
    )
    if table_html:
        start.append(f'<span style="flex: none;">{table_html}</span>')
    elif tbl_name:
        start.append(
            f'<span style="flex: none; font-weight: 600; font-size: 13px;">{tbl_name}</span>'
        )

    if validation.label:
        start.append(
            '<span style="min-width: 0; overflow: hidden; text-overflow: ellipsis; '
            'white-space: nowrap; font-size: 14px; color: #333333;">'
            f"{html_module.escape(validation.label)}</span>"
        )

    def count(n: int, emphasize: bool = False) -> str:
        # Zeros are grayed out, so that the counts that matter stand out
        color = "#BBBBBB" if n == 0 else "#333333"
        weight = " font-weight: 600;" if emphasize and n > 0 else ""
        return f'<span style="{_VALUE_STYLE} font-size: 13px; color: {color};{weight}">{n}</span>'

    if _aggregate_dimension_units(steps):
        score = _compute_health_score(steps, dimension_weights=_dimension_weights())
        color = _health_score_color(score)
        health_html = (
            '<span style="display: inline-flex; align-items: center; gap: 6px;">'
            '<span style="display: inline-block; width: 44px; height: 6px; border-radius: 3px; '
            'background-color: #E8E8E8; overflow: hidden;">'
            f'<span style="display: block; height: 100%; width: {min(score, 100):g}%; '
            f'background-color: {color};"></span></span>'
            f'<span style="{_VALUE_STYLE} color: {color}; font-weight: 600;">{score:g}%</span>'
            "</span>"
        )
    else:
        health_html = '<span style="color: #BBBBBB;">&mdash;</span>'

    level_html = ""
    if status in _LEVELS:
        level_html = (
            f'<span style="background-color: {SEVERITY_LEVEL_COLORS[status]}; color: white; '
            "font-weight: bold; padding: 2px 10px; font-size: 10px; border-radius: 2px; "
            f'letter-spacing: 0.5px;">{status.upper()}</span>'
        )

    cells = {
        "time": (
            f'<span dir="ltr" style="{_VALUE_STYLE} color: #777777; font-size: 11px;">'
            f"{_format_time(validation)}</span>"
        ),
        "steps": count(len(steps)),
        "pass": count(n_pass),
        "fail": count(n_fail, emphasize=True),
        "health": health_html,
        "level": level_html,
    }

    return (
        '<div style="display: flex; align-items: center; gap: 10px; padding: 9px 12px;">'
        '<div style="display: flex; align-items: center; gap: 10px; min-width: 0;">'
        f"{''.join(start)}</div>"
        f"{_cells_html(cells, widths=widths)}"
        "</div>"
    )
