from __future__ import annotations

import datetime
import decimal
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any
from zoneinfo import ZoneInfo

from pointblank._constants import BLANK_PATTERN

__all__ = [
    "MissingSpec",
]


# Standard HL7/CDISC null flavors mapped to snake_case reason labels
_CDISC_NULL_FLAVORS: dict[str, str] = {
    "NI": "no_information",
    "NA": "not_applicable",
    "UNK": "unknown",
    "ASKU": "asked_but_unknown",
    "NAV": "temporarily_unavailable",
    "NASK": "not_asked",
    "OTH": "other",
    "PINF": "positive_infinity",
    "NINF": "negative_infinity",
    "MSK": "masked",
    "DER": "derived",
    "QS": "sufficient_quantity",
    "TRC": "trace",
    "NP": "not_present",
}


def _is_null_value(value: Any) -> bool:
    """Check whether a single value is a null (`None` or a float `NaN`), as validation treats it."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def _is_blank_value(value: Any) -> bool:
    """Check whether a single value is a blank string (empty, or only whitespace)."""
    return isinstance(value, str) and re.fullmatch(BLANK_PATTERN, value) is not None


def _slugify(label: Any) -> str:
    """Convert a human-readable label into a snake_case reason identifier."""
    # Letters, their marks (e.g., accents) and digits of any script are kept
    text = unicodedata.normalize("NFC", str(label)).lower()
    slug = "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text)
    return "_".join(slug.split()) or "missing"


@dataclass
class MissingSpec:
    """
    Specification for structured missing values in a column.

    Real-world data rarely encodes missingness as a single `null` value. Survey data distinguishes
    *refused* from *don't know* from *not applicable*; clinical data uses codes like `"NOT DONE"`;
    statistical packages use sentinel values such as `-99`, `".A"`, or `""`; and text read from CSV
    files, spreadsheets, and web forms often has a blank string where a value is missing. A
    `MissingSpec`
    captures these sentinel values, the *reason* each one represents, and how they should be
    handled during validation and analysis.

    This brings the idea of *structured missingness* (a missing value carries a reason for its
    absence) into Pointblank's runtime validation layer. Without a spec, a sentinel like `-99` is
    just a number: a range check on an `age` column fails it, and a null check passes it, so both
    checks give the wrong answer. Declaring the sentinels once and passing the spec to each check
    keeps the codes out of the value checks, while still letting you check the codes themselves.

    A spec can be used in these places:

    - the `missing=` parameter of the `col_vals_*()` methods (such as
      [`Validate.col_vals_between()`](`pointblank.Validate.col_vals_between`)), where values that
      the spec treats as missing pass the check, so only the real values are tested
    - [`Validate.col_pct_missing()`](`pointblank.Validate.col_pct_missing`), to limit how much of a
      column is missing, overall or for one reason or category
    - [`Validate.col_missing_coded()`](`pointblank.Validate.col_missing_coded`),
      [`Validate.col_missing_only_coded()`](`pointblank.Validate.col_missing_only_coded`), and
      [`Validate.col_missing_consistent()`](`pointblank.Validate.col_missing_consistent`), to check
      how the missing values are coded
    - [`missing_vals_tbl()`](`pointblank.missing_vals_tbl`), whose `missing=` mapping of column
      names to specs gives a breakdown of each column's missing values by reason
    - YAML configurations, through a top-level `missing_specs:` block or an inline `missing:`
      mapping on a step

    The factory methods build common specs: [`from_sas()`](`pointblank.MissingSpec.from_sas`) and
    [`from_spss()`](`pointblank.MissingSpec.from_spss`) for statistical packages,
    [`from_cdisc_null_flavors()`](`pointblank.MissingSpec.from_cdisc_null_flavors`) for clinical
    data, and [`from_variable_metadata()`](`pointblank.MissingSpec.from_variable_metadata`) for
    variables read with [`import_metadata()`](`pointblank.import_metadata`).

    Parameters
    ----------
    reasons
        A dictionary mapping sentinel values to reason labels. Keys are the actual values present
        in the data (e.g., `-99`, `"NA"`, `".A"`), and they must have the same type as the column:
        use `"-99"` rather than `-99` for a string column. Values are reason identifiers (e.g.,
        `"refused"`, `"not_asked"`). Several sentinel values can share a reason. The dictionary can
        be empty if `null_is_missing=True` or `blank_is_missing=True`.
    categories
        Optional grouping of reasons into categories (e.g., an `"item_nonresponse"` category that
        groups `"refused"` and `"dont_know"`). Useful for aggregate reporting and for checking
        missingness rates by category. Each value is a list of reason labels that appear in
        `reasons` (or `null_reason`, when `null_is_missing=True`, and `blank_reason`, when
        `blank_is_missing=True`); any other label raises a `ValueError`. Default is `None`.
    null_is_missing
        Whether actual null values (`None`, and `NaN` in floating-point columns) should also be
        treated as missing, with the reason given by `null_reason`. Default is `True`. With
        `False`, nulls are left to the method's usual null handling (such as `na_pass=` in the
        `col_vals_*()` methods).
    null_reason
        The reason label assigned to actual null values when `null_is_missing=True`. Default is
        `"unknown"`.
    blank_is_missing
        Whether blank strings (the empty string, or a string of only whitespace, as in
        [`Validate.col_vals_not_blank()`](`pointblank.Validate.col_vals_not_blank`)) should also be
        treated as missing, with the reason given by `blank_reason`. Default is `False`. Only
        string columns have blank values, so in any other column this has no effect (a spec can be
        shared by columns of different types). A blank string that's also a key of `reasons` gets
        the reason given there.
    blank_reason
        The reason label assigned to blank strings when `blank_is_missing=True`. Default is
        `"blank"`.
    description
        Optional human-readable description of the overall missingness pattern. Default is `None`.

    Returns
    -------
    MissingSpec
        A missing-value specification that can be passed to validation methods (via `missing=`)
        and to [`missing_vals_tbl()`](`pointblank.missing_vals_tbl`).

    Examples
    --------
    ```{python}
    #| echo: false
    #| output: false
    import pointblank as pb
    pb.config(report_incl_header=False, report_incl_footer_timings=False, preview_incl_header=False)
    ```
    Suppose a survey records the respondent's age, with three codes for an age that wasn't given:
    `-99` when the question wasn't asked, `-98` when the respondent refused, and `-97` when they
    didn't know. The last two are both *item nonresponse* (the question was asked but not
    answered), so we'll group them in a category:

    ```{python}
    import pointblank as pb
    import polars as pl

    age_missing = pb.MissingSpec(
        reasons={-99: "not_asked", -98: "refused", -97: "dont_know"},
        categories={"item_nonresponse": ["refused", "dont_know"]},
    )

    print(age_missing.sentinel_values())
    print(age_missing.reason_for(-98))
    print(age_missing.values_for_category("item_nonresponse"))
    ```

    The spec lists its sentinel values, gives the reason for any of them, and finds the values in a
    category. Here's some survey data that uses these codes, along with a null and an age of `150`
    that's a genuine error:

    ```{python}
    survey = pl.DataFrame({"age": [34, -98, 51, -99, None, 27, 150, -97, 45, 62]})

    pb.preview(survey)
    ```

    We'll check the ages with and without the spec, and then limit the item nonresponse to 10% of
    the rows:

    ```{python}
    validation = (
        pb.Validate(data=survey)
        .col_vals_between(columns="age", left=0, right=120)
        .col_vals_between(columns="age", left=0, right=120, missing=age_missing)
        .col_pct_missing(
            columns="age", missing=age_missing, category="item_nonresponse", max_pct=0.1
        )
        .interrogate()
    )

    validation
    ```

    Step 1 has 5 failing rows: the three codes and the null fail the range check along with the
    `150`, so the real error is lost among the codes. With `missing=age_missing`, step 2 lets the
    codes and the null pass and only the `150` fails. Step 3 looks at the codes instead of the
    ages: 2 of the 10 rows (`-98` and `-97`) are item nonresponse, which is 20% and over the 10%
    limit, so it fails. Together the steps separate bad values from values that are missing for a
    known reason, and check each on its own terms.

    See Also
    --------
    Validate.col_pct_missing : Limit the share of a column that is missing.
    Validate.col_missing_coded : Check that every missing value has a declared code.
    missing_vals_tbl : Show each column's missing values by reason.
    import_metadata : Read variable metadata, including missing-value codes, from a file.
    """

    reasons: dict[Any, str]
    categories: dict[str, list[str]] | None = None
    null_is_missing: bool = True
    null_reason: str = "unknown"
    blank_is_missing: bool = field(default=False, kw_only=True)
    blank_reason: str = field(default="blank", kw_only=True)
    description: str | None = field(default=None)

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        """Validate that the missing specification is internally consistent."""
        if not isinstance(self.reasons, dict):
            raise TypeError(
                f"reasons must be a dict mapping sentinel values to reason labels, "
                f"got {type(self.reasons).__name__}"
            )

        if len(self.reasons) == 0 and not self.null_is_missing and not self.blank_is_missing:
            raise ValueError(
                "A MissingSpec must define at least one sentinel value in `reasons`, "
                "or set `null_is_missing=True` or `blank_is_missing=True`."
            )

        for value, reason in self.reasons.items():
            if not isinstance(reason, str):
                raise TypeError(
                    f"Reason labels must be strings, got {type(reason).__name__} "
                    f"for sentinel value {value!r}."
                )

        if not isinstance(self.null_reason, str):
            raise TypeError(f"null_reason must be a string, got {type(self.null_reason).__name__}.")

        if not isinstance(self.blank_is_missing, bool):
            raise TypeError(
                f"blank_is_missing must be a boolean, got {type(self.blank_is_missing).__name__}."
            )
        if not isinstance(self.blank_reason, str):
            raise TypeError(
                f"blank_reason must be a string, got {type(self.blank_reason).__name__}."
            )

        if self.categories is not None:
            if not isinstance(self.categories, dict):
                raise TypeError(
                    f"categories must be a dict mapping category names to lists of reason "
                    f"labels, got {type(self.categories).__name__}."
                )

            known_reasons = set(self.reasons.values())
            if self.null_is_missing:
                known_reasons.add(self.null_reason)
            if self.blank_is_missing:
                known_reasons.add(self.blank_reason)

            for category, reason_list in self.categories.items():
                if not isinstance(reason_list, (list, tuple)):
                    raise TypeError(
                        f"Category '{category}' must map to a list of reason labels, "
                        f"got {type(reason_list).__name__}."
                    )
                unknown = [r for r in reason_list if r not in known_reasons]
                if unknown:
                    raise ValueError(
                        f"Category '{category}' references unknown reason label(s) {unknown}. "
                        f"Known reasons are {sorted(known_reasons)}."
                    )

    def sentinel_values(self) -> list:
        """Get all sentinel values that encode missingness.

        The sentinel values are the keys of `reasons`, in the order they were given. This is the
        list to use when you need the codes themselves, for example to filter them out of a table
        before computing a summary statistic.

        Returns
        -------
        list
            The keys of `reasons` (the actual values in the data that represent missingness).
            Note that this does *not* include `None` even when `null_is_missing=True` (nor blank
            strings when `blank_is_missing=True`); use
            [`is_missing()`](`pointblank.MissingSpec.is_missing`) to test individual values.

        Examples
        --------
        ```{python}
        import pointblank as pb

        spec = pb.MissingSpec(reasons={-99: "not_asked", -98: "refused", -97: "refused"})

        spec.sentinel_values()
        ```

        All three codes are listed, including the two that share the `"refused"` reason. Nulls
        aren't listed even though the spec treats them as missing (`null_is_missing=True` is the
        default), because they aren't values that appear in `reasons`.
        """
        return list(self.reasons.keys())

    def reason_for(self, value: Any) -> str | None:
        """Get the reason label for a specific value.

        Parameters
        ----------
        value
            A value from the data.

        Returns
        -------
        str | None
            The reason label if `value` is a declared sentinel value, `null_reason` if `value`
            is null (`None` or a float `NaN`) and `null_is_missing=True`, `blank_reason` if `value`
            is a blank string and `blank_is_missing=True`, or `None` if the value is not considered
            missing.

        Examples
        --------
        ```{python}
        import pointblank as pb

        spec = pb.MissingSpec(reasons={-99: "not_asked", -98: "refused"})

        print(spec.reason_for(-98))
        print(spec.reason_for(None))
        print(spec.reason_for(42))
        ```

        The sentinel `-98` gives its declared reason, and a null gets the spec's `null_reason`
        (`"unknown"` by default). An ordinary value like `42` isn't missing, so its reason is
        `None`.
        """
        if _is_null_value(value):
            return self.null_reason if self.null_is_missing else None
        if value in self.reasons:
            return self.reasons[value]
        if self.blank_is_missing and _is_blank_value(value):
            return self.blank_reason
        return None

    def is_missing(self, value: Any) -> bool:
        """Check whether a value should be considered missing under this spec.

        This applies the same rule that validation methods use with `missing=`: a value is missing
        if it's one of the declared sentinel values, if it's null and the spec treats nulls as
        missing, or if it's a blank string and the spec treats blanks as missing.

        Parameters
        ----------
        value
            A value from the data.

        Returns
        -------
        bool
            `True` if `value` is a declared sentinel value, if `value` is null (`None` or a float
            `NaN`) and `null_is_missing=True`, or if `value` is a blank string and
            `blank_is_missing=True`.

        Examples
        --------
        ```{python}
        import pointblank as pb

        spec = pb.MissingSpec(reasons={-99: "not_asked"}, null_is_missing=False)

        print(spec.is_missing(-99))
        print(spec.is_missing(None))
        print(spec.is_missing(42))
        ```

        Only the sentinel `-99` counts as missing here. With `null_is_missing=False` a null
        doesn't count either, so in a `col_vals_*()` method it would be handled by `na_pass=`
        instead.
        """
        if _is_null_value(value):
            return self.null_is_missing
        if value in self.reasons:
            return True
        return self.blank_is_missing and _is_blank_value(value)

    def values_for_reason(self, reason: str) -> list:
        """Get all sentinel values that correspond to a given reason.

        Parameters
        ----------
        reason
            A reason label.

        Returns
        -------
        list
            All sentinel values mapped to `reason`, or an empty list if no sentinel value has that
            reason. Nulls and blank strings are never included, even when `reason` is the spec's
            `null_reason` or `blank_reason`.

        Examples
        --------
        ```{python}
        import pointblank as pb

        spec = pb.MissingSpec(
            reasons={".": "system_missing", "._": "system_missing", ".R": "refused"}
        )

        spec.values_for_reason("system_missing")
        ```

        Both SAS-style codes for system missing values are returned. This is the reverse of
        [`reason_for()`](`pointblank.MissingSpec.reason_for`), which goes from a value to its
        reason.
        """
        return [v for v, r in self.reasons.items() if r == reason]

    def values_for_category(self, category: str) -> list:
        """Get all sentinel values whose reason falls in a given category.

        Parameters
        ----------
        category
            A category name defined in `categories`.

        Returns
        -------
        list
            All sentinel values whose reason label is in the given category. Returns an empty
            list if `categories` is `None` or the category is undefined.

        Examples
        --------
        ```{python}
        import pointblank as pb

        spec = pb.MissingSpec(
            reasons={-99: "not_asked", -98: "refused", -97: "dont_know"},
            categories={"item_nonresponse": ["refused", "dont_know"]},
        )

        print(spec.values_for_category("item_nonresponse"))
        print(spec.values_for_category("design"))
        ```

        The `"item_nonresponse"` category covers the `"refused"` and `"dont_know"` reasons, so its
        values are `-98` and `-97`. The `"design"` category isn't defined, and the result is an
        empty list rather than an error, so check the category name if you get no values back.
        """
        if self.categories is None:
            return []
        reasons_in_cat = self.categories.get(category, [])
        return [v for v, r in self.reasons.items() if r in reasons_in_cat]

    def reasons_list(self) -> list[str]:
        """Get the distinct reason labels defined by this spec.

        Returns
        -------
        list[str]
            The distinct reason labels (in first-seen order), including `null_reason` when
            `null_is_missing=True` and `blank_reason` when `blank_is_missing=True`.

        Examples
        --------
        ```{python}
        import pointblank as pb

        spec = pb.MissingSpec(reasons={-99: "not_asked", -98: "refused", -97: "refused"})

        spec.reasons_list()
        ```

        The `"refused"` reason appears once even though two codes use it, and `"unknown"` comes last
        because it's the `null_reason` for nulls. These are the reason labels that
        `col_pct_missing(reason=)` accepts and that `categories` can refer to.
        """
        seen: dict[str, None] = {}
        for r in self.reasons.values():
            seen.setdefault(r, None)
        if self.null_is_missing:
            seen.setdefault(self.null_reason, None)
        if self.blank_is_missing:
            seen.setdefault(self.blank_reason, None)
        return list(seen.keys())

    # ------------------------------------------------------------------
    # Factory methods (pre-built specs and metadata-import integration)
    # ------------------------------------------------------------------

    @classmethod
    def from_cdisc_null_flavors(
        cls,
        null_is_missing: bool = True,
        null_reason: str = "no_information",
        description: str | None = "CDISC/HL7 null flavors",
    ) -> "MissingSpec":
        """Create a `MissingSpec` for the standard HL7/CDISC *null flavors*.

        Clinical data uses standardized null flavor codes to record *why* a value is absent (e.g.,
        `"NASK"` for "not asked", `"UNK"` for "unknown"). This returns a ready-to-use spec that maps
        the 14 standard codes to snake_case reason labels (`"NI"` to `"no_information"`, `"NA"` to
        `"not_applicable"`, `"ASKU"` to `"asked_but_unknown"`, and so on). It also defines three
        categories:

        - `"unknown"`: `no_information`, `unknown`, `asked_but_unknown`, and
          `temporarily_unavailable`
        - `"not_applicable"`: `not_applicable`, `not_asked`, and `not_present`
        - `"boundary"`: `positive_infinity` and `negative_infinity`

        The codes `"OTH"`, `"MSK"`, `"DER"`, `"QS"`, and `"TRC"` aren't in any category. The codes
        are strings, so the spec is meant for character columns. Note that `"NA"` is one of them:
        in a column where `"NA"` is a real value, use a spec of your own instead.

        Parameters
        ----------
        null_is_missing
            Whether actual null values should also be treated as missing. Default is `True`.
        null_reason
            The reason label for actual null values. Default is `"no_information"`, which places
            nulls in the `"unknown"` category.
        description
            Optional description. Default identifies the spec as CDISC/HL7 null flavors.

        Returns
        -------
        MissingSpec
            A spec with the standard null flavor codes.

        Examples
        --------
        ```{python}
        import pointblank as pb

        cdisc_missing = pb.MissingSpec.from_cdisc_null_flavors()

        print(cdisc_missing.reason_for("NASK"))
        print(cdisc_missing.values_for_category("not_applicable"))
        print(cdisc_missing.reason_for(None))
        ```

        `"NASK"` maps to `"not_asked"`, and the `"not_applicable"` category covers the three codes
        for a value that doesn't apply. A null gets the `"no_information"` reason, the same as the
        `"NI"` code. Pass the spec to a check with `missing=` so that these codes aren't tested as
        if they were real values.

        See Also
        --------
        MissingSpec.from_cdisc : A shorter name for this method.
        """
        reasons = dict(_CDISC_NULL_FLAVORS)
        categories = {
            "unknown": [
                "no_information",
                "unknown",
                "asked_but_unknown",
                "temporarily_unavailable",
            ],
            "not_applicable": ["not_applicable", "not_asked", "not_present"],
            "boundary": ["positive_infinity", "negative_infinity"],
        }
        return cls(
            reasons=reasons,
            categories=categories,
            null_is_missing=null_is_missing,
            null_reason=null_reason,
            description=description,
        )

    # Convenient short alias
    @classmethod
    def from_cdisc(cls, **kwargs: Any) -> "MissingSpec":
        """Create a `MissingSpec` for the standard HL7/CDISC null flavors (short alias).

        This is a shorter name for
        [`from_cdisc_null_flavors()`](`pointblank.MissingSpec.from_cdisc_null_flavors`), and it
        takes the same keyword arguments (`null_is_missing=`, `null_reason=`, and
        `description=`).

        Parameters
        ----------
        **kwargs
            Keyword arguments passed on to `from_cdisc_null_flavors()`.

        Returns
        -------
        MissingSpec
            A spec with the standard null flavor codes.

        Examples
        --------
        ```{python}
        import pointblank as pb

        cdisc_missing = pb.MissingSpec.from_cdisc(null_reason="unknown")

        cdisc_missing.reason_for(None)
        ```

        Here nulls get the `"unknown"` reason rather than the default `"no_information"`, which
        still places them in the `"unknown"` category.
        """
        return cls.from_cdisc_null_flavors(**kwargs)

    @classmethod
    def from_sas(
        cls,
        reasons: dict[str, str] | None = None,
        include_underscore: bool = True,
        null_is_missing: bool = True,
        null_reason: str = "system_missing",
        description: str | None = "SAS special missing values",
    ) -> "MissingSpec":
        """Create a `MissingSpec` for SAS special missing values.

        SAS encodes missingness with `"."` (system missing), `"._"`, and `".A"` through `".Z"` (27
        user-defined missing codes). This returns a spec covering all of them: `"."` and `"._"` get
        the reason `"system_missing"`, and each letter code gets a placeholder reason such as
        `"user_missing_a"`. Give the codes your study actually uses a meaningful reason with
        `reasons=`. The codes are strings, so the spec matches columns that hold them as text.

        Parameters
        ----------
        reasons
            Optional mapping of specific SAS missing codes to custom reason labels (e.g.,
            `{".A": "not_applicable", ".B": "below_detection"}`). These override the defaults.
        include_underscore
            Whether to include the `"._"` special missing code. Default is `True`.
        null_is_missing
            Whether actual null values should also be treated as missing. Default is `True`.
        null_reason
            The reason label for actual null values. Default is `"system_missing"`.
        description
            Optional description. Default identifies the spec as SAS special missing values.

        Returns
        -------
        MissingSpec
            A spec covering the SAS special missing values.

        Examples
        --------
        ```{python}
        import pointblank as pb

        sas_missing = pb.MissingSpec.from_sas(
            reasons={".A": "not_applicable", ".B": "below_detection"}
        )

        print(len(sas_missing.sentinel_values()))
        print(sas_missing.reason_for(".A"))
        print(sas_missing.reason_for(".C"))
        print(sas_missing.values_for_reason("system_missing"))
        ```

        The spec has 28 codes: `"."`, `"._"`, and the 26 letters. `".A"` has the reason given in
        `reasons=`, while `".C"` keeps its placeholder. Nulls also get the `"system_missing"`
        reason, but they aren't listed by `values_for_reason()` because they aren't sentinel values.
        """
        built: dict[Any, str] = {".": "system_missing"}
        if include_underscore:
            built["._"] = "system_missing"
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            built[f".{letter}"] = f"user_missing_{letter.lower()}"
        if reasons:
            for code, label in reasons.items():
                built[code] = label
        return cls(
            reasons=built,
            null_is_missing=null_is_missing,
            null_reason=null_reason,
            description=description,
        )

    @classmethod
    def from_spss(
        cls,
        missing_values: list,
        labels: dict[Any, str] | None = None,
        null_is_missing: bool = True,
        null_reason: str = "unknown",
        description: str | None = "SPSS user-defined missing values",
    ) -> "MissingSpec":
        """Create a `MissingSpec` from SPSS-style user-defined missing values.

        SPSS supports up to 3 user-defined missing values per variable (plus a range). Pass the
        missing values (and optionally their value labels) to build a spec. Reason labels are
        derived from the labels when available, otherwise a `"missing_<value>"` placeholder is used.
        A range of missing values can't be given, so list the values in the range that occur in the
        data.

        Parameters
        ----------
        missing_values
            The sentinel values that SPSS marks as missing for the variable (e.g., `[-99, -98]`).
        labels
            Optional mapping of sentinel value to human-readable label (e.g., `{-99: "Refused"}`).
            Labels are slugified into reason identifiers (e.g., `"Not asked"` becomes
            `"not_asked"`).
        null_is_missing
            Whether actual null values should also be treated as missing. Default is `True`.
        null_reason
            The reason label for actual null values. Default is `"unknown"`.
        description
            Optional description. Default identifies the spec as SPSS user-defined missing values.

        Returns
        -------
        MissingSpec
            A spec built from the SPSS missing values.

        Examples
        --------
        ```{python}
        import pointblank as pb

        spss_missing = pb.MissingSpec.from_spss(
            missing_values=[-99, -98, 99],
            labels={-99: "Not asked", -98: "Refused"},
        )

        spss_missing.reasons
        ```

        The labels become the reasons `"not_asked"` and `"refused"`. The value `99` has no label, so
        its reason is the placeholder `"missing_99"`. To read the missing values and labels straight
        from an SPSS file, use [`import_metadata()`](`pointblank.import_metadata`) and
        [`from_variable_metadata()`](`pointblank.MissingSpec.from_variable_metadata`) instead.
        """
        labels = labels or {}
        reasons = {
            value: (_slugify(labels[value]) if value in labels else f"missing_{_slugify(value)}")
            for value in missing_values
        }
        return cls(
            reasons=reasons,
            null_is_missing=null_is_missing,
            null_reason=null_reason,
            description=description,
        )

    @classmethod
    def from_variable_metadata(
        cls,
        variable: Any,
        null_is_missing: bool = True,
        null_reason: str = "unknown",
    ) -> "MissingSpec | None":
        """Create a `MissingSpec` from an imported variable's metadata.

        This works with a [`VariableMetadata`](`pointblank.VariableMetadata`) object (as produced
        by [`import_metadata()`](`pointblank.import_metadata`) for SPSS, Stata, and SAS files). It
        reads the variable's `missing_values` and derives reason labels from `missing_value_labels`
        or `value_labels` when available. Values with neither get a `"missing_<value>"` placeholder.
        The `to_missing_spec()` method of `VariableMetadata` does the same thing.

        Parameters
        ----------
        variable
            A variable-metadata object exposing `missing_values` and (optionally)
            `missing_value_labels` / `value_labels` attributes.
        null_is_missing
            Whether actual null values should also be treated as missing. Default is `True`.
        null_reason
            The reason label for actual null values. Default is `"unknown"`.

        Returns
        -------
        MissingSpec | None
            A spec built from the variable's missing values, or `None` if the variable declares no
            missing values.

        Examples
        --------
        In practice the variable comes from an imported file, but we'll build one here to show
        how it's read:

        ```{python}
        import pointblank as pb

        q5 = pb.VariableMetadata(
            name="q5",
            missing_values=[-99, -98],
            value_labels={-99: "Not asked", -98: "Refused", 1: "Yes", 2: "No"},
        )

        spec = pb.MissingSpec.from_variable_metadata(q5)

        print(spec.reasons)
        print(spec.description)
        ```

        Only the declared missing values become sentinels, and their value labels become the
        reasons. The value labels for `1` and `2` are ignored because those are real answers. A
        variable that declares no missing values gives `None` rather than a spec, so check for that
        before passing the result to `missing=`.
        """
        missing_values = getattr(variable, "missing_values", None) or []
        if not missing_values:
            return None

        labels = getattr(variable, "missing_value_labels", None) or {}
        value_labels = getattr(variable, "value_labels", None) or {}

        reasons: dict[Any, str] = {}
        for value in missing_values:
            label = labels.get(value)
            if label is None:
                label = value_labels.get(value)
            reasons[value] = _slugify(label) if label else f"missing_{_slugify(value)}"

        return cls(
            reasons=reasons,
            null_is_missing=null_is_missing,
            null_reason=null_reason,
            description=f"Imported missing values for '{getattr(variable, 'name', 'variable')}'",
        )


def _blank_spec_for(
    spec: MissingSpec, reason: str | None = None, category: str | None = None
) -> MissingSpec | None:
    """
    The spec if its blank strings are missing for `reason` or `category` (or at all, with neither),
    otherwise `None`.
    """
    if not spec.blank_is_missing:
        return None
    if reason is not None and spec.blank_reason != reason:
        return None
    if category is not None and spec.blank_reason not in (spec.categories or {}).get(category, []):
        return None
    return spec


# The types of the sentinel values that can be written as Python code, other than strings, containers,
# and the pandas and NumPy values that `_sentinel_to_code()` handles
_CODE_TYPES = (
    type(None),
    bool,
    int,
    float,
    complex,
    bytes,
    decimal.Decimal,
    datetime.date,
    datetime.datetime,
    datetime.time,
    datetime.timedelta,
    range,
    type(Ellipsis),
)


def _sentinel_to_code(value: Any) -> tuple[str, set[str]]:
    """
    Get the code that makes a sentinel value of a `MissingSpec`, and the imports that it needs.

    A sentinel is compared with the column as it is, so its code has to make an equal value; a
    `ValueError` is raised for a value that has no such code. A pandas or NumPy date can hold
    nanoseconds, which `datetime` can't, so it's written as its type.
    """
    from pointblank.validate import _as_python_scalar, _code_value_imports, _render_code_value

    if isinstance(value, str):
        return str.__repr__(value), set()  # (also for a subclass, such as `np.str_`)
    if isinstance(value, tuple) or type(value) in (frozenset, slice):
        members = (value.start, value.stop, value.step) if isinstance(value, slice) else value
        items = [_sentinel_to_code(item) for item in members]
        code = ", ".join(item_code for item_code, _ in items)
        imports = set().union(*(item_imports for _, item_imports in items))
        if isinstance(value, slice):
            return f"slice({code})", imports
        if isinstance(value, frozenset):
            return f"frozenset({{{code}}})" if items else "frozenset()", imports
        return f"({code},)" if len(items) == 1 else f"({code})", imports

    library = type(value).__module__.split(".")[0]
    if library == "pandas":
        return _pandas_sentinel_to_code(value)
    if library == "numpy" and value.dtype.kind in "mM":
        # The `repr()` is `np.datetime64(...)`, or `numpy.datetime64(...)` before NumPy 2
        return f"np.{repr(value).partition('.')[2]}", {"import numpy as np"}

    value = _as_python_scalar(value)
    if type(value) not in _CODE_TYPES:
        raise _no_code_error(value)
    if isinstance(value, complex):
        # (the `repr()` of a complex number can have `inf` or `nan` in it)
        return f"complex({_render_code_value(value.real)}, {_render_code_value(value.imag)})", set()

    tz = getattr(value, "tzinfo", None)
    if isinstance(tz, ZoneInfo) and not tz.key:
        raise _no_code_error(value)
    if isinstance(value, datetime.time) and tz is not None:
        if isinstance(tz, ZoneInfo):
            code = repr(value.replace(tzinfo=None)).removesuffix(")")
            return (
                f'{code}, tzinfo=ZoneInfo("{tz.key}"))',
                {"import datetime", "from zoneinfo import ZoneInfo"},
            )
        if not isinstance(tz, datetime.timezone):
            raise _no_code_error(value)
    return _render_code_value(value, in_segments=True), _code_value_imports(value, in_segments=True)


def _pandas_sentinel_to_code(value: Any) -> tuple[str, set[str]]:
    """Get the code and the imports for a sentinel value that's a pandas object."""
    import pandas as pd

    imports = {"import pandas as pd"}
    if value is pd.NaT:
        return "pd.NaT", imports
    if value is pd.NA:
        return "pd.NA", imports
    if isinstance(value, pd.Timedelta):
        try:
            ns = value.as_unit("ns").value
        except ValueError:
            # The time is too long to be written in nanoseconds
            raise _no_code_error(value) from None
        # (pandas can't read the string of every negative time)
        return f'pd.Timedelta({ns}, unit="ns")', imports
    if not isinstance(value, pd.Timestamp):
        raise _no_code_error(value)

    # A timestamp with a time zone is written in UTC, since its local time can be ambiguous, and the
    # offset of a zone can differ between time zone libraries (e.g., for a date before 1900)
    tz = value.tzinfo
    naive = value if tz is None else value.tz_convert("UTC").tz_localize(None)
    if not datetime.MINYEAR <= naive.year <= datetime.MAXYEAR:
        raise _no_code_error(value)  # pandas can't read these years from a string
    if tz is None:
        return f'pd.Timestamp("{naive}")', imports
    # A zone with a name is written as its name, and any other zone as its UTC offset
    name = getattr(tz, "key", None) or getattr(tz, "zone", None)
    if name == "UTC" or tz is datetime.timezone.utc:
        return f'pd.Timestamp("{naive}", tz="UTC")', imports
    if name:
        tz_code = f'"{name}"'
    else:
        if not isinstance(tz, datetime.timezone):
            offset = value.utcoffset()
            assert offset is not None
            tz = datetime.timezone(offset)
        tz_code = repr(tz)
        imports.add("import datetime")
    return f'pd.Timestamp("{naive}", tz="UTC").tz_convert({tz_code})', imports


def _no_code_error(value: Any) -> ValueError:
    """Get the error for a sentinel value that can't be written as code."""
    return ValueError(f"The sentinel value {value!r} of a `MissingSpec` can't be written as code.")


def _missing_spec_imports(spec: MissingSpec) -> set[str]:
    """Get the imports needed by the code that `_missing_spec_to_code()` writes for a spec."""
    return set().union(*(_sentinel_to_code(value)[1] for value in spec.reasons))


def _missing_spec_to_code(spec: MissingSpec, for_step_key: bool = False) -> str:
    """
    Render a `MissingSpec` as a `pb.MissingSpec(...)` constructor call for code generation.

    With `for_step_key=True`, the reasons are written as their `repr()`, which may not run as code
    but keeps the keys of steps (see `_step_key()`) the same as in saved results.
    """
    if for_step_key:
        reasons = repr(spec.reasons)
    else:
        items = (
            f"{_sentinel_to_code(value)[0]}: {str.__repr__(reason)}"
            for value, reason in spec.reasons.items()
        )
        reasons = "{" + ", ".join(items) + "}"
    parts = [f"reasons={reasons}"]
    if spec.categories is not None:
        parts.append(f"categories={spec.categories!r}")
    if spec.null_is_missing is not True:
        parts.append(f"null_is_missing={spec.null_is_missing!r}")
    if spec.null_reason != "unknown":
        parts.append(f"null_reason={spec.null_reason!r}")
    if spec.blank_is_missing:
        parts.append("blank_is_missing=True")
    if spec.blank_reason != "blank":
        parts.append(f"blank_reason={spec.blank_reason!r}")
    if spec.description is not None:
        parts.append(f"description={spec.description!r}")
    return f"pb.MissingSpec({', '.join(parts)})"


def _missing_spec_to_yaml(spec: MissingSpec) -> dict[str, Any]:
    """Render a `MissingSpec` as the inline mapping that YAML configs accept for `missing:`."""
    # Sentinel keys keep their types (e.g., `-99` stays a number) so they match the data on reload
    result: dict[str, Any] = {"reasons": dict(spec.reasons)}
    if spec.categories is not None:
        result["categories"] = {k: list(v) for k, v in spec.categories.items()}
    if spec.null_is_missing is not True:
        result["null_is_missing"] = spec.null_is_missing
    if spec.null_reason != "unknown":
        result["null_reason"] = spec.null_reason
    if spec.blank_is_missing:
        result["blank_is_missing"] = True
    if spec.blank_reason != "blank":
        result["blank_reason"] = spec.blank_reason
    if spec.description is not None:
        result["description"] = spec.description
    return result
