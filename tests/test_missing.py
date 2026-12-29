import datetime
import sys
from decimal import Decimal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl
import pytest

import pointblank as pb
from pointblank.missing import MissingSpec, _missing_spec_to_code, _slugify


class TestMissingSpecConstruction:
    """Tests for MissingSpec construction and validation."""

    def test_minimal_spec(self):
        spec = MissingSpec(reasons={-99: "not_asked"})
        assert spec.reasons == {-99: "not_asked"}
        assert spec.categories is None
        assert spec.null_is_missing is True
        assert spec.null_reason == "unknown"
        assert spec.description is None

    def test_full_spec(self):
        spec = MissingSpec(
            reasons={-99: "not_asked", -98: "refused", -97: "dont_know"},
            categories={"item_nonresponse": ["refused", "dont_know"], "design": ["not_asked"]},
            null_is_missing=False,
            null_reason="system",
            description="Standard survey codes",
        )
        assert spec.null_is_missing is False
        assert spec.null_reason == "system"
        assert spec.description == "Standard survey codes"

    def test_exported_from_top_level(self):
        assert pb.MissingSpec is MissingSpec

    def test_reasons_must_be_dict(self):
        with pytest.raises(TypeError):
            MissingSpec(reasons=[-99, -98])  # type: ignore[arg-type]

    def test_empty_reasons_requires_null_is_missing(self):
        # OK: empty reasons but null_is_missing=True
        MissingSpec(reasons={}, null_is_missing=True)
        # Not OK: empty reasons and null_is_missing=False
        with pytest.raises(ValueError):
            MissingSpec(reasons={}, null_is_missing=False)

    def test_reason_labels_must_be_strings(self):
        with pytest.raises(TypeError):
            MissingSpec(reasons={-99: 1})  # type: ignore[dict-item]

    def test_category_must_reference_known_reasons(self):
        with pytest.raises(ValueError, match="unknown reason"):
            MissingSpec(
                reasons={-99: "not_asked"},
                categories={"bad": ["nonexistent"]},
            )

    def test_category_can_reference_null_reason(self):
        spec = MissingSpec(
            reasons={-99: "not_asked"},
            categories={"all_absent": ["not_asked", "unknown"]},
            null_is_missing=True,
        )
        assert spec.values_for_category("all_absent") == [-99]

    def test_categories_must_be_dict(self):
        with pytest.raises(TypeError):
            MissingSpec(reasons={-99: "not_asked"}, categories=["not_asked"])  # type: ignore[arg-type]


class TestMissingSpecMethods:
    @pytest.fixture
    def spec(self):
        return MissingSpec(
            reasons={-99: "not_asked", -98: "refused", -97: "dont_know", -96: "not_applicable"},
            categories={
                "item_nonresponse": ["refused", "dont_know"],
                "design": ["not_asked", "not_applicable"],
            },
        )

    def test_sentinel_values(self, spec):
        assert spec.sentinel_values() == [-99, -98, -97, -96]

    def test_reason_for(self, spec):
        assert spec.reason_for(-98) == "refused"
        assert spec.reason_for(5) is None

    def test_reason_for_null(self, spec):
        assert spec.reason_for(None) == "unknown"
        spec_no_null = MissingSpec(reasons={-99: "not_asked"}, null_is_missing=False)
        assert spec_no_null.reason_for(None) is None

    def test_is_missing(self, spec):
        assert spec.is_missing(-99) is True
        assert spec.is_missing(42) is False
        assert spec.is_missing(None) is True

    def test_is_missing_null_excluded(self):
        spec = MissingSpec(reasons={-99: "not_asked"}, null_is_missing=False)
        assert spec.is_missing(None) is False

    def test_values_for_reason(self, spec):
        assert spec.values_for_reason("refused") == [-98]
        assert spec.values_for_reason("nonexistent") == []

    def test_values_for_category(self, spec):
        assert spec.values_for_category("item_nonresponse") == [-98, -97]
        assert spec.values_for_category("design") == [-99, -96]
        assert spec.values_for_category("nonexistent") == []

    def test_values_for_category_no_categories(self):
        spec = MissingSpec(reasons={-99: "not_asked"})
        assert spec.values_for_category("anything") == []

    def test_reasons_list(self, spec):
        assert spec.reasons_list() == [
            "not_asked",
            "refused",
            "dont_know",
            "not_applicable",
            "unknown",
        ]

    def test_reasons_list_no_null(self):
        spec = MissingSpec(reasons={-99: "a", -98: "b"}, null_is_missing=False)
        assert spec.reasons_list() == ["a", "b"]


class TestMissingSpecValidationEdgeCases:
    def test_null_reason_must_be_string(self):
        with pytest.raises(TypeError, match="null_reason must be a string"):
            MissingSpec(reasons={-99: "not_asked"}, null_reason=99)  # type: ignore[arg-type]

    def test_category_value_must_be_list(self):
        with pytest.raises(TypeError, match="must map to a list"):
            MissingSpec(
                reasons={-99: "not_asked"},
                categories={"bad": "not_a_list"},  # type: ignore[dict-item]
            )


class TestMissingSpecFactoryMethods:
    def test_from_cdisc_null_flavors_defaults(self):
        spec = MissingSpec.from_cdisc_null_flavors()
        assert spec.null_is_missing is True
        assert spec.null_reason == "no_information"
        assert spec.description == "CDISC/HL7 null flavors"
        assert spec.reason_for("NASK") == "not_asked"
        assert spec.reason_for("UNK") == "unknown"
        assert "NI" in spec.reasons

    def test_from_cdisc_null_flavors_custom(self):
        spec = MissingSpec.from_cdisc_null_flavors(null_is_missing=False, null_reason="ni")
        assert spec.null_is_missing is False
        assert spec.null_reason == "ni"

    def test_from_cdisc_alias(self):
        spec = MissingSpec.from_cdisc()
        assert spec.reason_for("NASK") == "not_asked"

    def test_from_sas_defaults(self):
        spec = MissingSpec.from_sas()
        assert spec.reason_for(".") == "system_missing"
        assert spec.reason_for("._") == "system_missing"
        assert spec.reason_for(".A") == "user_missing_a"
        assert spec.reason_for(".Z") == "user_missing_z"
        assert spec.null_reason == "system_missing"

    def test_from_sas_exclude_underscore(self):
        spec = MissingSpec.from_sas(include_underscore=False)
        assert spec.reason_for("._") is None

    def test_from_sas_custom_reasons(self):
        spec = MissingSpec.from_sas(reasons={".A": "not_applicable"})
        assert spec.reason_for(".A") == "not_applicable"
        assert spec.reason_for(".B") == "user_missing_b"

    def test_from_spss_with_labels(self):
        spec = MissingSpec.from_spss(
            missing_values=[-99, -98],
            labels={-99: "Not asked", -98: "Refused"},
        )
        assert spec.reason_for(-99) == "not_asked"
        assert spec.reason_for(-98) == "refused"

    def test_from_spss_without_labels(self):
        spec = MissingSpec.from_spss(missing_values=[-99, -98])
        assert spec.reason_for(-99) == "missing_99"
        assert spec.reason_for(-98) == "missing_98"

    def test_from_spss_empty(self):
        spec = MissingSpec.from_spss(missing_values=[])
        assert spec.sentinel_values() == []

    def test_from_variable_metadata_with_missing_values(self):
        class FakeVar:
            name = "age"
            missing_values = [-99, -98]
            missing_value_labels = {-99: "Not asked"}
            value_labels = {-98: "Refused"}

        spec = MissingSpec.from_variable_metadata(FakeVar())
        assert spec is not None
        assert spec.reason_for(-99) == "not_asked"
        assert spec.reason_for(-98) == "refused"
        assert "age" in spec.description

    def test_from_variable_metadata_no_missing_values(self):
        class FakeVar:
            missing_values = []
            missing_value_labels = {}
            value_labels = {}

        result = MissingSpec.from_variable_metadata(FakeVar())
        assert result is None

    def test_from_variable_metadata_fallback_label(self):
        class FakeVar:
            name = "q1"
            missing_values = [-99]
            missing_value_labels = None
            value_labels = None

        spec = MissingSpec.from_variable_metadata(FakeVar())
        assert spec is not None
        assert spec.reason_for(-99) == "missing_99"


class TestSlugify:
    def test_normal_string(self):
        assert _slugify("Not Asked") == "not_asked"

    def test_already_snake_case(self):
        assert _slugify("refused") == "refused"

    def test_special_chars(self):
        assert _slugify("Don't Know!") == "don_t_know"

    def test_numeric_label(self):
        assert _slugify(-99) == "99"

    def test_empty_string(self):
        assert _slugify("") == "missing"

    def test_leading_trailing_separators(self):
        assert _slugify("  hello world  ") == "hello_world"


class TestMissingSpecSentinelValues:
    def test_returns_keys(self):
        spec = MissingSpec(reasons={-99: "not_asked", -98: "refused"})
        assert spec.sentinel_values() == [-99, -98]

    def test_empty_reasons_null_is_missing_true(self):
        spec = MissingSpec(reasons={})
        assert spec.sentinel_values() == []

    def test_string_sentinel_values(self):
        spec = MissingSpec(reasons={"NA": "not_applicable", "UNK": "unknown"})
        assert spec.sentinel_values() == ["NA", "UNK"]


class TestMissingSpecReasonFor:
    def test_known_value(self):
        spec = MissingSpec(reasons={-99: "not_asked", -98: "refused"})
        assert spec.reason_for(-99) == "not_asked"
        assert spec.reason_for(-98) == "refused"

    def test_none_value_null_is_missing_true(self):
        spec = MissingSpec(reasons={-99: "not_asked"}, null_reason="unknown")
        assert spec.reason_for(None) == "unknown"

    def test_none_value_null_is_missing_false(self):
        spec = MissingSpec(reasons={-99: "not_asked"}, null_is_missing=False)
        assert spec.reason_for(None) is None

    def test_unknown_value_returns_none(self):
        spec = MissingSpec(reasons={-99: "not_asked"})
        assert spec.reason_for(42) is None


class TestMissingSpecIsMissing:
    def test_sentinel_value_is_missing(self):
        spec = MissingSpec(reasons={-99: "not_asked"})
        assert spec.is_missing(-99) is True

    def test_non_sentinel_value_not_missing(self):
        spec = MissingSpec(reasons={-99: "not_asked"})
        assert spec.is_missing(0) is False

    def test_none_null_is_missing_true(self):
        spec = MissingSpec(reasons={-99: "not_asked"}, null_is_missing=True)
        assert spec.is_missing(None) is True

    def test_none_null_is_missing_false(self):
        spec = MissingSpec(reasons={-99: "not_asked"}, null_is_missing=False)
        assert spec.is_missing(None) is False


class TestMissingSpecValuesForReason:
    def test_single_match(self):
        spec = MissingSpec(reasons={-99: "not_asked", -98: "refused"})
        assert spec.values_for_reason("refused") == [-98]

    def test_multiple_matches(self):
        spec = MissingSpec(reasons={-99: "not_asked", -98: "not_asked", -97: "refused"})
        assert spec.values_for_reason("not_asked") == [-99, -98]

    def test_no_match(self):
        spec = MissingSpec(reasons={-99: "not_asked"})
        assert spec.values_for_reason("refused") == []


class TestMissingSpecValuesForCategory:
    def test_returns_values_in_category(self):
        spec = MissingSpec(
            reasons={-99: "not_asked", -98: "refused", -97: "dont_know"},
            categories={"item_nonresponse": ["refused", "dont_know"]},
        )
        assert set(spec.values_for_category("item_nonresponse")) == {-98, -97}

    def test_unknown_category_returns_empty(self):
        spec = MissingSpec(
            reasons={-99: "not_asked"},
            categories={"design": ["not_asked"]},
        )
        assert spec.values_for_category("no_such_category") == []

    def test_no_categories_returns_empty(self):
        spec = MissingSpec(reasons={-99: "not_asked"})
        assert spec.values_for_category("design") == []


class TestMissingSpecReasonsList:
    def test_distinct_reasons_include_null_reason(self):
        spec = MissingSpec(
            reasons={-99: "not_asked", -98: "refused"},
            null_is_missing=True,
            null_reason="unknown",
        )
        reasons = spec.reasons_list()
        assert "not_asked" in reasons
        assert "refused" in reasons
        assert "unknown" in reasons

    def test_null_reason_excluded_when_null_not_missing(self):
        spec = MissingSpec(
            reasons={-99: "not_asked"},
            null_is_missing=False,
        )
        reasons = spec.reasons_list()
        assert "unknown" not in reasons

    def test_duplicate_reason_labels_appear_once(self):
        spec = MissingSpec(
            reasons={-99: "not_asked", -98: "not_asked"},
            null_is_missing=False,
        )
        assert spec.reasons_list().count("not_asked") == 1


class TestMissingSpecValidationEmptyReasons:
    def test_empty_reasons_with_null_false_raises(self):
        with pytest.raises(ValueError, match="at least one sentinel value"):
            MissingSpec(reasons={}, null_is_missing=False)


# ---------------------------------------------------------------------------
# Python code export
# ---------------------------------------------------------------------------

_NS_1 = "2024-01-01 00:00:00.000000001"
_NS_2 = "2024-01-01 00:00:00.000000002"
_NEW_YORK = ZoneInfo("America/New_York")


def _run_code(code, tbl):
    """Run generated code with nothing defined but its table, and interrogate the validation."""
    namespace = {"your_data": tbl}
    exec(code, namespace)
    return namespace["validation"].interrogate()


@pytest.mark.parametrize(
    "tbl_type, codes, other",
    [
        (pl, [True], False),
        (pl, [-99, -98], 1),
        (pl, ["NA", ""], "x"),
        (pl, [datetime.date(1900, 1, 1)], datetime.date(2024, 1, 1)),
        (pl, [datetime.datetime(1900, 1, 1, 9, 30)], datetime.datetime(1900, 1, 1)),
        (pl, [datetime.time(23, 59)], datetime.time(9, 30)),
        (pl, [Decimal("-99.10")], Decimal("-99.11")),
        (pl, [np.int64(-99), np.int64(-98)], 1),
        (pl, [np.float64(-99.5), float("inf"), float("-inf")], 1.5),
        (pd, [np.float64("inf"), float("nan")], 1.5),
        # Values that differ by a nanosecond, which `datetime` can't tell apart
        (pd, [pd.Timestamp(_NS_1), pd.Timestamp(_NS_2)], pd.Timestamp("2024-01-01")),
        (pd, [np.datetime64(_NS_1), np.datetime64(_NS_2)], pd.Timestamp("2024-01-01")),
        (
            pd,
            [pd.Timestamp(_NS_1, tz="America/New_York")],
            pd.Timestamp("2024-01-01", tz=_NEW_YORK),
        ),
        (pd, [pd.Timedelta(1, "ns"), pd.Timedelta(2, "ns")], pd.Timedelta(0)),
        (
            pd,
            [pd.Timedelta.min, pd.Timedelta.min + pd.Timedelta(hours=1), pd.Timedelta.max],
            pd.Timedelta(0),
        ),
        # Values that only a pandas column of objects can hold
        (pd, [(float("inf"),), (datetime.date(2020, 1, 1),), (pd.Timestamp(_NS_1), 1)], (1,)),
        (pd, [datetime.time(11, 22, tzinfo=_NEW_YORK)], datetime.time(11, 23)),
        (pd, [datetime.time(11, 22, tzinfo=datetime.timezone.utc)], datetime.time(11, 22)),
        (pd, [np.bytes_(b"NA"), np.complex128(complex("inf"))], b"x"),
        (pd, [frozenset(), frozenset({1, 2}), frozenset({float("inf")})], "x"),
        (pd, [frozenset({datetime.date(2020, 1, 1)}), (frozenset({1, 2}),)], "x"),
        (pd, [range(3), range(1, 10, 2), Ellipsis], "x"),
        pytest.param(
            pd,
            [slice(1, 3), slice(datetime.date(2020, 1, 1), None)],
            "x",
            marks=pytest.mark.skipif(sys.version_info < (3, 12), reason="Slices aren't hashable"),
        ),
    ],
)
def test_to_code_runs_with_typed_codes(tbl_type, codes, other):
    values = [other, other, other, *codes]
    tbl = tbl_type.DataFrame({"x": pd.Series(values) if tbl_type is pd else values})
    spec = MissingSpec({value: f"reason_{i}" for i, value in enumerate(codes)})
    # No other values are allowed, so only the rows with a code pass
    validation = pb.Validate(tbl).col_missing_only_coded(columns="x", missing=spec, allowed=[])

    reloaded = _run_code(validation.to_code(), tbl)
    validation = validation.interrogate()

    assert validation.n_passed(i=1, scalar=True) == len(codes)
    assert reloaded.n_passed(i=1, scalar=True) == len(codes)
    assert reloaded.n_failed(i=1, scalar=True) == 3

    reasons = reloaded.validation_info[0].values["spec"].reasons
    assert list(reasons.values()) == list(spec.reasons.values())
    assert all(new == old or (new != new and old != old) for new, old in zip(reasons, codes))


@pytest.mark.parametrize("zone_type", ["zoneinfo", "pytz"])
@pytest.mark.parametrize(
    "utc",
    [
        # Dates for which pytz and zoneinfo can have different offsets
        "1880-01-01 04:56:02",
        "2040-07-01 04:00:00",
        # Both of the times that a clock shows when it goes back
        "2024-11-03 05:30:00.000000001",
        "2024-11-03 06:30:00.000000001",
    ],
)
def test_to_code_keeps_the_instant_of_zoned_timestamps(utc, zone_type):
    if zone_type == "pytz":
        zone = pytest.importorskip("pytz").timezone("America/New_York")
    else:
        zone = _NEW_YORK
    code = pd.Timestamp(utc, tz="UTC").tz_convert(zone)
    ns = pd.Timedelta(1, "ns")
    tbl = pd.DataFrame({"x": pd.Series([code - ns, code, code + ns, code + ns])})
    spec = MissingSpec({code: "r"})
    validation = pb.Validate(tbl).col_missing_only_coded(columns="x", missing=spec, allowed=[])

    reloaded = _run_code(validation.to_code(), tbl)
    validation = validation.interrogate()

    assert validation.n_passed(i=1, scalar=True) == 1
    assert reloaded.n_passed(i=1, scalar=True) == 1
    assert reloaded.n_failed(i=1, scalar=True) == 3
    assert list(reloaded.validation_info[0].values["spec"].reasons) == [code]


@pytest.mark.parametrize(
    "value",
    [
        pd.Timestamp("2024-01-01", tz=datetime.timezone(datetime.timedelta(hours=1), "X")),
        datetime.datetime(2024, 11, 3, 1, 30, fold=1, tzinfo=_NEW_YORK),
        datetime.time(1, 30, fold=1, tzinfo=_NEW_YORK),
    ],
)
def test_to_code_keeps_offset_and_fold_of_codes(value):
    tbl = pd.DataFrame({"x": [1]})
    spec = MissingSpec({value: "r"})
    code = pb.Validate(tbl).col_vals_gt(columns="x", value=0, missing=spec).to_code()

    namespace = {"your_data": tbl}
    exec(code, namespace)
    [reloaded] = namespace["validation"].validation_info[0].missing.reasons
    assert repr(reloaded) == repr(value)


def test_to_code_groups_the_imports_of_codes():
    reasons = {
        pd.Timestamp("2024-01-01", tz="UTC"): "a",
        np.datetime64("2024-01-01"): "b",
        Decimal("1.5"): "c",
        datetime.date(2024, 1, 1): "d",
    }
    tbl = pd.DataFrame({"x": [1]})
    code = (
        pb.Validate(tbl).col_vals_gt(columns="x", value=0, missing=MissingSpec(reasons)).to_code()
    )

    # The standard-library imports come first, then NumPy and pandas with `pointblank`
    assert code.startswith(
        "import datetime\nfrom decimal import Decimal\n\n"
        "import numpy as np\nimport pandas as pd\nimport pointblank as pb\n"
    )
    assert 'pd.Timestamp("2024-01-01 00:00:00", tz="UTC"): ' in code


def test_code_of_plain_codes_is_unchanged():
    # `True` and `1` (or `1.0`) are equal but match different columns, so they keep their types
    for reasons in ({True: "r", False: "s"}, {1: "r", 0: "s"}, {1.0: "r"}, {"it's": "r", '"': "s"}):
        assert _missing_spec_to_code(MissingSpec(reasons)) == f"pb.MissingSpec(reasons={reasons!r})"

    spec = MissingSpec({np.str_("NA"): np.str_("r"), np.bool_(True): "s"})
    assert _missing_spec_to_code(spec) == "pb.MissingSpec(reasons={'NA': 'r', True: 's'})"


def test_code_that_would_change_a_code_raises():
    class CustomDatetime(datetime.datetime):
        pass

    class CustomZone(datetime.tzinfo):
        def utcoffset(self, dt):
            return datetime.timedelta(hours=1)

    interval = pd.Interval(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02"), closed="both")
    for value in (
        CustomDatetime(2024, 1, 1),
        datetime.time(9, 30, tzinfo=CustomZone()),
        interval,
        (1, interval),
        frozenset({interval}),
        pd.Period("2024-01", "M"),
        # pandas can't read these from a string
        pd.Timestamp(np.datetime64("12000-01-01", "s")),
        pd.Timedelta(np.timedelta64(10**13, "s")),
    ):
        with pytest.raises(ValueError, match="can't be written as code"):
            _missing_spec_to_code(MissingSpec({value: "r"}))
