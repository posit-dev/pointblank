import pytest
from datetime import date, datetime, time, timedelta

from pointblank.field import (
    Field,
    IntField,
    FloatField,
    StringField,
    BoolField,
    DateField,
    DatetimeField,
    TimeField,
    DurationField,
    int_field,
    float_field,
    string_field,
    bool_field,
    date_field,
    datetime_field,
    time_field,
    duration_field,
    profile_fields,
    AVAILABLE_PRESETS,
)


class TestIntField:
    """Tests for IntField and int_field()."""

    def test_int_field_defaults(self):
        """Test IntField with default values."""
        field = int_field()
        assert field.dtype == "Int64"
        assert field.min_val is None
        assert field.max_val is None
        assert field.nullable is False
        assert field.unique is False

    def test_int_field_with_constraints(self):
        """Test IntField with min/max constraints."""
        field = int_field(min_val=0, max_val=100)
        assert field.min_val == 0
        assert field.max_val == 100

    def test_int_field_with_allowed_values(self):
        """Test IntField with allowed values."""
        field = int_field(allowed=[1, 2, 3, 4, 5])
        assert field.allowed == [1, 2, 3, 4, 5]
        assert field.has_allowed_values() is True

    def test_int_field_with_custom_dtype(self):
        """Test IntField with different integer dtypes."""
        field = int_field(dtype="UInt8")
        assert field.dtype == "UInt8"

        field = int_field(dtype="Int32")
        assert field.dtype == "Int32"

    def test_int_field_invalid_dtype_raises_error(self):
        """Test that invalid dtype raises ValueError."""
        with pytest.raises(ValueError, match="Invalid dtype"):
            int_field(dtype="Float64")

    def test_int_field_min_greater_than_max_raises_error(self):
        """Test that min_val > max_val raises ValueError."""
        with pytest.raises(ValueError, match="min_val .* cannot be greater than max_val"):
            int_field(min_val=100, max_val=50)

    def test_int_field_empty_allowed_raises_error(self):
        """Test that empty allowed list raises ValueError."""
        with pytest.raises(ValueError, match="allowed list cannot be empty"):
            int_field(allowed=[])

    def test_int_field_nullable(self):
        """Test IntField with nullable settings."""
        field = int_field(nullable=True, null_probability=0.2)
        assert field.nullable is True
        assert field.null_probability == 0.2

    def test_int_field_helper_returns_int_field(self):
        """Test that int_field() returns IntField instance."""
        field = int_field()
        assert isinstance(field, IntField)

    def test_int_field_is_numeric(self):
        """Test helper methods."""
        field = int_field()
        assert field.is_numeric() is True
        assert field.is_integer() is True
        assert field.is_float() is False


class TestFloatField:
    """Tests for FloatField and float_field()."""

    def test_float_field_defaults(self):
        """Test FloatField with default values."""
        field = float_field()
        assert field.dtype == "Float64"
        assert field.min_val is None
        assert field.max_val is None

    def test_float_field_with_constraints(self):
        """Test FloatField with min/max constraints."""
        field = float_field(min_val=0.0, max_val=1.0)
        assert field.min_val == 0.0
        assert field.max_val == 1.0

    def test_float_field_with_custom_dtype(self):
        """Test FloatField with Float32 dtype."""
        field = float_field(dtype="Float32")
        assert field.dtype == "Float32"

    def test_float_field_invalid_dtype_raises_error(self):
        """Test that invalid dtype raises ValueError."""
        with pytest.raises(ValueError, match="Invalid dtype"):
            float_field(dtype="Int64")

    def test_float_field_is_numeric(self):
        """Test helper methods."""
        field = float_field()
        assert field.is_numeric() is True
        assert field.is_float() is True
        assert field.is_integer() is False

    def test_float_field_with_precision(self):
        """Test FloatField with precision parameter."""
        field = float_field(min_val=0.0, max_val=100.0, precision=2)
        assert field.precision == 2

    def test_float_field_precision_none_by_default(self):
        """Test that precision defaults to None."""
        field = float_field()
        assert field.precision is None

    def test_float_field_precision_zero_is_valid(self):
        """Test that `precision=0` is accepted (rounds to integer)."""
        field = float_field(min_val=0.0, max_val=10.0, precision=0)
        assert field.precision == 0

    def test_float_field_negative_precision_raises_error(self):
        """Test that negative precision raises ValueError."""
        with pytest.raises(ValueError, match="precision"):
            float_field(precision=-1)


class TestStringField:
    """Tests for StringField and string_field()."""

    def test_string_field_defaults(self):
        """Test StringField with default values."""
        field = string_field()
        assert field.dtype == "String"
        assert field.min_length is None
        assert field.max_length is None
        assert field.pattern is None
        assert field.preset is None

    def test_string_field_with_length_constraints(self):
        """Test StringField with length constraints."""
        field = string_field(min_length=5, max_length=20)
        assert field.min_length == 5
        assert field.max_length == 20

    def test_string_field_with_pattern(self):
        """Test StringField with regex pattern."""
        field = string_field(pattern=r"^[A-Z]{3}-\d{4}$")
        assert field.pattern == r"^[A-Z]{3}-\d{4}$"
        assert field.has_pattern() is True

    def test_string_field_with_preset(self):
        """Test StringField with preset."""
        field = string_field(preset="email")
        assert field.preset == "email"
        assert field.has_preset() is True

    def test_string_field_with_allowed_values(self):
        """Test StringField with allowed values."""
        field = string_field(allowed=["active", "pending", "inactive"])
        assert field.allowed == ["active", "pending", "inactive"]
        assert field.has_allowed_values() is True

    def test_string_field_invalid_preset_raises_error(self):
        """Test that invalid preset raises ValueError."""
        with pytest.raises(ValueError, match="Unknown preset"):
            string_field(preset="invalid_preset")

    def test_string_field_incompatible_options_raises_error(self):
        """Test that incompatible options raise ValueError."""
        with pytest.raises(ValueError, match="Only one of preset, pattern, or allowed"):
            string_field(preset="email", pattern=r"^\d+$")

        with pytest.raises(ValueError, match="Only one of preset, pattern, or allowed"):
            string_field(preset="name", allowed=["a", "b"])

        with pytest.raises(ValueError, match="Only one of preset, pattern, or allowed"):
            string_field(pattern=r"^\d+$", allowed=["1", "2"])

    def test_string_field_negative_length_raises_error(self):
        """Test that negative length raises ValueError."""
        with pytest.raises(ValueError, match="min_length must be non-negative"):
            string_field(min_length=-1)

        with pytest.raises(ValueError, match="max_length must be non-negative"):
            string_field(max_length=-1)

    def test_string_field_min_greater_than_max_length_raises_error(self):
        """Test that min_length > max_length raises ValueError."""
        with pytest.raises(ValueError, match="min_length .* cannot be greater than max_length"):
            string_field(min_length=20, max_length=5)


class TestBoolField:
    """Tests for BoolField and bool_field()."""

    def test_bool_field_defaults(self):
        """Test BoolField with default values."""
        field = bool_field()
        assert field.dtype == "Boolean"
        assert field.nullable is False

    def test_bool_field_nullable(self):
        """Test BoolField with nullable settings."""
        field = bool_field(nullable=True, null_probability=0.1)
        assert field.nullable is True
        assert field.null_probability == 0.1

    def test_bool_field_is_boolean(self):
        """Test helper methods."""
        field = bool_field()
        assert field.is_boolean() is True
        assert field.is_numeric() is False


class TestDateField:
    """Tests for DateField and date_field()."""

    def test_date_field_defaults(self):
        """Test DateField with default values."""
        field = date_field()
        assert field.dtype == "Date"
        assert field.min_date is None
        assert field.max_date is None

    def test_date_field_with_constraints(self):
        """Test DateField with min/max constraints."""
        field = date_field(min_date="2020-01-01", max_date="2025-12-31")
        assert field.min_date == "2020-01-01"
        assert field.max_date == "2025-12-31"

    def test_date_field_min_greater_than_max_raises_error(self):
        """Test that min_date > max_date raises ValueError."""
        with pytest.raises(ValueError, match="min_date .* cannot be greater than max_date"):
            date_field(min_date="2025-01-01", max_date="2020-01-01")

    def test_date_field_is_temporal(self):
        """Test helper methods."""
        field = date_field()
        assert field.is_temporal() is True
        assert field.is_numeric() is False


class TestDatetimeField:
    """Tests for DatetimeField and datetime_field()."""

    def test_datetime_field_defaults(self):
        """Test DatetimeField with default values."""
        field = datetime_field()
        assert field.dtype == "Datetime"
        assert field.min_date is None
        assert field.max_date is None

    def test_datetime_field_with_constraints(self):
        """Test DatetimeField with min/max constraints."""
        field = datetime_field(min_date="2024-01-01T00:00:00", max_date="2024-12-31T23:59:59")
        assert field.min_date == "2024-01-01T00:00:00"
        assert field.max_date == "2024-12-31T23:59:59"


class TestTimeField:
    """Tests for TimeField and time_field()."""

    def test_time_field_defaults(self):
        """Test TimeField with default values."""
        field = time_field()
        assert field.dtype == "Time"
        assert field.min_time is None
        assert field.max_time is None

    def test_time_field_with_constraints(self):
        """Test TimeField with min/max constraints."""
        field = time_field(min_time="09:00:00", max_time="17:00:00")
        assert field.min_time == "09:00:00"
        assert field.max_time == "17:00:00"

    def test_time_field_min_greater_than_max_raises_error(self):
        """Test that min_time > max_time raises ValueError."""
        with pytest.raises(ValueError, match="min_time .* cannot be greater than max_time"):
            time_field(min_time="17:00:00", max_time="09:00:00")


class TestDurationField:
    """Tests for DurationField and duration_field()."""

    def test_duration_field_defaults(self):
        """Test DurationField with default values."""
        field = duration_field()
        assert field.dtype == "Duration"
        assert field.min_duration is None
        assert field.max_duration is None

    def test_duration_field_with_timedelta(self):
        """Test DurationField with timedelta constraints."""
        from datetime import timedelta

        field = duration_field(min_duration=timedelta(minutes=1), max_duration=timedelta(hours=2))
        assert field.min_duration == timedelta(minutes=1)
        assert field.max_duration == timedelta(hours=2)


class TestBaseFieldValidation:
    """Tests for base Field validation."""

    def test_null_probability_out_of_range_raises_error(self):
        """Test that null_probability outside [0, 1] raises ValueError."""
        with pytest.raises(ValueError, match="null_probability must be between"):
            int_field(nullable=True, null_probability=1.5)

        with pytest.raises(ValueError, match="null_probability must be between"):
            string_field(nullable=True, null_probability=-0.1)

    def test_null_probability_without_nullable_raises_error(self):
        """Test that null_probability > 0 without nullable raises ValueError."""
        with pytest.raises(ValueError, match="null_probability > 0 requires nullable=True"):
            int_field(null_probability=0.5)


class TestFieldHelperMethods:
    """Tests for Field helper methods across all types."""

    def test_is_numeric(self):
        """Test is_numeric() method."""
        assert int_field().is_numeric() is True
        assert float_field().is_numeric() is True
        assert string_field().is_numeric() is False
        assert bool_field().is_numeric() is False

    def test_is_integer(self):
        """Test is_integer() method."""
        assert int_field().is_integer() is True
        assert int_field(dtype="UInt32").is_integer() is True
        assert float_field().is_integer() is False
        assert string_field().is_integer() is False

    def test_is_float(self):
        """Test is_float() method."""
        assert float_field().is_float() is True
        assert float_field(dtype="Float32").is_float() is True
        assert int_field().is_float() is False

    def test_is_string(self):
        """Test is_string() method."""
        assert string_field().is_string() is True
        assert int_field().is_string() is False

    def test_is_boolean(self):
        """Test is_boolean() method."""
        assert bool_field().is_boolean() is True
        assert int_field().is_boolean() is False

    def test_is_temporal(self):
        """Test is_temporal() method."""
        assert date_field().is_temporal() is True
        assert datetime_field().is_temporal() is True
        assert duration_field().is_temporal() is True
        assert time_field().is_temporal() is True
        assert int_field().is_temporal() is False

    def test_has_custom_generator(self):
        """Test has_custom_generator() method."""
        gen = lambda: "value"
        assert string_field(generator=gen).has_custom_generator() is True
        assert string_field().has_custom_generator() is False


class TestAvailablePresets:
    """Tests for the AVAILABLE_PRESETS constant."""

    def test_common_presets_are_available(self):
        """Test that common presets are in the available set."""
        common_presets = [
            "name",
            "email",
            "address",
            "phone_number",
            "company",
            "url",
            "text",
            "uuid4",
        ]
        for preset in common_presets:
            assert preset in AVAILABLE_PRESETS

    def test_all_available_presets_can_create_field(self):
        """Test that all available presets can create a valid StringField."""
        for preset in AVAILABLE_PRESETS:
            field = string_field(preset=preset)
            assert field.preset == preset


class TestFieldTypeInheritance:
    """Tests to verify field class inheritance."""

    def test_all_field_types_inherit_from_field(self):
        """Test that all field types inherit from Field."""
        assert isinstance(int_field(), Field)
        assert isinstance(float_field(), Field)
        assert isinstance(string_field(), Field)
        assert isinstance(bool_field(), Field)
        assert isinstance(date_field(), Field)
        assert isinstance(datetime_field(), Field)
        assert isinstance(time_field(), Field)
        assert isinstance(duration_field(), Field)

    def test_field_types_are_correct_class(self):
        """Test that field functions return the correct class type."""
        assert isinstance(int_field(), IntField)
        assert isinstance(float_field(), FloatField)
        assert isinstance(string_field(), StringField)
        assert isinstance(bool_field(), BoolField)
        assert isinstance(date_field(), DateField)
        assert isinstance(datetime_field(), DatetimeField)
        assert isinstance(time_field(), TimeField)
        assert isinstance(duration_field(), DurationField)


class TestBoolFieldValidation:
    def test_bool_field_invalid_p_true_raises(self):
        with pytest.raises(ValueError, match="p_true must be between"):
            bool_field(p_true=1.5)

    def test_bool_field_p_true_negative_raises(self):
        with pytest.raises(ValueError, match="p_true must be between"):
            bool_field(p_true=-0.1)

    def test_bool_field_p_true_extremes(self):
        f = bool_field(p_true=0.0)
        assert f.p_true == 0.0
        f = bool_field(p_true=1.0)
        assert f.p_true == 1.0

    def test_bool_field_with_generator(self):
        f = bool_field(generator=lambda: True)
        assert f.has_custom_generator() is True

    def test_bool_field_unique(self):
        f = bool_field(unique=True)
        assert f.unique is True

    def test_bool_field_invalid_dtype_raises(self):
        with pytest.raises(ValueError, match="BoolField dtype must be 'Boolean'"):
            BoolField(dtype="String")

    def test_date_field_invalid_dtype_raises(self):
        with pytest.raises(ValueError, match="DateField dtype must be 'Date'"):
            DateField(dtype="String")

    def test_datetime_field_invalid_dtype_raises(self):
        with pytest.raises(ValueError, match="DatetimeField dtype must be 'Datetime'"):
            DatetimeField(dtype="String")

    def test_time_field_invalid_dtype_raises(self):
        with pytest.raises(ValueError, match="TimeField dtype must be 'Time'"):
            TimeField(dtype="String")

    def test_duration_field_invalid_dtype_raises(self):
        with pytest.raises(ValueError, match="DurationField dtype must be 'Duration'"):
            DurationField(dtype="String")


class TestDateFieldParsing:
    def test_date_field_with_date_objects(self):
        f = date_field(min_date=date(2020, 1, 1), max_date=date(2025, 12, 31))
        assert f.min_date == date(2020, 1, 1)
        assert f.max_date == date(2025, 12, 31)

    def test_date_field_parse_date_with_datetime_object(self):
        dt = datetime(2020, 6, 15, 10, 30, 0)
        result = DateField._parse_date(dt)
        assert result == dt

    def test_date_field_parse_date_with_date_object(self):
        d = date(2020, 6, 15)
        result = DateField._parse_date(d)
        assert isinstance(result, datetime)
        assert result.year == 2020
        assert result.month == 6
        assert result.day == 15

    def test_date_field_parse_date_with_valid_string(self):
        result = DateField._parse_date("2024-03-15")
        assert isinstance(result, datetime)
        assert result.year == 2024
        assert result.month == 3
        assert result.day == 15

    def test_date_field_parse_date_with_invalid_string(self):
        with pytest.raises(ValueError, match="Unable to parse date string"):
            DateField._parse_date("not-a-date")

    def test_date_field_parse_date_with_invalid_type(self):
        with pytest.raises(ValueError, match="Invalid date type"):
            DateField._parse_date(12345)

    def test_date_field_min_max_with_date_objects(self):
        with pytest.raises(ValueError, match="min_date.*cannot be greater than max_date"):
            date_field(min_date=date(2025, 1, 1), max_date=date(2020, 1, 1))

    def test_date_field_nullable_unique(self):
        f = date_field(nullable=True, null_probability=0.1, unique=True)
        assert f.nullable is True
        assert f.unique is True


class TestDatetimeFieldParsing:
    def test_datetime_field_with_datetime_objects(self):
        f = datetime_field(
            min_date=datetime(2024, 1, 1, 0, 0, 0),
            max_date=datetime(2024, 12, 31, 23, 59, 59),
        )
        assert f.min_date == datetime(2024, 1, 1, 0, 0, 0)

    def test_datetime_field_parse_datetime_with_datetime(self):
        dt = datetime(2020, 6, 15, 10, 30, 0)
        result = DatetimeField._parse_datetime(dt)
        assert result == dt

    def test_datetime_field_parse_datetime_with_date(self):
        d = date(2020, 6, 15)
        result = DatetimeField._parse_datetime(d)
        assert isinstance(result, datetime)
        assert result.year == 2020

    def test_datetime_field_parse_datetime_with_valid_string(self):
        result = DatetimeField._parse_datetime("2024-03-15T10:30:00")
        assert isinstance(result, datetime)
        assert result.year == 2024

    def test_datetime_field_parse_datetime_with_invalid_string(self):
        with pytest.raises(ValueError, match="Unable to parse datetime string"):
            DatetimeField._parse_datetime("not-a-datetime")

    def test_datetime_field_parse_datetime_with_invalid_type(self):
        with pytest.raises(ValueError, match="Invalid datetime type"):
            DatetimeField._parse_datetime(12345)

    def test_datetime_field_min_greater_than_max_raises(self):
        with pytest.raises(ValueError, match="min_date.*cannot be greater than max_date"):
            datetime_field(
                min_date=datetime(2025, 1, 1),
                max_date=datetime(2020, 1, 1),
            )


class TestTimeFieldParsing:
    def test_time_field_with_time_objects(self):
        f = time_field(min_time=time(9, 0, 0), max_time=time(17, 0, 0))
        assert f.min_time == time(9, 0, 0)
        assert f.max_time == time(17, 0, 0)

    def test_time_field_parse_time_with_time_object(self):
        t = time(10, 30, 0)
        result = TimeField._parse_time(t)
        assert result == t

    def test_time_field_parse_time_with_valid_string(self):
        result = TimeField._parse_time("10:30:00")
        assert isinstance(result, time)
        assert result.hour == 10
        assert result.minute == 30

    def test_time_field_parse_time_with_invalid_string(self):
        with pytest.raises(ValueError, match="Unable to parse time string"):
            TimeField._parse_time("not-a-time")

    def test_time_field_parse_time_with_invalid_type(self):
        with pytest.raises(ValueError, match="Invalid time type"):
            TimeField._parse_time(12345)

    def test_time_field_min_greater_than_max_with_time_objects(self):
        with pytest.raises(ValueError, match="min_time.*cannot be greater than max_time"):
            time_field(min_time=time(17, 0, 0), max_time=time(9, 0, 0))


class TestDurationFieldParsing:
    def test_duration_field_with_timedelta_objects(self):
        f = duration_field(
            min_duration=timedelta(minutes=5),
            max_duration=timedelta(hours=2),
        )
        assert f.min_duration == timedelta(minutes=5)
        assert f.max_duration == timedelta(hours=2)

    def test_duration_field_parse_duration_with_timedelta(self):
        td = timedelta(hours=1, minutes=30)
        result = DurationField._parse_duration(td)
        assert result == td

    def test_duration_field_parse_duration_with_hhmmss_string(self):
        result = DurationField._parse_duration("1:30:00")
        assert result == timedelta(hours=1, minutes=30)

    def test_duration_field_parse_duration_with_mmss_string(self):
        result = DurationField._parse_duration("30:00")
        assert result == timedelta(minutes=30)

    def test_duration_field_parse_duration_with_negative_strings(self):
        assert DurationField._parse_duration("-01:30:00") == -timedelta(hours=1, minutes=30)
        assert DurationField._parse_duration("-00:45:00") == -timedelta(minutes=45)
        assert DurationField._parse_duration("-01:30") == -timedelta(minutes=1, seconds=30)
        assert DurationField._parse_duration("-00:30") == -timedelta(seconds=30)
        field = duration_field(min_duration="-00:45:00", max_duration="-00:15:00")
        assert field.min_duration == "-00:45:00"
        assert field.max_duration == "-00:15:00"

    def test_duration_field_parse_duration_rejects_embedded_signs_and_nonfinite(self):
        for bad in (
            "--00:30",
            "--01:00:00",
            "01:+30:00",
            "01:-30:00",
            "01:30:-05",
            "nan:00:00",
            "inf:00:00",
        ):
            with pytest.raises(ValueError, match="Unable to parse duration string"):
                DurationField._parse_duration(bad)

    def test_duration_field_parse_duration_with_invalid_string(self):
        with pytest.raises(ValueError, match="Unable to parse duration string"):
            DurationField._parse_duration("invalid")

    @pytest.mark.parametrize("bound", ["min_duration", "max_duration"])
    def test_duration_field_rejects_invalid_single_bound(self, bound):
        with pytest.raises(ValueError, match="Unable to parse duration string"):
            duration_field(**{bound: "1:2:3:4"})

    def test_duration_field_parse_duration_with_nonnumeric_parts(self):
        with pytest.raises(ValueError, match="Unable to parse duration string"):
            DurationField._parse_duration("abc:def:xyz")

    def test_duration_field_parse_duration_with_invalid_type(self):
        with pytest.raises(ValueError, match="Invalid duration type"):
            DurationField._parse_duration(12345)

    def test_duration_field_min_greater_than_max_raises(self):
        with pytest.raises(ValueError, match="min_duration.*cannot be greater than max_duration"):
            duration_field(
                min_duration=timedelta(hours=5),
                max_duration=timedelta(hours=1),
            )

    def test_duration_field_with_string_constraints(self):
        f = duration_field(min_duration="0:01:00", max_duration="1:00:00")
        assert f.min_duration == "0:01:00"

    def test_duration_field_is_temporal(self):
        assert duration_field().is_temporal() is True


class TestStringFieldValidation:
    def test_string_field_empty_allowed_raises(self):
        with pytest.raises(ValueError, match="allowed list cannot be empty"):
            string_field(allowed=[])

    def test_string_field_has_no_preset_by_default(self):
        f = string_field()
        assert f.has_preset() is False

    def test_string_field_has_no_pattern_by_default(self):
        f = string_field()
        assert f.has_pattern() is False

    def test_string_field_has_no_allowed_by_default(self):
        f = string_field()
        assert f.has_allowed_values() is False


class TestFloatFieldValidation:
    def test_float_field_empty_allowed_raises(self):
        with pytest.raises(ValueError, match="allowed list cannot be empty"):
            float_field(allowed=[])

    def test_float_field_min_greater_than_max_raises(self):
        with pytest.raises(ValueError, match="min_val.*cannot be greater than max_val"):
            float_field(min_val=100.0, max_val=50.0)

    def test_float_field_has_allowed_values_true(self):
        f = float_field(allowed=[1.0, 2.0, 3.0])
        assert f.has_allowed_values() is True

    def test_float_field_has_allowed_values_false(self):
        f = float_field()
        assert f.has_allowed_values() is False

    def test_float_field_with_generator(self):
        f = float_field(generator=lambda: 3.14)
        assert f.has_custom_generator() is True

    def test_float_field_unique(self):
        f = float_field(unique=True)
        assert f.unique is True


class TestProfileFields:
    def test_profile_fields_default_returns_standard_set(self):
        result = profile_fields()
        assert "first_name" in result
        assert "last_name" in result
        assert "email" in result
        assert isinstance(result["first_name"], StringField)

    def test_profile_fields_minimal_set(self):
        result = profile_fields(set="minimal")
        assert "first_name" in result
        assert "email" in result
        assert "phone_number" in result
        assert "address" not in result

    def test_profile_fields_full_set(self):
        result = profile_fields(set="full")
        assert "company" in result
        assert "job" in result

    def test_profile_fields_split_name_false(self):
        result = profile_fields(split_name=False)
        assert "name" in result
        assert "first_name" not in result
        assert "last_name" not in result

    def test_profile_fields_with_prefix(self):
        result = profile_fields(set="minimal", prefix="cust_")
        assert "cust_first_name" in result
        assert "cust_email" in result

    def test_profile_fields_with_include(self):
        result = profile_fields(set="minimal", include=["company"])
        assert "company" in result

    def test_profile_fields_with_exclude(self):
        result = profile_fields(set="standard", exclude=["postcode"])
        assert "postcode" not in result
        assert "email" in result

    def test_profile_fields_invalid_set_raises(self):
        with pytest.raises(ValueError, match="Invalid set"):
            profile_fields(set="invalid")

    def test_profile_fields_invalid_include_raises(self):
        with pytest.raises(ValueError, match="Unknown preset"):
            profile_fields(include=["nonexistent_preset"])

    def test_profile_fields_invalid_exclude_raises(self):
        with pytest.raises(ValueError, match="Unknown preset"):
            profile_fields(exclude=["nonexistent_preset"])

    def test_profile_fields_include_exclude_conflict_raises(self):
        with pytest.raises(ValueError, match="appear"):
            profile_fields(include=["company"], exclude=["company"])

    def test_profile_fields_include_name_with_split_name_true_raises(self):
        with pytest.raises(ValueError, match="split_name=False"):
            profile_fields(split_name=True, include=["name"])

    def test_profile_fields_include_first_name_with_split_name_false_raises(self):
        with pytest.raises(ValueError, match="split_name=True"):
            profile_fields(split_name=False, include=["first_name"])

    def test_profile_fields_all_return_string_fields(self):
        result = profile_fields(set="full")
        for key, val in result.items():
            assert isinstance(val, StringField)
            assert val.preset is not None
