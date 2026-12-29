from datetime import date

import polars as pl
import pytest

import pointblank as pb
from pointblank.yaml import YAMLValidationError, yaml_interrogate, yaml_to_python


def _write_csv(tmp_path, df):
    p = tmp_path / "survey.csv"
    df.write_csv(p)
    return str(p)


@pytest.fixture
def survey_csv(tmp_path):
    df = pl.DataFrame({"age": [34, -98, 41, -99, 29, -98, 55, 38]})
    return _write_csv(tmp_path, df)


def test_named_missing_spec_pct(survey_csv):
    yaml_str = f"""
tbl: {survey_csv}
missing_specs:
  standard_survey:
    reasons:
      -99: not_asked
      -98: refused
      -97: dont_know
    categories:
      nonresponse: [refused, dont_know]
steps:
  - col_pct_missing:
      columns: age
      missing: standard_survey
      max_pct: 0.5
  - col_pct_missing:
      columns: age
      missing: standard_survey
      reason: refused
      max_pct: 0.30
"""
    result = yaml_interrogate(yaml_str)
    assert len(result.validation_info) == 2
    # overall 3/8=0.375 <= 0.5 pass; refused 2/8=0.25 <= 0.30 pass
    assert result.validation_info[0].all_passed is True
    assert result.validation_info[1].all_passed is True


def test_named_missing_spec_coded(tmp_path):
    df = pl.DataFrame({"age": [34, -98, 41, None, 29, -99, 55, 38]})
    csv = _write_csv(tmp_path, df)
    yaml_str = f"""
tbl: {csv}
missing_specs:
  survey:
    reasons:
      -99: not_asked
      -98: refused
steps:
  - col_missing_coded:
      columns: age
      missing: survey
"""
    result = yaml_interrogate(yaml_str)
    info = result.validation_info[0]
    assert info.n_failed == 1  # one raw null


def test_inline_missing_spec(survey_csv):
    yaml_str = f"""
tbl: {survey_csv}
steps:
  - col_pct_missing:
      columns: age
      missing:
        reasons:
          -99: not_asked
          -98: refused
      max_pct: 0.5
"""
    result = yaml_interrogate(yaml_str)
    assert result.validation_info[0].all_passed is True


def test_unknown_spec_reference_raises(survey_csv):
    yaml_str = f"""
tbl: {survey_csv}
steps:
  - col_pct_missing:
      columns: age
      missing: nonexistent
      max_pct: 0.5
"""
    with pytest.raises(YAMLValidationError, match="Unknown missing spec"):
        yaml_interrogate(yaml_str)


def test_inline_missing_spec_with_an_unknown_key(survey_csv):
    # (`reason:` for `reasons:` would otherwise leave the spec without its codes)
    yaml_str = f"""
tbl: {survey_csv}
steps:
  - col_pct_missing:
      columns: age
      missing:
        reason:
          -99: not_asked
      max_pct: 0.5
"""
    with pytest.raises(YAMLValidationError, match=r"Unknown key\(s\) \['reason'\].*'reasons'"):
        yaml_interrogate(yaml_str)


def test_missing_specs_must_be_dict(survey_csv):
    yaml_str = f"""
tbl: {survey_csv}
missing_specs:
  - not_a_mapping
steps:
  - rows_distinct
"""
    with pytest.raises(YAMLValidationError):
        yaml_interrogate(yaml_str)


def test_yaml_to_python_renders_missing_spec(survey_csv):
    yaml_str = f"""
tbl: {survey_csv}
missing_specs:
  survey:
    reasons:
      -99: not_asked
      -98: refused
steps:
  - col_pct_missing:
      columns: age
      missing: survey
      max_pct: 0.5
"""
    code = yaml_to_python(yaml_str)
    assert "pb.MissingSpec(" in code
    assert "col_pct_missing" in code
    assert "reasons=" in code


def test_yaml_to_python_runs_with_typed_codes(tmp_path):
    path = tmp_path / "t.parquet"
    pl.DataFrame(
        {"x": [1.0, float("inf"), float("-inf")], "d": [date(1900, 1, 1), date(2024, 1, 1), None]}
    ).write_parquet(path)
    yaml_str = f"""
tbl: {path}
steps:
  - col_missing_only_coded:
      columns: x
      allowed: []
      missing:
        reasons: {{.inf: too_high, -.inf: too_low}}
  - col_missing_only_coded:
      columns: d
      allowed: []
      missing:
        reasons: {{1900-01-01: not_asked}}
"""
    code = pb.yaml_to_python(yaml_str).removeprefix("```python\n").removesuffix("\n```")
    namespace = {}
    exec(code.replace("\n(\n", "\nvalidation = (\n"), namespace)

    expected = yaml_interrogate(yaml_str)
    assert expected.n_passed() == {1: 2, 2: 2}
    assert namespace["validation"].n_passed() == expected.n_passed()


def test_resolve_missing_direct_spec():
    """_resolve_missing returns a MissingSpec as-is."""
    from pointblank.yaml import YAMLValidator
    from pointblank.missing import MissingSpec

    validator = YAMLValidator()
    spec = MissingSpec(reasons={-99: "not_asked"})
    result = validator._resolve_missing(spec, {})
    assert result is spec


def test_resolve_missing_invalid_value():
    """_resolve_missing raises on invalid value types."""
    from pointblank.yaml import YAMLValidator

    validator = YAMLValidator()
    with pytest.raises(YAMLValidationError, match="Invalid 'missing' value"):
        validator._resolve_missing(42, {})
