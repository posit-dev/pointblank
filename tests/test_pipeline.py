from __future__ import annotations

import logging
import warnings
from pathlib import Path

import polars as pl
import pytest
import yaml

import pointblank as pb
from pointblank.contract import Contract, Step
from pointblank.pipeline import ContractViolationError, Pipeline, PipelineResult


# ─── Fixtures ────────────────────────────────────────────────────────────────────


@pytest.fixture
def raw_data():
    """Raw data for pipeline testing."""
    return pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "amount_cents": [10000, 20000, 15000, 30000, 25000],
            "status_code": [0, 1, 2, 1, 3],
            "currency": ["USD", "EUR", "GBP", "USD", "EUR"],
        }
    )


@pytest.fixture
def raw_data_with_issues():
    """Raw data that will fail source validation."""
    return pl.DataFrame(
        {
            "id": [1, None, 3, 4, 5],
            "amount_cents": [10000, -500, 15000, None, 25000],
            "status_code": [0, 1, 99, 1, 3],
        }
    )


@pytest.fixture
def source_contract():
    """A source contract."""
    return Contract(
        name="raw_orders",
        direction="source",
        schema=pb.Schema(id="Int64", amount_cents="Int64", status_code="Int64", currency="String"),
        steps=[
            Step("col_vals_not_null", columns=["id", "amount_cents"]),
            Step("col_vals_ge", columns="amount_cents", value=0),
        ],
        version="1.0.0",
    )


@pytest.fixture
def target_contract():
    """A target contract."""
    return Contract(
        name="clean_orders",
        direction="target",
        steps=[
            Step("col_vals_not_null", columns=["id", "amount", "currency"]),
            Step("col_vals_gt", columns="amount", value=0),
        ],
        version="1.0.0",
    )


@pytest.fixture
def transform_fn():
    """A transform function that converts cents to dollars."""

    def transform(df):
        return df.with_columns((pl.col("amount_cents") / 100).alias("amount")).drop("amount_cents")

    return transform


@pytest.fixture
def basic_pipeline(source_contract, target_contract):
    """A basic pipeline with source and target."""
    return Pipeline(source=source_contract, target=target_contract)


# ─── PipelineResult Tests ────────────────────────────────────────────────────────


class TestPipelineResult:
    """Tests for the PipelineResult class."""

    def test_empty_result(self):
        result = PipelineResult()
        assert result.source_validation is None
        assert result.target_validation is None
        assert result.transform_output is None
        # No validations means passed
        assert result.source_passed is True
        assert result.target_passed is True
        assert result.passed is True

    def test_repr(self):
        result = PipelineResult()
        r = repr(result)
        assert "PipelineResult" in r
        assert "passed=True" in r

    def test_get_report_empty(self):
        result = PipelineResult()
        report = result.get_report()
        assert "Pipeline Boundary Validation Results" in report
        assert "Overall: PASSED" in report

    def test_result_with_source_only(self, raw_data, source_contract):
        """Result with only source validation."""
        pipeline = Pipeline(source=source_contract)
        validation = pipeline.validate_source(raw_data)

        result = PipelineResult(source_validation=validation)
        assert result.source_passed is True
        assert result.target_passed is True  # No target = passes
        assert result.passed is True

    def test_result_with_failing_source(self, raw_data_with_issues):
        """Result with failing source validation."""
        contract = Contract(
            name="strict_source",
            direction="source",
            steps=[Step("col_vals_not_null", columns=["id", "amount_cents"])],
        )
        pipeline = Pipeline(source=contract)
        validation = pipeline.validate_source(raw_data_with_issues)

        result = PipelineResult(source_validation=validation)
        assert result.source_passed is False
        assert result.passed is False

    def test_get_report_full(self, raw_data, source_contract, target_contract, transform_fn):
        pipeline = Pipeline(source=source_contract, target=target_contract)
        result = pipeline.run(data=raw_data, transform=transform_fn)

        report = result.get_report()
        assert "Source Boundary: PASSED" in report
        assert "Target Boundary: PASSED" in report
        assert "Overall: PASSED" in report
        assert "Steps:" in report
        assert "Test units passed:" in report


# ─── Pipeline Creation Tests ─────────────────────────────────────────────────────


class TestPipelineCreation:
    """Tests for Pipeline instantiation."""

    def test_basic_creation(self, source_contract, target_contract):
        pipeline = Pipeline(source=source_contract, target=target_contract)
        assert pipeline.source is source_contract
        assert pipeline.target is target_contract
        assert pipeline.short_circuit is True

    def test_source_only(self, source_contract):
        pipeline = Pipeline(source=source_contract)
        assert pipeline.source is source_contract
        assert pipeline.target is None

    def test_target_only(self, target_contract):
        pipeline = Pipeline(target=target_contract)
        assert pipeline.source is None
        assert pipeline.target is target_contract

    def test_no_contracts_raises(self):
        with pytest.raises(ValueError, match="at least one"):
            Pipeline(source=None, target=None)

    def test_invalid_source_type(self):
        with pytest.raises(TypeError, match="must be a Contract"):
            Pipeline(source="not_a_contract")  # type: ignore

    def test_invalid_target_type(self):
        with pytest.raises(TypeError, match="must be a Contract"):
            Pipeline(target=42)  # type: ignore

    def test_with_thresholds(self, source_contract):
        pipeline = Pipeline(
            source=source_contract,
            thresholds=pb.Thresholds(warning=0.01, error=0.05),
        )
        assert pipeline.thresholds.warning == 0.01
        assert pipeline.thresholds.error == 0.05

    def test_with_label(self, source_contract):
        pipeline = Pipeline(source=source_contract, label="My Pipeline")
        assert pipeline.label == "My Pipeline"

    def test_short_circuit_false(self, source_contract, target_contract):
        pipeline = Pipeline(source=source_contract, target=target_contract, short_circuit=False)
        assert pipeline.short_circuit is False


# ─── Pipeline.validate_source() Tests ────────────────────────────────────────────


class TestPipelineValidateSource:
    """Tests for Pipeline.validate_source()."""

    def test_validate_source_passing(self, raw_data, basic_pipeline):
        result = basic_pipeline.validate_source(raw_data)
        assert result.all_passed()

    def test_validate_source_failing(self, raw_data_with_issues):
        contract = Contract(
            name="strict",
            direction="source",
            steps=[Step("col_vals_not_null", columns=["id", "amount_cents"])],
        )
        pipeline = Pipeline(source=contract)
        result = pipeline.validate_source(raw_data_with_issues)
        assert not result.all_passed()

    def test_validate_source_no_source_raises(self, raw_data, target_contract):
        pipeline = Pipeline(target=target_contract)
        with pytest.raises(ValueError, match="No source contract"):
            pipeline.validate_source(raw_data)

    def test_validate_source_on_violation_warn(self, raw_data_with_issues):
        contract = Contract(
            name="warn_source",
            direction="source",
            steps=[Step("col_vals_not_null", columns=["id"])],
            on_violation="warn",
        )
        pipeline = Pipeline(source=contract)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            pipeline.validate_source(raw_data_with_issues)
            assert len(w) == 1
            assert "violated" in str(w[0].message)

    def test_validate_source_on_violation_raise(self, raw_data_with_issues):
        contract = Contract(
            name="strict_source",
            direction="source",
            steps=[Step("col_vals_not_null", columns=["id"])],
            on_violation="raise",
        )
        pipeline = Pipeline(source=contract)
        with pytest.raises(RuntimeError, match="violated"):
            pipeline.validate_source(raw_data_with_issues)

    def test_validate_source_on_violation_log(self, raw_data_with_issues, caplog):
        contract = Contract(
            name="log_source",
            direction="source",
            steps=[Step("col_vals_not_null", columns=["id"])],
            on_violation="log",
        )
        pipeline = Pipeline(source=contract)
        with caplog.at_level(logging.WARNING, logger="pointblank.contract"):
            pipeline.validate_source(raw_data_with_issues)
        assert "violated" in caplog.text


# ─── Pipeline.validate_target() Tests ────────────────────────────────────────────


class TestPipelineValidateTarget:
    """Tests for Pipeline.validate_target()."""

    def test_validate_target_passing(self, raw_data, target_contract, transform_fn):
        pipeline = Pipeline(target=target_contract)
        clean_data = transform_fn(raw_data)
        result = pipeline.validate_target(clean_data)
        assert result.all_passed()

    def test_validate_target_failing(self, target_contract):
        # Data that fails target contract (missing values)
        bad_data = pl.DataFrame(
            {
                "id": [1, 2, None],
                "amount": [100.0, -5.0, 50.0],
                "currency": ["USD", "EUR", None],
            }
        )
        pipeline = Pipeline(target=target_contract)
        result = pipeline.validate_target(bad_data)
        assert not result.all_passed()

    def test_validate_target_no_target_raises(self, raw_data, source_contract):
        pipeline = Pipeline(source=source_contract)
        with pytest.raises(ValueError, match="No target contract"):
            pipeline.validate_target(raw_data)

    def test_validate_target_on_violation_raise(self, target_contract):
        target_contract.on_violation = "raise"
        pipeline = Pipeline(target=target_contract)
        bad_data = pl.DataFrame(
            {
                "id": [1, None],
                "amount": [100.0, -5.0],
                "currency": ["USD", None],
            }
        )
        with pytest.raises(RuntimeError, match="violated"):
            pipeline.validate_target(bad_data)


# ─── Pipeline.run() Tests ────────────────────────────────────────────────────────


class TestPipelineRun:
    """Tests for Pipeline.run()."""

    def test_run_all_pass(self, raw_data, basic_pipeline, transform_fn):
        result = basic_pipeline.run(data=raw_data, transform=transform_fn)
        assert result.source_passed is True
        assert result.target_passed is True
        assert result.passed is True
        assert result.transform_output is not None
        assert result.source_validation is not None
        assert result.target_validation is not None

    def test_run_source_fails_short_circuit(self, raw_data_with_issues, target_contract):
        """When source fails and short_circuit=True, transform and target are skipped."""
        source = Contract(
            name="strict_source",
            direction="source",
            steps=[Step("col_vals_not_null", columns=["id", "amount_cents"])],
            on_violation="warn",  # Don't raise, just warn
        )
        pipeline = Pipeline(source=source, target=target_contract, short_circuit=True)

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = pipeline.run(
                data=raw_data_with_issues,
                transform=lambda df: df,  # Shouldn't be called
            )

        assert result.source_passed is False
        assert result.target_validation is None  # Skipped
        assert result.transform_output is None  # Skipped
        assert result.passed is False

    def test_run_source_fails_no_short_circuit(self, raw_data_with_issues):
        """When short_circuit=False, target is still validated even if source fails."""
        source = Contract(
            name="lenient_source",
            direction="source",
            steps=[Step("col_vals_not_null", columns=["id"])],
            on_violation="warn",
        )
        target = Contract(
            name="lenient_target",
            direction="target",
            steps=[Step("col_vals_not_null", columns=["id"])],
            on_violation="warn",
        )
        pipeline = Pipeline(source=source, target=target, short_circuit=False)

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = pipeline.run(
                data=raw_data_with_issues,
                transform=lambda df: df,
            )

        assert result.source_passed is False
        assert result.target_validation is not None  # NOT skipped
        assert result.transform_output is not None

    def test_run_target_fails(self, raw_data, source_contract, transform_fn):
        """Target fails but source passes."""
        # Target contract that's impossible to satisfy
        target = Contract(
            name="impossible_target",
            direction="target",
            steps=[Step("col_vals_gt", columns="amount", value=999999)],
            on_violation="warn",
        )
        pipeline = Pipeline(source=source_contract, target=target)

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = pipeline.run(data=raw_data, transform=transform_fn)

        assert result.source_passed is True
        assert result.target_passed is False
        assert result.passed is False
        assert result.transform_output is not None

    def test_run_source_only_pipeline(self, raw_data):
        source = Contract(
            name="source_only",
            direction="source",
            steps=[Step("col_vals_not_null", columns=["id"])],
        )
        pipeline = Pipeline(source=source)
        result = pipeline.run(data=raw_data, transform=lambda df: df)
        assert result.source_passed is True
        assert result.target_validation is None
        assert result.passed is True

    def test_run_target_only_pipeline(self, raw_data, transform_fn):
        target = Contract(
            name="target_only",
            direction="target",
            steps=[Step("col_vals_gt", columns="amount", value=0)],
        )
        pipeline = Pipeline(target=target)
        result = pipeline.run(data=raw_data, transform=transform_fn)
        assert result.source_validation is None
        assert result.target_passed is True
        assert result.passed is True

    def test_run_transform_receives_original_data(self, raw_data, source_contract):
        """Verify the transform gets the original data."""
        received_data = []

        def capture_transform(df):
            received_data.append(df)
            return df

        pipeline = Pipeline(source=source_contract)
        pipeline.run(data=raw_data, transform=capture_transform)

        assert len(received_data) == 1
        assert received_data[0].equals(raw_data)

    def test_run_with_on_violation_raise_source(self, raw_data_with_issues, target_contract):
        """on_violation=raise in source with short_circuit raises before the transform."""
        source = Contract(
            name="strict_source",
            direction="source",
            steps=[Step("col_vals_not_null", columns=["id"])],
            on_violation="raise",
        )
        pipeline = Pipeline(source=source, target=target_contract, short_circuit=True)
        calls = []

        with pytest.raises(ContractViolationError, match="strict_source") as exc_info:
            pipeline.run(data=raw_data_with_issues, transform=lambda df: calls.append(df) or df)

        result = exc_info.value.result
        assert calls == []
        assert result.source_passed is False
        assert result.target_validation is None
        assert result.transform_output is None


# ─── Raise Mode Tests ────────────────────────────────────────────────────────────


def _strict(contract: Contract) -> Contract:
    contract.on_violation = "raise"
    return contract


class TestPipelineRaise:
    """Tests for on_violation="raise" in run(), validate_source() and validate_target()."""

    def test_error_is_exported_runtime_error(self):
        assert pb.ContractViolationError is ContractViolationError
        assert issubclass(ContractViolationError, RuntimeError)

    def test_run_source_raise_short_circuit_attributes(self, raw_data_with_issues, source_contract):
        source = _strict(source_contract)
        pipeline = Pipeline(source=source)

        with pytest.raises(ContractViolationError) as exc_info:
            pipeline.run(data=raw_data_with_issues, transform=lambda df: df)

        error = exc_info.value
        assert (
            str(error) == "Contract 'raw_orders' (source) violated: validation has failing steps."
        )
        assert error.contract is source
        assert error.validation is error.result.source_validation
        assert error.validation.all_passed() is False

    def test_run_source_raise_without_short_circuit_finishes_run(
        self, raw_data_with_issues, source_contract
    ):
        target = Contract(
            name="out",
            direction="target",
            steps=[Step("col_vals_gt", columns="status_code", value=-1)],
        )
        pipeline = Pipeline(source=_strict(source_contract), target=target, short_circuit=False)

        with pytest.raises(ContractViolationError, match="raw_orders") as exc_info:
            pipeline.run(data=raw_data_with_issues, transform=lambda df: df)

        result = exc_info.value.result
        assert result.source_passed is False
        assert result.transform_output is not None
        assert result.target_validation is not None
        assert result.target_passed is True

    def test_run_both_raise_without_short_circuit_reports_source(
        self, raw_data_with_issues, source_contract
    ):
        target = Contract(
            name="out",
            direction="target",
            steps=[Step("col_vals_gt", columns="status_code", value=50)],
            on_violation="raise",
        )
        pipeline = Pipeline(source=_strict(source_contract), target=target, short_circuit=False)

        with pytest.raises(ContractViolationError) as exc_info:
            pipeline.run(data=raw_data_with_issues, transform=lambda df: df)

        error = exc_info.value
        assert error.contract.name == "raw_orders"
        assert error.result.target_passed is False

    def test_run_warn_source_and_raise_target(self, raw_data_with_issues, source_contract):
        target = Contract(
            name="out",
            direction="target",
            steps=[Step("col_vals_gt", columns="status_code", value=50)],
            on_violation="raise",
        )
        pipeline = Pipeline(source=source_contract, target=target, short_circuit=False)

        with pytest.warns(UserWarning, match="raw_orders"):
            with pytest.raises(ContractViolationError, match="out") as exc_info:
                pipeline.run(data=raw_data_with_issues, transform=lambda df: df)

        assert exc_info.value.contract is target

    def test_run_raise_contracts_that_pass_return_result(
        self, raw_data, source_contract, target_contract, transform_fn
    ):
        pipeline = Pipeline(source=_strict(source_contract), target=_strict(target_contract))

        result = pipeline.run(data=raw_data, transform=transform_fn)

        assert result.passed is True

    def test_validate_source_and_target_errors_have_no_result(
        self, raw_data_with_issues, source_contract
    ):
        source = _strict(source_contract)
        target = Contract(
            name="out",
            direction="target",
            steps=[Step("col_vals_gt", columns="status_code", value=50)],
            on_violation="raise",
        )
        pipeline = Pipeline(source=source, target=target)

        with pytest.raises(ContractViolationError) as exc_info:
            pipeline.validate_source(raw_data_with_issues)
        assert exc_info.value.contract is source
        assert exc_info.value.validation.all_passed() is False
        assert exc_info.value.result is None

        with pytest.raises(ContractViolationError) as exc_info:
            pipeline.validate_target(raw_data_with_issues)
        assert exc_info.value.contract is target
        assert exc_info.value.result is None


# ─── Pipeline Threshold Override Tests ───────────────────────────────────────────


class TestPipelineThresholdOverride:
    """Tests for pipeline-level threshold overriding contract-level thresholds."""

    def test_pipeline_thresholds_override_contract(self, raw_data):
        contract = Contract(
            name="with_thresh",
            direction="source",
            steps=[Step("col_vals_gt", columns="amount_cents", value=0)],
            thresholds=pb.Thresholds(warning=0.001),  # Contract threshold
        )
        pipeline = Pipeline(
            source=contract,
            thresholds=pb.Thresholds(warning=0.5),  # Pipeline overrides
        )
        result = pipeline.validate_source(raw_data)
        assert result.all_passed()

    def test_contract_thresholds_used_when_no_pipeline_override(self, raw_data):
        contract = Contract(
            name="with_thresh",
            direction="source",
            steps=[Step("col_vals_gt", columns="amount_cents", value=0)],
            thresholds=pb.Thresholds(warning=0.001),
        )
        pipeline = Pipeline(source=contract)  # No pipeline thresholds
        result = pipeline.validate_source(raw_data)
        assert result.all_passed()


# ─── Pipeline YAML Tests ─────────────────────────────────────────────────────────


class TestPipelineYAML:
    """Tests for Pipeline YAML serialization/deserialization."""

    def test_to_yaml_basic(self, basic_pipeline):
        yaml_str = basic_pipeline.to_yaml()
        assert "pipeline:" in yaml_str
        assert "source:" in yaml_str
        assert "target:" in yaml_str

    def test_to_yaml_file(self, basic_pipeline, tmp_path):
        path = str(tmp_path / "pipeline.yaml")
        basic_pipeline.to_yaml(path)
        assert Path(path).exists()

    def test_from_yaml(self, basic_pipeline, tmp_path):
        path = str(tmp_path / "pipeline.yaml")
        basic_pipeline.to_yaml(path)
        loaded = Pipeline.from_yaml(path)
        assert loaded.source.name == basic_pipeline.source.name
        assert loaded.target.name == basic_pipeline.target.name

    def test_from_yaml_not_found(self):
        with pytest.raises(FileNotFoundError):
            Pipeline.from_yaml("/nonexistent/pipeline.yaml")

    def test_from_yaml_empty(self, tmp_path):
        path = str(tmp_path / "empty.yaml")
        Path(path).write_text("")
        with pytest.raises(ValueError, match="empty"):
            Pipeline.from_yaml(path)

    def test_to_dict_with_label_and_thresholds(self, source_contract, target_contract):
        pipeline = Pipeline(
            source=source_contract,
            target=target_contract,
            label="Test Pipeline",
            thresholds=pb.Thresholds(warning=0.01, error=0.05),
        )
        d = pipeline.to_dict()
        assert d["pipeline"]["label"] == "Test Pipeline"
        assert d["pipeline"]["thresholds"]["warning"] == 0.01
        assert d["source"]["name"] == "raw_orders"
        assert d["target"]["name"] == "clean_orders"

    def test_to_dict_short_circuit_false(self, source_contract):
        pipeline = Pipeline(source=source_contract, short_circuit=False)
        d = pipeline.to_dict()
        assert d["pipeline"]["short_circuit"] is False

    def test_to_dict_short_circuit_true_omitted(self, source_contract):
        pipeline = Pipeline(source=source_contract, short_circuit=True)
        d = pipeline.to_dict()
        assert "short_circuit" not in d["pipeline"]

    def test_round_trip_yaml(self, tmp_path, source_contract, target_contract):
        """Full YAML round trip."""
        pipeline = Pipeline(
            source=source_contract,
            target=target_contract,
            label="Round Trip Test",
            thresholds=pb.Thresholds(warning=0.01),
            short_circuit=False,
        )
        path = str(tmp_path / "round_trip.yaml")
        pipeline.to_yaml(path)
        loaded = Pipeline.from_yaml(path)

        assert loaded.label == "Round Trip Test"
        assert loaded.thresholds.warning == 0.01
        assert loaded.short_circuit is False
        assert loaded.source.name == "raw_orders"
        assert loaded.target.name == "clean_orders"

    def test_from_dict_defaults_direction(self):
        """Pipeline.from_dict should default source/target direction."""
        d = {
            "pipeline": {},
            "source": {"name": "src", "steps": []},
            "target": {"name": "tgt", "steps": []},
        }
        pipeline = Pipeline.from_dict(d)
        assert pipeline.source.direction == "source"
        assert pipeline.target.direction == "target"

    def test_from_dict_leaves_its_input_unchanged(self):
        """Pipeline.from_dict should not add the direction to the dictionary passed in."""
        d = {
            "pipeline": {},
            "source": {"name": "src", "steps": []},
            "target": {"name": "tgt", "steps": []},
        }
        Pipeline.from_dict(d)
        assert d["source"] == {"name": "src", "steps": []}
        assert d["target"] == {"name": "tgt", "steps": []}


# ─── Pipeline repr Tests ─────────────────────────────────────────────────────────


class TestPipelineRepr:
    """Tests for Pipeline __repr__."""

    def test_repr_basic(self, basic_pipeline):
        r = repr(basic_pipeline)
        assert "Pipeline(" in r
        assert "raw_orders" in r
        assert "clean_orders" in r

    def test_repr_with_label(self, source_contract):
        pipeline = Pipeline(source=source_contract, label="My Pipeline")
        r = repr(pipeline)
        assert "My Pipeline" in r


# ─── Integration Tests ───────────────────────────────────────────────────────────


class TestPipelineIntegration:
    """Integration tests that test the full pipeline lifecycle."""

    def test_full_pipeline_with_schema(self):
        """Full pipeline with schema + steps at both boundaries."""
        raw = pl.DataFrame(
            {
                "order_id": ["A001", "A002", "A003"],
                "amount_cents": [1500, 2500, 900],
                "currency": ["USD", "EUR", "USD"],
            }
        )

        source = Contract(
            name="raw_orders",
            direction="source",
            schema=pb.Schema(order_id="String", amount_cents="Int64", currency="String"),
            steps=[
                Step("col_vals_not_null", columns=["order_id", "amount_cents"]),
                Step("col_vals_ge", columns="amount_cents", value=0),
                Step("col_vals_in_set", columns="currency", set=["USD", "EUR", "GBP"]),
            ],
        )

        target = Contract(
            name="clean_orders",
            direction="target",
            schema=pb.Schema(order_id="String", currency="String", amount="Float64"),
            steps=[
                Step("col_vals_not_null", columns=["order_id", "amount"]),
                Step("col_vals_gt", columns="amount", value=0),
                Step("rows_distinct", columns_subset=["order_id"]),
            ],
        )

        def transform(df):
            return df.with_columns((pl.col("amount_cents") / 100).alias("amount")).drop(
                "amount_cents"
            )

        pipeline = Pipeline(source=source, target=target)
        result = pipeline.run(data=raw, transform=transform)

        assert result.passed is True
        assert result.source_passed is True
        assert result.target_passed is True
        assert "amount" in result.transform_output.columns
        assert "amount_cents" not in result.transform_output.columns

    def test_pipeline_detects_transform_bug(self):
        """Pipeline catches when a transform introduces data quality issues."""
        raw = pl.DataFrame(
            {
                "id": [1, 2, 3],
                "value": [100, 200, 300],
            }
        )

        source = Contract(
            name="input",
            direction="source",
            steps=[Step("col_vals_not_null", columns=["id", "value"])],
        )

        target = Contract(
            name="output",
            direction="target",
            steps=[
                Step("col_vals_not_null", columns=["id", "value", "computed"]),
                Step("col_vals_gt", columns="computed", value=0),
            ],
            on_violation="warn",
        )

        def buggy_transform(df):
            # Bug: introduces a null in 'computed' column
            return df.with_columns(
                pl.when(pl.col("id") == 2)
                .then(None)
                .otherwise(pl.col("value") * 2)
                .alias("computed")
            )

        pipeline = Pipeline(source=source, target=target)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = pipeline.run(data=raw, transform=buggy_transform)

        assert result.source_passed is True
        assert result.target_passed is False
        assert result.passed is False

    def test_pipeline_from_yaml_and_run(self, tmp_path):
        """Load pipeline from YAML and run it."""
        yaml_content = {
            "pipeline": {"label": "YAML Pipeline"},
            "source": {
                "name": "yaml_source",
                "steps": [{"col_vals_not_null": {"columns": ["x", "y"]}}],
            },
            "target": {
                "name": "yaml_target",
                "steps": [{"col_vals_gt": {"columns": "z", "value": 0}}],
            },
        }
        path = str(tmp_path / "pipeline.yaml")
        with open(path, "w") as f:
            yaml.dump(yaml_content, f)

        pipeline = Pipeline.from_yaml(path)
        data = pl.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})

        def transform(df):
            return df.with_columns((pl.col("x") + pl.col("y")).alias("z"))

        result = pipeline.run(data=data, transform=transform)
        assert result.passed is True

    def test_pipeline_idempotent_multiple_runs(self, raw_data, basic_pipeline, transform_fn):
        """Running the same pipeline multiple times should give same results."""
        result1 = basic_pipeline.run(data=raw_data, transform=transform_fn)
        result2 = basic_pipeline.run(data=raw_data, transform=transform_fn)
        assert result1.passed == result2.passed
        assert result1.source_passed == result2.source_passed
        assert result1.target_passed == result2.target_passed

    def test_pipeline_with_pandas(self):
        """Pipeline works with Pandas DataFrames."""
        import pandas as pd

        raw = pd.DataFrame(
            {
                "id": [1, 2, 3],
                "value": [100.0, 200.0, 300.0],
            }
        )

        source = Contract(
            name="pandas_source",
            direction="source",
            steps=[Step("col_vals_not_null", columns=["id", "value"])],
        )

        target = Contract(
            name="pandas_target",
            direction="target",
            steps=[Step("col_vals_gt", columns="doubled", value=0)],
        )

        def transform(df):
            df = df.copy()
            df["doubled"] = df["value"] * 2
            return df

        pipeline = Pipeline(source=source, target=target)
        result = pipeline.run(data=raw, transform=transform)
        assert result.passed is True


# ─── Edge Case Coverage Tests ────────────────────────────────────────────────────


class TestPipelineEdgeCases:
    """Tests for edge-case branches not exercised by main test classes."""

    def test_check_passed_without_all_passed_method(self):
        """_check_passed falls back to True when validation lacks all_passed."""

        class FakeValidation:
            pass  # no all_passed method

        result = PipelineResult(source_validation=FakeValidation())  # type: ignore
        assert result.source_passed is True

    def test_append_validation_summary_exception_path(self):
        """_append_validation_summary catches exceptions gracefully."""
        from pointblank.pipeline import _append_validation_summary

        class BrokenValidation:
            @property
            def validation_info(self):
                raise RuntimeError("simulated failure")

        lines: list[str] = []
        _append_validation_summary(lines, BrokenValidation())  # type: ignore
        assert any("unable" in line for line in lines)

    def test_run_target_on_violation_raise(self, raw_data, source_contract, transform_fn):
        """run() raises for a target with on_violation='raise', keeping the result."""
        target = Contract(
            name="strict_target",
            direction="target",
            steps=[Step("col_vals_gt", columns="amount", value=999999)],
            on_violation="raise",
        )
        pipeline = Pipeline(source=source_contract, target=target)

        with pytest.raises(ContractViolationError, match="strict_target") as exc_info:
            pipeline.run(data=raw_data, transform=transform_fn)

        result = exc_info.value.result
        assert result.source_passed is True
        assert result.target_passed is False
        assert result.transform_output is not None

    def test_conjointly_steps(self, raw_data, transform_fn):
        """A `conjointly` step's `exprs=` are given to `conjointly()` positionally."""
        source = Contract(
            name="raw_orders",
            direction="source",
            steps=[
                Step(
                    "conjointly",
                    exprs=[
                        lambda df: pl.col("id") > 0,
                        lambda df: pl.col("amount_cents") > 0,
                    ],
                )
            ],
        )
        target = Contract(
            name="clean_orders",
            direction="target",
            steps=[
                Step(
                    "conjointly",
                    exprs=[lambda df: pl.col("amount") > 150],
                    brief="Large amounts",
                )
            ],
        )
        result = Pipeline(source=source, target=target).run(data=raw_data, transform=transform_fn)

        source_info = result.source_validation.validation_info[0]
        assert source_info.assertion_type == "conjointly"
        assert source_info.eval_error is not True
        assert result.source_passed is True

        target_info = result.target_validation.validation_info[0]
        assert target_info.assertion_type == "conjointly"
        assert target_info.brief == "Large amounts"
        assert target_info.n_failed == 2
        assert result.target_passed is False


# ─── Additional Coverage Tests ───────────────────────────────────────────────────


class TestPipelineResultTargetValidation:
    def test_target_passed_with_real_validation(self, raw_data, source_contract, transform_fn):
        target = Contract(
            name="clean",
            direction="target",
            steps=[Step("col_vals_not_null", columns="id")],
        )
        target_data = transform_fn(raw_data)
        target_pipeline = Pipeline(target=target)
        validation = target_pipeline.validate_target(target_data)
        result = PipelineResult(target_validation=validation)
        assert result.target_passed is True
        assert result.source_passed is True
        assert result.passed is True

    def test_target_passed_false_with_failing_validation(self, raw_data, transform_fn):
        target = Contract(
            name="impossible",
            direction="target",
            steps=[Step("col_vals_gt", columns="amount_cents", value=999999)],
        )
        target_pipeline = Pipeline(target=target)
        validation = target_pipeline.validate_target(raw_data)
        result = PipelineResult(target_validation=validation)
        assert result.target_passed is False
        assert result.passed is False

    def test_get_report_target_only(self, raw_data, transform_fn):
        target = Contract(
            name="clean_target",
            direction="target",
            steps=[Step("col_vals_not_null", columns="id")],
        )
        target_data = transform_fn(raw_data)
        target_pipeline = Pipeline(target=target)
        validation = target_pipeline.validate_target(target_data)
        result = PipelineResult(target_validation=validation)
        report = result.get_report()
        assert "Target Boundary" in report
        assert "Source Boundary" not in report
        assert "Overall" in report

    def test_repr_with_source_validation(self, raw_data, source_contract):
        pipeline = Pipeline(source=source_contract)
        validation = pipeline.validate_source(raw_data)
        result = PipelineResult(source_validation=validation)
        text = repr(result)
        assert "validated" in text
        assert "PipelineResult" in text

    def test_repr_with_both_validations(
        self, raw_data, source_contract, target_contract, transform_fn
    ):
        pipeline = Pipeline(source=source_contract, target=target_contract)
        result = pipeline.run(data=raw_data, transform=transform_fn)
        text = repr(result)
        assert "validated" in text
        assert "passed=True" in text

    def test_result_transform_output_stored(self, raw_data, source_contract, transform_fn):
        pipeline = Pipeline(source=source_contract)
        result = pipeline.run(data=raw_data, transform=transform_fn)
        assert result.transform_output is not None


class TestAppendValidationSummaryBranches:
    def test_no_validation_info_attr(self):
        from pointblank.pipeline import _append_validation_summary

        class NoInfoValidation:
            def n_passed(self):
                return {0: 3, 1: 2}

            def n_failed(self):
                return {0: 0, 1: 1}

        lines: list[str] = []
        _append_validation_summary(lines, NoInfoValidation())  # type: ignore
        assert any("Steps: 0" in line for line in lines)
        assert any("Test units passed" in line for line in lines)

    def test_no_n_passed_attr(self):
        from pointblank.pipeline import _append_validation_summary

        class NoPassedValidation:
            @property
            def validation_info(self):
                return [1, 2, 3]

        lines: list[str] = []
        _append_validation_summary(lines, NoPassedValidation())  # type: ignore
        assert any("Steps: 3" in line for line in lines)
        assert any("Test units passed: 0" in line for line in lines)
        assert any("Test units failed: 0" in line for line in lines)

    def test_non_dict_n_passed(self):
        from pointblank.pipeline import _append_validation_summary

        class NonDictValidation:
            @property
            def validation_info(self):
                return []

            def n_passed(self):
                return 42

            def n_failed(self):
                return 0

        lines: list[str] = []
        _append_validation_summary(lines, NonDictValidation())  # type: ignore
        assert any("Test units passed: 0" in line for line in lines)

    def test_summary_with_mixed_attrs(self):
        from pointblank.pipeline import _append_validation_summary

        class PartialValidation:
            @property
            def validation_info(self):
                return {"step1": "ok", "step2": "fail"}

            def n_passed(self):
                return {0: 10, 1: 5}

        lines: list[str] = []
        _append_validation_summary(lines, PartialValidation())  # type: ignore
        assert any("Steps: 2" in line for line in lines)
        assert any("Test units passed: 15" in line for line in lines)


class TestPipelineFieldsAreChecked:
    def test_threshold_shorthands(self, source_contract):
        pipeline = Pipeline(source=source_contract, thresholds=0.1)
        assert pipeline.thresholds == pb.Thresholds(warning=0.1)

        pipeline = Pipeline.from_dict(
            {"pipeline": {"thresholds": [1, 2]}, "source": source_contract.to_dict()}
        )
        assert pipeline.thresholds == pb.Thresholds(warning=1, error=2)

    def test_setting_types(self, source_contract):
        with pytest.raises(TypeError, match="short_circuit"):
            Pipeline(source=source_contract, short_circuit="false")
        with pytest.raises(TypeError, match="label"):
            Pipeline(source=source_contract, label=3)
        with pytest.raises(TypeError, match="actions"):
            Pipeline(source=source_contract, actions={"warning": print})

    def test_unknown_fields_raise(self, source_contract):
        with pytest.raises(ValueError, match="'sources'"):
            Pipeline.from_dict({"sources": source_contract.to_dict()})
        with pytest.raises(ValueError, match="'short-circuit'"):
            Pipeline.from_dict(
                {"pipeline": {"short-circuit": False}, "source": source_contract.to_dict()}
            )

    def test_empty_pipeline_entry(self, source_contract):
        text = yaml.safe_dump({"source": source_contract.to_dict()})
        pipeline = Pipeline.from_dict(yaml.safe_load("pipeline:\n" + text))
        assert pipeline.short_circuit is True

    def test_transform_that_returns_none(self, source_contract, target_contract, raw_data):
        pipeline = Pipeline(source=source_contract, target=target_contract)
        with pytest.raises(TypeError, match="returned `None`"):
            pipeline.run(raw_data, transform=lambda df: None)

    def test_violation_error_can_be_pickled(self, raw_data_with_issues, source_contract):
        import pickle

        pipeline = Pipeline(source=_strict(source_contract))
        with pytest.raises(ContractViolationError) as info:
            pipeline.run(raw_data_with_issues, transform=lambda df: df)

        error = pickle.loads(pickle.dumps(info.value))
        assert str(error) == str(info.value)
        assert error.contract.name == source_contract.name
        assert error.result.source_passed is False
