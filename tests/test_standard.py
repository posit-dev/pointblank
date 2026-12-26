import re
import warnings

import polars as pl
import pytest
from great_tables import GT

import pointblank as pb
from pointblank.standard import _TableRef


EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.\w+$"


def _email_standard(**kwargs):
    return pb.Standard(
        name="email-fields",
        version="1.0.0",
        owner="data-governance",
        consumers=["analytics"],
        steps=[
            pb.Step("col_vals_not_null", columns=pb.matches("email")),
            pb.Step("col_vals_regex", columns=pb.matches("email"), pattern=EMAIL_PATTERN),
        ],
        thresholds=pb.Thresholds(warning=1, error=0.2),
        **kwargs,
    )


@pytest.fixture
def tables():
    return {
        "customers": pl.DataFrame(
            {
                "customer_id": [1, 2, 3],
                "email": ["ana@example.com", "bo@example.org", "cy@example.net"],
            }
        ),
        "orders": pl.DataFrame(
            {
                "order_id": [10, 11, 12, 13],
                "customer_email": ["ana@example.com", None, "bo@example", "cy@example.net"],
                "billing_email": ["ana@example.com"] * 4,
            }
        ),
        "products": pl.DataFrame({"sku": ["A-1", "B-2"], "price": [9.99, 24.50]}),
    }


@pytest.fixture
def con():
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    con.raw_sql("CREATE SCHEMA marts")
    con.create_table("raw_events", pl.DataFrame({"event_id": [1, 1, 2]}))
    con.create_table("dim_regions", pl.DataFrame({"region_id": [1, 2]}))
    con.create_table(
        "dim_customers",
        pl.DataFrame({"customer_id": [1, 2, 3], "region": ["EU", "US", None]}),
        database="marts",
    )
    con.create_table(
        "dim_products",
        pl.DataFrame({"product_id": [10, 11], "category": ["toys", "books"]}),
        database="marts",
    )
    con.create_table(
        "fct_sales",
        pl.DataFrame({"customer_id": [1, 2, 2], "product_id": [10, 10, 11]}),
        database="marts",
    )
    return con


def _names(selector, refs):
    return [name for name, schema in refs if selector._matches(name, schema)]


# ─── Table selectors ────────────────────────────────────────────────────────────

REFS = [
    ("stg_orders", None),
    ("STG_Customers", None),
    ("orders_fact", "marts"),
    ("customers_dim", "marts"),
    ("tmp_customers", "scratch"),
]


def test_name_selectors():
    assert _names(pb.tbl_starts_with("stg_"), REFS) == ["stg_orders", "STG_Customers"]
    assert _names(pb.tbl_starts_with("stg_", case_sensitive=True), REFS) == ["stg_orders"]
    assert _names(pb.tbl_ends_with("_DIM"), REFS) == ["customers_dim"]
    assert _names(pb.tbl_ends_with("_DIM", case_sensitive=True), REFS) == []
    assert _names(pb.tbl_contains("customers"), REFS) == [
        "STG_Customers",
        "customers_dim",
        "tmp_customers",
    ]
    assert _names(pb.tbl_contains("Customers", case_sensitive=True), REFS) == ["STG_Customers"]
    assert _names(pb.tbl_matches(r"^(stg|tmp)_"), REFS) == [
        "stg_orders",
        "STG_Customers",
        "tmp_customers",
    ]
    assert _names(pb.tbl_matches(r"^stg_", case_sensitive=True), REFS) == ["stg_orders"]
    assert len(_names(pb.tbl_everything(), REFS)) == 5


def test_name_selectors_fold_case():
    # Matching ignores case as `str.casefold()` does, so that "ß" matches "SS" (`str.lower()`
    # keeps "ß" and makes "SS" "ss")
    refs = [("Straße_Daten", None), ("STRASSE_DATEN", None), ("Kunden", None)]
    both = ["Straße_Daten", "STRASSE_DATEN"]

    assert _names(pb.tbl_starts_with("strasse"), refs) == both
    assert _names(pb.tbl_starts_with("STRASSE", case_sensitive=True), refs) == ["STRASSE_DATEN"]
    assert _names(pb.tbl_ends_with("ße_daten"), refs) == both
    assert _names(pb.tbl_contains("straße"), refs) == both


def test_in_schema_and_composition():
    assert _names(pb.in_schema("marts"), REFS) == ["orders_fact", "customers_dim"]
    assert _names(pb.in_schema("marts") & pb.tbl_contains("customers"), REFS) == ["customers_dim"]
    assert _names(pb.tbl_starts_with("stg_") | pb.in_schema("scratch"), REFS) == [
        "stg_orders",
        "STG_Customers",
        "tmp_customers",
    ]
    assert _names(pb.tbl_everything() - pb.in_schema("marts"), REFS) == [
        "stg_orders",
        "STG_Customers",
        "tmp_customers",
    ]
    assert _names(~pb.tbl_contains("customers"), REFS) == ["stg_orders", "orders_fact"]

    # The schemas named anywhere in a selector are listed for a database
    selector = (pb.in_schema("marts") | ~pb.in_schema("scratch")) - pb.tbl_matches("x")
    assert selector._schemas() == {"marts", "scratch"}
    assert pb.tbl_starts_with("a")._schemas() == set()


def test_selector_reprs():
    assert repr(pb.tbl_matches("customer_.*")) == "tbl_matches('customer_.*')"
    assert repr(pb.tbl_everything()) == "tbl_everything()"
    selector = (pb.in_schema("marts") & pb.tbl_starts_with("dim_")) | ~pb.tbl_ends_with("_tmp")
    assert repr(selector) == (
        "(in_schema('marts') & tbl_starts_with('dim_')) | ~tbl_ends_with('_tmp')"
    )
    assert repr(pb.tbl_contains("a") - pb.tbl_contains("b")) == (
        "tbl_contains('a') - tbl_contains('b')"
    )


def test_selector_errors():
    with pytest.raises(ValueError, match="valid regular expression"):
        pb.tbl_matches("(")
    with pytest.raises(TypeError, match="`pattern=` of `tbl_matches\\(\\)`"):
        pb.tbl_matches(3)
    with pytest.raises(TypeError, match="`text=` of `tbl_starts_with\\(\\)`"):
        pb.tbl_starts_with(None)
    with pytest.raises(TypeError, match="`schema=` of `in_schema\\(\\)`"):
        pb.in_schema(["marts"])
    with pytest.raises(TypeError, match="other table selectors"):
        pb.tbl_starts_with("a") & pb.starts_with("a")
    with pytest.raises(TypeError, match="other table selectors"):
        pb.tbl_starts_with("a") | "b"


# ─── Standard ───────────────────────────────────────────────────────────────────


def test_standard_construction_errors():
    with pytest.raises(ValueError, match="non-empty string"):
        pb.Standard(name="", steps=[])
    with pytest.raises(TypeError, match="list of Step objects"):
        pb.Standard(name="s", steps=pb.Step("rows_distinct"))
    with pytest.raises(TypeError, match="got dict at index 1"):
        pb.Standard(name="s", steps=[pb.Step("rows_distinct"), {"rows_distinct": {}}])
    for method in ("interrogate", "get_tabular_report", "_evaluate_column_exprs", "nope"):
        with pytest.raises(ValueError, match="isn't a validation method"):
            pb.Standard(name="s", steps=[pb.Step(method)])
    with pytest.raises(TypeError, match="table selector"):
        pb.Standard(name="s", steps=[], applies_to="customers")
    with pytest.raises(TypeError, match="table selector"):
        pb.Standard(name="s", steps=[]).find_tables({}, applies_to=pb.matches("a"))


def test_standard_accepts_any_validation_method_and_steps_object():
    steps = (
        pb.Steps()
        .col_vals_gt(columns="a", value=0)
        .col_schema_match(schema=pb.Schema(columns=[("a", "Int64")]))
        .conjointly(lambda df: pl.col("a") > 0)
        .col_count_match(count=1)
    )
    standard = pb.Standard(name="s", steps=steps)
    assert isinstance(standard.steps, list)
    assert [step.method for step in standard.steps] == [
        "col_vals_gt",
        "col_schema_match",
        "conjointly",
        "col_count_match",
    ]
    validation = standard.validate(pl.DataFrame({"a": [1, 2]}))
    assert validation.all_passed()
    assert len(validation.validation_info) == 4


def test_standard_repr():
    assert repr(_email_standard()) == (
        "Standard(name='email-fields', version='1.0.0', steps=2, applies_to=tbl_everything())"
    )
    standard = pb.Standard(name="s", steps=[], applies_to=pb.in_schema("marts"))
    assert repr(standard) == "Standard(name='s', steps=0, applies_to=in_schema('marts'))"


def test_to_validate(tables):
    validation = _email_standard().to_validate(tables["orders"], tbl_name="orders")
    assert isinstance(validation, pb.Validate)
    assert validation.time_end is None
    assert validation.tbl_name == "orders"
    assert validation.label == "Standard: email-fields v1.0.0"
    assert validation.owner == "data-governance"
    assert validation.consumers == ["analytics"]
    assert validation.version == "1.0.0"
    assert validation.thresholds.warning == 1
    assert len(validation.validation_info) == 2

    # A step can be added before interrogating, and the standard isn't changed
    validation.col_vals_gt(columns="order_id", value=0).interrogate()
    assert len(_email_standard().steps) == 2
    # Two email columns for each of the standard's steps, and the added step
    assert len(validation.validation_info) == 5

    unversioned = pb.Standard(name="ids", steps=[pb.Step("rows_distinct")])
    assert unversioned.to_validate(tables["orders"]).label == "Standard: ids"
    assert unversioned.to_validate(tables["orders"]).tbl_name is None


def test_step_argument_errors_propagate(tables):
    standard = pb.Standard(name="s", steps=[pb.Step("col_vals_gt", colums="a", value=0)])
    with pytest.raises(TypeError):
        standard.apply(tables)


# ─── Not applicable steps ───────────────────────────────────────────────────────


def test_not_applicable_steps(tables):
    validation = _email_standard().validate(tables["products"], tbl_name="products")
    steps = validation.validation_info
    assert len(steps) == 2
    for step in steps:
        assert step.active is False
        assert not step.eval_error
        assert list(step.notes) == ["not_applicable"]
        assert step.notes["not_applicable"]["text"].startswith("Not applicable — ")
        assert "Not applicable &mdash; " in step.notes["not_applicable"]["markdown"]
        assert step.n is None
    assert validation.all_passed()
    # With no steps to score, the health score is 100
    assert validation.get_health_score() == 100.0

    html = validation.get_tabular_report().as_raw_html()
    assert "Not applicable" in html
    assert "active=False" not in html


def test_not_applicable_needs_a_selector(tables):
    # A missing column named with a string is still an evaluation error
    standard = pb.Standard(name="s", steps=[pb.Step("col_vals_not_null", columns="email")])
    validation = standard.validate(tables["products"])
    step = validation.validation_info[0]
    assert step.eval_error
    assert "not_applicable" not in (step.notes or {})
    assert not validation.all_passed()


def test_unmatched_selector_outside_a_standard_is_an_error(tables):
    validation = (
        pb.Validate(data=tables["products"])
        .col_vals_not_null(columns=pb.matches("email"))
        .interrogate()
    )
    step = validation.validation_info[0]
    assert step.eval_error
    assert "not_applicable" not in (step.notes or {})


def test_not_applicable_note_is_localized(tables):
    validation = pb.Validate(data=tables["products"], locale="fr").col_vals_not_null(
        columns=pb.matches("email")
    )
    validation._unmatched_not_applicable = True
    validation.interrogate()
    note = validation.validation_info[0].notes["not_applicable"]
    assert note["markdown"].startswith("Non applicable &mdash; ")
    assert note["text"].startswith("Non applicable — ")


def test_not_applicable_with_a_lazy_frame(tables):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        validation = _email_standard().validate(tables["products"].lazy())
    assert all(step.active is False for step in validation.validation_info)


# ─── Applying to a dictionary ───────────────────────────────────────────────────


def test_apply_to_a_dictionary(tables):
    standard = _email_standard()
    result = standard.apply(tables)

    assert isinstance(result, pb.StandardResult)
    assert isinstance(result, pb.MultiValidate)
    assert result.standard is standard
    assert result.errors == {}
    assert len(result) == 3
    assert list(result.tables) == ["customers", "orders", "products"]
    assert result.passed is False
    assert result.failing_tables() == ["orders"]
    assert result.not_applicable_tables() == ["products"]

    # The tables are named by the keys, and each is validated separately
    orders = result["orders"]
    assert orders is result.tables["orders"]
    assert orders is result[1]
    assert result[0:2] == [result["customers"], orders]
    assert [step.column for step in orders.validation_info] == [
        "customer_email",
        "billing_email",
        "customer_email",
        "billing_email",
    ]
    assert [step.n_failed for step in orders.validation_info] == [1, 0, 2, 0]
    assert result["customers"].all_passed()

    with pytest.raises(KeyError, match="There's no validation of a table named 'nope'"):
        result["nope"]


def test_apply_with_applies_to(tables):
    standard = _email_standard(applies_to=pb.tbl_contains("o"))
    assert standard.find_tables(tables) == ["customers", "orders", "products"]
    standard = _email_standard(applies_to=pb.tbl_starts_with("c"))
    assert standard.find_tables(tables) == ["customers"]

    # The `applies_to=` of `apply()` takes precedence over that of the standard
    assert standard.find_tables(tables, applies_to=pb.tbl_ends_with("s")) == [
        "customers",
        "orders",
        "products",
    ]
    result = standard.apply(tables, applies_to=pb.tbl_matches("^(orders|products)$"))
    assert list(result.tables) == ["orders", "products"]


def test_apply_reports_and_scores(tables):
    result = _email_standard().apply(tables)

    assert result.get_health_score(by="tbl_name") == {"customers": 100.0, "orders": 81.25}
    assert set(result.get_dimension_scores(by="tbl_name")) == {"customers", "orders"}

    html = result._repr_html_()
    assert "customers" in html and "orders" in html and "products" in html
    assert "Not applicable" in html
    assert "Standard: email-fields v1.0.0" in html

    # The table that the standard doesn't apply to has a badge in its summary line
    assert html.count(">N/A</span>") == 1
    assert 'title="Not applicable"' in html
    assert 'title="Non applicable"' in result.get_tabular_report(lang="fr").as_raw_html()

    df = result.get_dataframe()
    assert set(df["tbl_name"].to_list()) == {"customers", "orders", "products"}
    assert isinstance(result.get_scorecard(), GT)

    # `filter()` gives a `MultiValidate` object of some of the tables
    filtered = result.filter(tbl_name="orders")
    assert len(filtered) == 1


def test_mixed_applicability(tables):
    standard = pb.Standard(
        name="s",
        steps=[
            pb.Step("col_vals_not_null", columns=pb.matches("email")),
            pb.Step("rows_distinct"),
        ],
    )
    result = standard.apply(tables)
    # Only the steps whose selectors match nothing are inactive
    products = result["products"].validation_info
    assert [step.active for step in products] == [False, True]
    assert result.not_applicable_tables() == []
    assert result.failing_tables() == ["orders"]


def test_string_named_column_fails_the_table(tables):
    standard = pb.Standard(name="ids", steps=[pb.Step("col_vals_not_null", columns="order_id")])
    result = standard.apply(tables)
    assert result.failing_tables() == ["customers", "products"]
    assert result.not_applicable_tables() == []


def test_apply_with_unreadable_tables(tables, tmp_path):
    source = {**tables, "missing": str(tmp_path / "missing.csv")}
    result = _email_standard().apply(source)

    assert list(result.tables) == ["customers", "orders", "products"]
    assert list(result.errors) == ["missing"]
    assert isinstance(result.errors["missing"], FileNotFoundError)
    assert result.failing_tables() == ["orders", "missing"]
    assert result.passed is False
    assert "couldn't be read (FileNotFoundError" in repr(result)
    with pytest.raises(KeyError, match="couldn't be read"):
        result["missing"]

    # Even if every readable table passes
    clean = _email_standard().apply({"customers": tables["customers"], "missing": "missing.csv"})
    assert clean.all_passed()
    assert clean.passed is False


def test_apply_with_no_matching_tables(tables):
    with pytest.warns(UserWarning, match="No table of the source was selected"):
        result = _email_standard().apply(tables, applies_to=pb.tbl_starts_with("zzz"))
    assert len(result) == 0
    assert result.tables == {}
    assert result.passed is True
    assert result.failing_tables() == []
    assert "(0 tables)" in repr(result)


def test_apply_with_dictionary_of_paths_and_lazy_frames(tables, tmp_path):
    tables["customers"].write_csv(tmp_path / "customers.csv")
    source = {"customers": tmp_path / "customers.csv", "orders": tables["orders"].lazy()}
    result = _email_standard().apply(source)
    assert result.failing_tables() == ["orders"]
    assert result["customers"].all_passed()


def test_dictionary_keys_must_be_strings(tables):
    with pytest.raises(TypeError, match="names of the tables"):
        _email_standard().find_tables({1: tables["orders"]})


def test_result_repr(tables):
    text = repr(_email_standard().apply(tables))
    assert text.splitlines() == [
        "StandardResult: email-fields v1.0.0 (3 tables)",
        "  customers  2 steps  passed",
        "  orders     4 steps  error",
        "  products   not applicable",
        "All passed: no (2 of 3 tables passed)",
    ]


# ─── Applying to files ──────────────────────────────────────────────────────────


@pytest.fixture
def landing(tables, tmp_path):
    tables["customers"].write_csv(tmp_path / "customers.csv")
    tables["orders"].write_parquet(tmp_path / "orders.parquet")
    tables["products"].write_csv(tmp_path / "products.csv")
    (tmp_path / "README.md").write_text("Not a table")
    (tmp_path / "nested").mkdir()
    tables["orders"].write_csv(tmp_path / "nested" / "other.csv")
    return tmp_path


def test_apply_to_a_directory(landing):
    standard = _email_standard()
    assert standard.find_tables(landing) == ["customers", "orders", "products"]
    assert standard.find_tables(str(landing)) == ["customers", "orders", "products"]

    result = standard.apply(landing)
    assert result.failing_tables() == ["orders"]
    assert result.not_applicable_tables() == ["products"]
    # The files are read lazily
    assert isinstance(result["orders"].data, pl.LazyFrame)


def test_apply_to_a_glob_a_list_and_a_file(landing):
    standard = _email_standard()
    assert standard.find_tables(str(landing / "*.csv")) == ["customers", "products"]
    assert standard.find_tables([landing / "orders.parquet", str(landing / "customers.csv")]) == [
        "orders",
        "customers",
    ]
    assert standard.find_tables(landing / "orders.parquet") == ["orders"]
    assert standard.apply(str(landing / "o*")).failing_tables() == ["orders"]


def test_files_sharing_a_stem(tables, tmp_path):
    tables["orders"].write_csv(tmp_path / "orders.csv")
    tables["orders"].write_parquet(tmp_path / "orders.parquet")
    tables["customers"].write_csv(tmp_path / "customers.csv")
    assert _email_standard().find_tables(tmp_path) == [
        "customers",
        "orders.csv",
        "orders.parquet",
    ]
    (tmp_path / "a").mkdir()
    tables["orders"].write_csv(tmp_path / "a" / "orders.csv")
    paths = [tmp_path / "orders.csv", tmp_path / "a" / "orders.csv"]
    assert _email_standard().find_tables(paths) == [str(path) for path in paths]


def test_empty_directory_and_bad_sources(tmp_path):
    with pytest.warns(UserWarning, match="has no table files"):
        assert _email_standard().find_tables(tmp_path) == []
    with pytest.raises(FileNotFoundError, match="No file, directory"):
        _email_standard().find_tables(tmp_path / "nope")
    with pytest.raises(TypeError, match="To validate a single table, use `validate\\(\\)`"):
        _email_standard().apply(pl.DataFrame({"email": ["a@b.c"]}))


def test_glob_that_matches_nothing_warns(tmp_path):
    with pytest.warns(UserWarning, match="matches no table files"):
        assert _email_standard().find_tables(str(tmp_path / "nothing*.csv")) == []


def test_file_with_glob_characters_in_its_name(tables, tmp_path):
    # The file `orders[1].csv` is read itself, not taken as a pattern that matches `orders1.csv`
    tables["orders"].write_csv(tmp_path / "orders[1].csv")
    tables["customers"].write_csv(tmp_path / "orders1.csv")
    assert _email_standard().find_tables(str(tmp_path / "orders[1].csv")) == ["orders[1]"]
    assert _email_standard().apply(str(tmp_path / "orders[1].csv")).failing_tables() == [
        "orders[1]"
    ]


def test_same_file_twice_is_one_table(tables, tmp_path):
    tables["orders"].write_csv(tmp_path / "orders.csv")
    paths = [tmp_path / "orders.csv", str(tmp_path / "." / "orders.csv")]
    assert _email_standard().find_tables(paths) == ["orders"]
    result = _email_standard().apply(paths)
    assert len(result) == 1
    assert list(result.tables) == ["orders"]


def test_shared_table_names_are_made_unique(tables, tmp_path):
    # The stem of `orders.csv.csv` is the file name of `orders.csv` (which shares its stem with
    # `orders.parquet`), so both are named by their paths
    tables["orders"].write_csv(tmp_path / "orders.csv")
    tables["orders"].write_parquet(tmp_path / "orders.parquet")
    tables["orders"].write_csv(tmp_path / "orders.csv.csv")
    names = _email_standard().find_tables(tmp_path)
    assert len(set(names)) == 3
    assert names == [
        str(tmp_path / "orders.csv"),
        str(tmp_path / "orders.csv.csv"),
        "orders.parquet",
    ]


def test_file_that_isnt_a_table_is_an_error(tables, tmp_path):
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect(str(tmp_path / "warehouse.ddb"))
    con.execute("CREATE TABLE orders AS SELECT 1 AS order_id")
    con.close()
    (tmp_path / "notes.json").write_text("{}")
    tables["orders"].write_csv(tmp_path / "orders.csv")

    # An unsupported file is recorded in `errors` (as an unreadable file is), rather than
    # raising, and a database file gets a hint to use a connection string
    result = _email_standard().apply(str(tmp_path / "warehouse.ddb"))
    assert list(result.errors) == ["warehouse"]
    assert "connection string" in str(result.errors["warehouse"])
    assert f"duckdb://{(tmp_path / 'warehouse.ddb').resolve()}" in str(result.errors["warehouse"])

    result = _email_standard().apply([tmp_path / "notes.json", tmp_path / "orders.csv"])
    assert list(result.errors) == ["notes"]
    assert "only .csv and .parquet files" in str(result.errors["notes"])
    assert result.failing_tables() == ["orders", "notes"]


def test_step_segments_survive_yaml(tmp_path):
    # YAML has no tuples, so a `(column, value)` segment is written as a pair inside a list,
    # which is read back as a segment rather than as two columns to segment by
    data = pl.DataFrame({"region": ["EU", "US", "APAC"], "amount": [1, -2, -3]})
    steps = [
        pb.Step("col_vals_gt", columns="amount", value=0, segments=("region", ["EU", "US"])),
        pb.Step("col_vals_gt", columns="amount", value=0, segments=[("region", "EU"), "region"]),
        pb.Step("col_vals_gt", columns="amount", value=0, segments="region"),
    ]
    standard = pb.Standard(name="segments", steps=steps)
    standard.to_yaml(tmp_path / "segments.yaml")
    back = pb.Standard.from_yaml(tmp_path / "segments.yaml")
    assert back.steps[0].kwargs["segments"] == [("region", ["EU", "US"])]
    assert back.steps[1].kwargs["segments"] == [("region", "EU"), "region"]
    assert back.steps[2].kwargs["segments"] == "region"

    def segment_results(validation):
        return [(info.segments, info.n_passed) for info in validation.validation_info]

    assert segment_results(back.validate(data)) == segment_results(standard.validate(data))
    assert not any(info.eval_error for info in back.validate(data).validation_info)

    # Thresholds given as a tuple are normalized without changing the segments
    step = pb.Step(
        "col_vals_gt", columns="amount", value=0, segments=("region", "EU"), thresholds=(1, 2)
    )
    standard = pb.Standard(name="s", steps=[step])
    assert segment_results(standard.validate(data)) == [(("region", "EU"), 1)]


def test_database_tables_named_like_memtables_are_kept(con):
    con.create_table("customer_memtable_backup", pl.DataFrame({"customer_id": [1]}))
    assert "customer_memtable_backup" in pb.Standard(name="s").find_tables(con)


# ─── Applying to a database ─────────────────────────────────────────────────────


def test_apply_to_a_database(con):
    standard = pb.Standard(
        name="dimension-tables",
        version="2.1.0",
        steps=[
            pb.Step("rows_distinct"),
            pb.Step("col_vals_not_null", columns=pb.everything()),
        ],
        applies_to=pb.tbl_starts_with("dim_"),
    )

    # Without `in_schema()`, only the tables of the default schema are listed
    assert standard.find_tables(con) == ["dim_regions"]
    assert standard.find_tables(con, applies_to=pb.tbl_everything()) == [
        "dim_regions",
        "raw_events",
    ]

    selector = pb.in_schema("marts") & pb.tbl_starts_with("dim_")
    assert standard.find_tables(con, applies_to=selector) == [
        "marts.dim_customers",
        "marts.dim_products",
    ]
    # Tables of the default schema and of `marts`
    assert standard.find_tables(con, applies_to=pb.tbl_starts_with("dim_") | selector) == [
        "dim_regions",
        "marts.dim_customers",
        "marts.dim_products",
    ]
    assert standard.find_tables(con, applies_to=pb.in_schema("main")) == [
        "dim_regions",
        "raw_events",
    ]

    result = standard.apply(con, applies_to=selector)
    assert result.failing_tables() == ["marts.dim_customers"]
    assert result["marts.dim_products"].all_passed()
    assert result["marts.dim_customers"].tbl_name == "marts.dim_customers"

    raw = standard.apply(con, applies_to=pb.tbl_starts_with("raw_"))
    assert raw.failing_tables() == ["raw_events"]
    assert raw["raw_events"].validation_info[0].n_failed == 2


def test_database_leaves_out_memtables(con):
    ibis = pytest.importorskip("ibis")
    memtable = ibis.memtable({"a": [1]})
    con.execute(memtable)
    assert all("memtable" not in name for name in pb.Standard(name="s").find_tables(con))


def test_database_with_an_unknown_schema(con):
    with pytest.raises(ValueError, match="schema 'nope'"):
        pb.Standard(name="s").find_tables(con, applies_to=pb.in_schema("nope"))


def test_apply_to_a_connection_string(tables, tmp_path):
    ibis = pytest.importorskip("ibis")
    path = tmp_path / "warehouse.ddb"
    con = ibis.duckdb.connect(str(path))
    con.create_table("customers", tables["customers"])
    con.create_table("orders", tables["orders"])
    con.disconnect()

    result = _email_standard().apply(f"duckdb:///{path}")
    assert list(result.tables) == ["customers", "orders"]
    assert result.failing_tables() == ["orders"]

    with pytest.raises(ValueError, match="can't have a `::table` part"):
        _email_standard().apply(f"duckdb:///{path}::orders")


def test_table_ref_repr_leaves_out_the_loader():
    ref = _TableRef(name="a", schema=None, qualified="a", load=lambda: None)
    assert "load" not in repr(ref)


# ─── Results files ──────────────────────────────────────────────────────────────


def test_results_files(tables, tmp_path):
    result = _email_standard().apply(tables)
    for name, validation in result.tables.items():
        pb.write_results(validation, filename=name, path=tmp_path)

    loaded = pb.StandardResult.from_files(tmp_path)
    assert isinstance(loaded, pb.StandardResult)
    assert loaded.standard is None
    assert sorted(loaded.tables) == ["customers", "orders", "products"]
    assert loaded.failing_tables() == ["orders"]
    assert loaded.not_applicable_tables() == ["products"]
    assert repr(loaded).startswith("StandardResult (3 tables)")


# ─── YAML ───────────────────────────────────────────────────────────────────────


def test_selector_code_round_trips():
    from pointblank.yaml import _eval_declarative_code

    selectors = [
        pb.tbl_starts_with("dim_"),
        pb.tbl_ends_with("_tmp", case_sensitive=True),
        pb.tbl_contains("orders"),
        pb.tbl_matches(r"^stg_\d+$"),
        pb.tbl_everything(),
        pb.in_schema("marts"),
        (pb.in_schema("marts") & pb.tbl_starts_with("dim_")) | ~pb.tbl_matches("x|y"),
        pb.tbl_everything() - (pb.tbl_ends_with("_tmp") | pb.tbl_contains("bak")),
    ]
    for selector in selectors:
        code = selector._code()
        assert code.startswith(("pb.", "(pb.", "~pb."))
        assert repr(_eval_declarative_code(code)) == repr(selector)

    # Regular expressions are written as raw strings
    assert pb.tbl_matches(r"^stg_\d+$")._code() == r"pb.tbl_matches(r'^stg_\d+$')"
    assert repr(pb.tbl_matches("it's")) == """tbl_matches("it's")"""


def test_to_dict_and_from_dict():
    standard = _email_standard(applies_to=pb.in_schema("marts") & pb.tbl_starts_with("dim_"))
    data = standard.to_dict()

    assert data["name"] == "email-fields"
    assert data["consumers"] == ["analytics"]
    assert data["applies_to"] == {"python": "pb.in_schema('marts') & pb.tbl_starts_with('dim_')"}
    assert data["steps"][0] == {"col_vals_not_null": {"columns": {"python": "pb.matches('email')"}}}
    assert data["thresholds"] == {"warning": 1, "error": 0.2}
    assert pb.Standard.from_dict(data) == standard

    # The optional fields are left out
    minimal = pb.Standard(name="ids", steps=[pb.Step("rows_distinct")])
    assert minimal.to_dict() == {"name": "ids", "steps": ["rows_distinct"]}
    assert pb.Standard.from_dict(minimal.to_dict()) == minimal


def test_yaml_round_trip(tmp_path):
    standard = pb.Standard(
        name="mixed",
        version="2.1",
        description="Selectors of every kind",
        steps=[
            pb.Step("col_vals_not_null", columns=pb.starts_with("id") | pb.ends_with("_id")),
            pb.Step("col_vals_gt", columns=pb.contains("amount") - pb.matches("tax"), value=0),
            pb.Step("col_vals_le", columns=pb.first_n(2, offset=1), value=pb.col("limit")),
            pb.Step("col_vals_ge", columns=~pb.everything(), value=0),
            pb.Step("rows_distinct", thresholds=(1, 2)),
        ],
        applies_to=pb.tbl_everything() - pb.tbl_ends_with("_tmp"),
        thresholds=pb.Thresholds(warning=0.1),
    )
    path = tmp_path / "standards" / "mixed.yaml"
    text = standard.to_yaml(path)

    assert path.read_text(encoding="utf-8") == text
    assert text.startswith("standard:\n  name: mixed\n")
    assert "python: pb.tbl_everything() - pb.tbl_ends_with('_tmp')" in text
    assert pb.Standard.from_yaml(path) == standard
    assert pb.Standard.from_yaml(str(path)).to_yaml() == text

    # The `standard` key at the top level is optional
    path.write_text(
        "name: plain\nsteps:\n  - rows_distinct\n  - col_vals_not_null:\n"
        "      columns:\n        python: pb.ends_with('_id')\n"
        "applies_to:\n  python: pb.tbl_starts_with('dim_')\nthresholds: 3\n",
        encoding="utf-8",
    )
    plain = pb.Standard.from_yaml(path)
    assert plain.name == "plain"
    assert len(plain.steps) == 2
    assert repr(plain.applies_to) == "tbl_starts_with('dim_')"
    assert plain.thresholds == pb.Thresholds(warning=3)


def test_whole_number_version_in_yaml(tmp_path):
    path = tmp_path / "ids.yaml"
    path.write_text("name: ids\nversion: 2\nsteps:\n- rows_distinct\n", encoding="utf-8")

    standard = pb.Standard.from_yaml(path)
    assert standard.version == "2"

    validation = standard.validate(pl.DataFrame({"a": [1, 2]}))
    assert validation.version == "2"
    assert validation.label == "Standard: ids v2"


@pytest.mark.parametrize("version, value", [("1.10", r"float 1\.1"), ("yes", "bool True")])
def test_version_that_is_not_a_string_in_yaml(tmp_path, version, value):
    path = tmp_path / "ids.yaml"
    path.write_text(f"name: ids\nversion: {version}\nsteps:\n- rows_distinct\n", encoding="utf-8")

    # The error comes when the standard is read, not for each table that it's applied to
    with pytest.raises(TypeError, match=rf"Standard version must be a string, got {value} \(in"):
        pb.Standard.from_yaml(path)


@pytest.mark.parametrize(
    "param, value, message",
    [
        ("version", 2, "Standard version must be a string, got int 2"),
        ("owner", ["a"], "Standard owner must be a string, got list"),
        ("description", 5, "Standard description must be a string, got int 5"),
        ("consumers", ["a", 7], "Standard consumers must be a string or a list of strings"),
    ],
)
def test_metadata_that_is_not_a_string(param, value, message):
    with pytest.raises(TypeError, match=message):
        pb.Standard(name="ids", steps=[pb.Step("rows_distinct")], **{param: value})


def test_from_yaml_errors(tmp_path):
    path = tmp_path / "standard.yaml"
    with pytest.raises(FileNotFoundError):
        pb.Standard.from_yaml(path)

    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        pb.Standard.from_yaml(path)

    path.write_text("- rows_distinct\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        pb.Standard.from_yaml(path)

    with pytest.raises(TypeError):
        pb.Standard.from_dict(["name"])
    with pytest.raises(ValueError, match="tables"):
        pb.Standard.from_dict({"name": "x", "steps": ["rows_distinct"], "tables": "dim_*"})
    with pytest.raises(ValueError, match="name"):
        pb.Standard.from_dict({"steps": ["rows_distinct"]})
    with pytest.raises(TypeError, match="table selector"):
        pb.Standard.from_dict(
            {"name": "x", "steps": ["rows_distinct"], "applies_to": {"python": "'dim_'"}}
        )
    with pytest.raises(TypeError):
        pb.Standard.from_dict({"name": "x", "steps": "rows_distinct"})
    with pytest.raises(TypeError, match="mapping"):
        pb.Standard.from_dict({"name": "x", "steps": [3]})


def test_from_yaml_python_code(tmp_path):
    from pointblank.yaml import YAMLValidationError

    path = tmp_path / "standard.yaml"
    path.write_text(
        "name: code\nsteps:\n  - col_vals_gt:\n      columns: a\n"
        "      value:\n        python: len('abc')\n",
        encoding="utf-8",
    )
    with pytest.raises(YAMLValidationError, match="allow_python=True"):
        pb.Standard.from_yaml(path)
    assert pb.Standard.from_yaml(path, allow_python=True).steps[0].kwargs["value"] == 3


def test_to_yaml_needs_serializable_steps():
    standard = pb.Standard(
        name="callable", steps=[pb.Step("col_vals_gt", columns="a", value=0, pre=lambda df: df)]
    )
    with pytest.raises((TypeError, ValueError)):
        standard.to_yaml()


# ─── Registry ───────────────────────────────────────────────────────────────────


@pytest.fixture
def registry_dir(tmp_path):
    directory = tmp_path / "standards"
    _email_standard().to_yaml(directory / "email-fields.yaml")
    pb.Standard(
        name="dimension-keys",
        steps=[pb.Step("rows_distinct")],
        applies_to=pb.tbl_starts_with("dim_"),
    ).to_yaml(directory / "dims" / "dimension-keys.yml")
    # Hidden files and directories and other files are skipped
    (directory / ".drafts").mkdir()
    pb.Standard(name="draft", steps=[pb.Step("rows_distinct")]).to_yaml(
        directory / ".drafts" / "draft.yaml"
    )
    (directory / "README.md").write_text("The standards")
    return directory


def test_registry(registry_dir, tables):
    registry = pb.StandardsRegistry(registry_dir)

    assert registry.list_standards() == ["email-fields", "dimension-keys"]
    assert len(registry) == 2
    assert "email-fields" in registry and "draft" not in registry
    assert registry["email-fields"] == _email_standard()
    assert [standard.name for standard in registry] == ["email-fields", "dimension-keys"]
    assert list(registry.standards) == ["email-fields", "dimension-keys"]
    with pytest.raises(KeyError, match="'email-fields', 'dimension-keys'"):
        registry["nope"]

    text = repr(registry).splitlines()
    assert text[0].endswith("(2 standards)")
    assert "v1.0.0, 2 steps, applies to every table  [email-fields.yaml]" in text[1]
    assert "applies to tbl_starts_with('dim_')" in text[2]

    tables = {**tables, "dim_regions": pl.DataFrame({"id": [1, 1]})}
    assert registry.find_tables(tables) == {
        "email-fields": ["customers", "orders", "products", "dim_regions"],
        "dimension-keys": ["dim_regions"],
    }
    results = registry.apply_all(tables)
    assert list(results) == ["email-fields", "dimension-keys"]
    assert isinstance(results["email-fields"], pb.StandardResult)
    assert results["email-fields"].failing_tables() == ["orders"]
    assert results["dimension-keys"].failing_tables() == ["dim_regions"]


def test_registry_with_a_connection_string(registry_dir, tables, tmp_path):
    pytest.importorskip("ibis")
    import ibis

    database = tmp_path / "warehouse.ddb"
    con = ibis.duckdb.connect(database)
    con.create_table("customers", tables["customers"])
    con.create_table("dim_regions", pl.DataFrame({"id": [1, 2]}))
    con.disconnect()

    results = pb.StandardsRegistry(registry_dir).apply_all(f"duckdb://{database}")
    assert results["email-fields"].passed
    assert list(results["dimension-keys"].tables) == ["dim_regions"]


def test_registry_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        pb.StandardsRegistry(tmp_path / "nope")
    (tmp_path / "file.yaml").write_text("name: x\nsteps: [rows_distinct]\n")
    with pytest.raises(NotADirectoryError, match="from_yaml"):
        pb.StandardsRegistry(tmp_path / "file.yaml")

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.warns(UserWarning, match="has no standards"):
        assert len(pb.StandardsRegistry(empty)) == 0

    duplicates = tmp_path / "duplicates"
    pb.Standard(name="same", steps=[pb.Step("rows_distinct")]).to_yaml(duplicates / "a.yaml")
    pb.Standard(name="same", steps=[pb.Step("rows_complete")]).to_yaml(duplicates / "b.yaml")
    with pytest.raises(ValueError, match="Two standards are named 'same'"):
        pb.StandardsRegistry(duplicates)

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "bad.yaml").write_text("name: bad\nsteps: [not_a_method]\n")
    with pytest.raises(ValueError, match="bad.yaml"):
        pb.StandardsRegistry(broken)

    # A standard with a misspelled field is still an error (it has a name)
    (broken / "bad.yaml").write_text("name: bad\nstpes: [rows_distinct]\n")
    with pytest.raises(ValueError, match="unknown fields: 'stpes'"):
        pb.StandardsRegistry(broken)


def test_registry_skips_other_kinds_of_yaml(registry_dir):
    # A contract, a validation and a Hydra config kept with the standards are skipped
    pb.Contract(name="orders", steps=[pb.Step("rows_distinct")]).to_yaml(
        registry_dir / "orders-contract.yaml"
    )
    (registry_dir / "validation.yaml").write_text("tbl: small_table\nsteps:\n- rows_distinct\n")
    (registry_dir / "config.yml").write_text("defaults:\n- _self_\nthreshold: 3\n")

    with pytest.warns(UserWarning, match="doesn't hold a standard") as record:
        registry = pb.StandardsRegistry(registry_dir)

    skipped = [str(w.message) for w in record if "doesn't hold a standard" in str(w.message)]
    assert len(skipped) == 3
    for name in ["orders-contract.yaml", "validation.yaml", "config.yml"]:
        assert any(name in message for message in skipped)
    assert registry.list_standards() == ["email-fields", "dimension-keys"]


# ─── The report ─────────────────────────────────────────────────────────────────


def test_report_has_an_estate_header(tables):
    source = {**tables, "missing": "missing.csv"}
    result = _email_standard().apply(source)
    report = result.get_tabular_report()
    html = report._repr_html_() if hasattr(report, "_repr_html_") else str(report)

    assert "Standard: email-fields v1.0.0" in html
    assert ">FAIL<" in html
    for caption in ["TABLES", "Not applicable", "Couldn&#x27;t be read"]:
        assert caption in html
    key = re.search(r'id="pb-mv-unreadable-([0-9a-f]{8})"', html).group(1)
    assert "FileNotFoundError" in html
    assert f'href="#pb-mv-unreadable-{key}"' in html

    # A standard that every table passes
    clean = _email_standard().apply({"customers": tables["customers"]})
    html = clean._repr_html_()
    assert ">PASS<" in html
    assert "pb-mv-unreadable" not in html
    assert "Couldn&#x27;t be read" not in html and "Not applicable" not in html


def test_report_title_and_language(tables):
    result = _email_standard().apply(tables)
    assert result._default_title("en") == "Standard: email-fields v1.0.0"
    for mode in ("wide", "summary"):
        assert "Standard: email-fields v1.0.0" in result.get_tabular_report(mode=mode).as_raw_html()

    html = result.get_tabular_report(lang="fr")._repr_html_()
    assert "ÉCHEC" in html and "Non applicable" in html

    # A title that's given is used
    html = result.get_tabular_report(title="Nightly")._repr_html_()
    assert "Nightly" in html

    # A MultiValidate keeps its own title
    assert pb.MultiValidate(*result)._default_title("en") == "Pointblank Validations"


def test_unreadable_file_is_an_error(tmp_path, tables):
    tables["customers"].write_csv(tmp_path / "customers.csv")
    (tmp_path / "broken.parquet").write_text("not a parquet file")
    result = _email_standard().apply(tmp_path)
    assert list(result.tables) == ["customers"]
    assert list(result.errors) == ["broken"]
    assert result.failing_tables() == ["broken"]
