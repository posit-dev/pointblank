"""Tests for the CDISC submission-package conformance model."""

import json
import shutil
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import pointblank as pb
from pointblank.metadata._submission import ConformanceReport, SubmissionPackage


# ── Fixtures ─────────────────────────────────────────────────────────────────


def _dm(usubjids=("S1-001", "S1-002", "S1-003")):
    n = len(usubjids)
    return pd.DataFrame(
        {
            "STUDYID": ["S1"] * n,
            "DOMAIN": ["DM"] * n,
            "USUBJID": list(usubjids),
            "SUBJID": [u.split("-")[-1] for u in usubjids],
            "ARMCD": ["A", "B", "A"][:n],
            "ARM": ["Arm A", "Arm B", "Arm A"][:n],
            "COUNTRY": ["USA"] * n,
        }
    )


def _ae(usubjids):
    n = len(usubjids)
    return pd.DataFrame(
        {
            "STUDYID": ["S1"] * n,
            "DOMAIN": ["AE"] * n,
            "USUBJID": list(usubjids),
            "AESEQ": list(range(1, n + 1)),
            "AETERM": ["Headache", "Nausea", "Fever"][:n],
        }
    )


# ── Construction & accessors ─────────────────────────────────────────────────


def test_construction_and_accessors():
    study = SubmissionPackage(datasets={"dm": _dm(), "AE": _ae(["S1-001", "S1-002"])})
    # Keys normalized to uppercase
    assert study.domains == ["AE", "DM"]
    assert "DM" in study
    assert "dm" in study
    assert len(study) == 2
    assert study.get_dataset("dm").shape[0] == 3
    assert study["AE"].shape[0] == 2

    with pytest.raises(KeyError):
        study.get_dataset("LB")


def test_top_level_exports():
    assert pb.SubmissionPackage is SubmissionPackage
    assert pb.ConformanceReport is ConformanceReport


def test_subject_ids_and_orphans():
    study = SubmissionPackage(datasets={"DM": _dm(), "AE": _ae(["S1-001", "S1-999"])})
    assert study.subject_ids("DM") == {"S1-001", "S1-002", "S1-003"}
    assert study.subject_ids("MISSING") == set()
    assert study.orphan_ids("AE", "DM") == {"S1-999"}


def test_summary_and_repr():
    study = SubmissionPackage(datasets={"DM": _dm()}, ct_version="2024-03-29", study_id="XYZ")
    s = study.summary()
    assert "XYZ" in s
    assert "2024-03-29" in s
    assert "DM" in s
    assert "SubmissionPackage" in repr(study)


# ── Conformance: pass path ───────────────────────────────────────────────────


def test_conformance_clean_passes():
    study = SubmissionPackage(datasets={"DM": _dm(), "AE": _ae(["S1-001", "S1-002"])})
    report = study.validate_conformance(engine="validate")
    assert isinstance(report, ConformanceReport)
    assert report.all_passed()
    assert report.issues() == []
    assert report.n_datasets == 2
    summ = report.summary()
    assert summ["AE"]["all_passed"] is True
    assert summ["DM"]["n_steps"] > 0


def test_conformance_summary_step_turned_off_is_not_failed():
    study = SubmissionPackage(datasets={"DM": _dm(), "AE": _ae(["S1-001", "S1-002"])})
    report = study.validate_conformance(engine="validate")

    # A step turned off with `active=` is left with no results, as by `interrogate()`
    step = report.validations["DM"].validation_info[0]
    step.active = False
    step.all_passed = None

    summ = report.summary()
    assert summ["DM"]["n_steps_failed"] == 0
    assert summ["DM"]["all_passed"] is True


# ── Conformance: USUBJID referential integrity ───────────────────────────────


def test_referential_integrity_flags_orphan_usubjid():
    study = SubmissionPackage(datasets={"DM": _dm(), "AE": _ae(["S1-001", "S1-999"])})
    report = study.validate_conformance(engine="validate")
    assert not report.all_passed()
    issues = report.issues()
    assert any(i["dataset"] == "AE" for i in issues)

    # The failing step is the referential specially() check
    ae = report["AE"]
    ref_steps = [s for s in ae.validation_info if s.brief and "exist in DM" in s.brief]
    assert len(ref_steps) == 1
    assert ref_steps[0].n_failed == 1


def test_no_dm_means_no_referential_check():
    # Without DM there is no reference set, so no referential check is added.
    study = SubmissionPackage(datasets={"AE": _ae(["S1-001", "S1-002"])})
    report = study.validate_conformance(engine="validate")
    ae = report["AE"]
    assert not any(s.brief and "exist in DM" in s.brief for s in ae.validation_info)


def test_polars_datasets_supported():
    study = SubmissionPackage(
        datasets={
            "DM": pl.from_pandas(_dm()),
            "AE": pl.from_pandas(_ae(["S1-001", "S1-999"])),
        }
    )
    report = study.validate_conformance(engine="validate")
    assert not report.all_passed()


# ── Conformance: SUPP-- linkage ──────────────────────────────────────────────


def _suppae(idvarvals):
    n = len(idvarvals)
    return pd.DataFrame(
        {
            "STUDYID": ["S1"] * n,
            "RDOMAIN": ["AE"] * n,
            "USUBJID": ["S1-001"] * n,
            "IDVAR": ["AESEQ"] * n,
            "IDVARVAL": [str(v) for v in idvarvals],
            "QNAM": ["AESOC"] * n,
            "QLABEL": ["Body System"] * n,
            "QVAL": ["x"] * n,
        }
    )


def test_supp_idvar_resolution_pass():
    ae = _ae(["S1-001"])  # AESEQ == 1
    study = SubmissionPackage(datasets={"DM": _dm(), "AE": ae, "SUPPAE": _suppae([1])})
    report = study.validate_conformance(engine="validate")
    supp = report["SUPPAE"]
    idvar_steps = [s for s in supp.validation_info if s.brief and "IDVAR" in s.brief]
    assert len(idvar_steps) == 1
    assert idvar_steps[0].n_failed == 0


def test_supp_idvar_resolution_flags_dangling_link():
    ae = _ae(["S1-001"])  # AESEQ == 1 only
    study = SubmissionPackage(datasets={"DM": _dm(), "AE": ae, "SUPPAE": _suppae([99])})
    report = study.validate_conformance(engine="validate")
    supp = report["SUPPAE"]
    idvar_steps = [s for s in supp.validation_info if s.brief and "IDVAR" in s.brief]
    assert idvar_steps[0].n_failed == 1


def _idvar_results(make, parent, idvarvals):
    """Whether each `IDVARVAL` resolves to a parent record of the same subject."""
    n = len(idvarvals)
    ae = make({"USUBJID": ["S1-001"] * len(parent), "AESEQ": parent})
    supp = make(
        {
            "RDOMAIN": ["AE"] * n,
            "USUBJID": ["S1-001"] * n,
            "IDVAR": ["AESEQ"] * n,
            "IDVARVAL": idvarvals,
        }
    )
    return SubmissionPackage(datasets={"AE": ae})._supp_idvar_expr()(supp)


def _pandas_object(data):
    return pd.DataFrame({k: pd.Series(v, dtype=object) for k, v in data.items()})


_MAKERS = pytest.mark.parametrize(
    "make", [pl.DataFrame, pd.DataFrame, pa.table], ids=["polars", "pandas", "pyarrow"]
)


@_MAKERS
@pytest.mark.parametrize(
    "parent, idvarvals, expected",
    [
        # An integral value matches its integer text and its own text
        ([1.0, 2.0, 2.5], ["1", "1.0", "2", "2.5", "3", "3.0"], [True] * 4 + [False] * 2),
        ([-0.0], ["0", "-0.0", "1"], [True, True, False]),
        ([Decimal("1.0")], ["1", "1.0", "2"], [True, True, False]),
        ([1, 2], [1.0, 2.0, 3.0], [True, True, False]),
    ],
)
def test_supp_idvar_integral_values(make, parent, idvarvals, expected):
    assert _idvar_results(make, parent, idvarvals) == expected


@_MAKERS
@pytest.mark.parametrize(
    "parent, idvarvals, expected",
    [
        ([1, 2], ["1", "2", "1.0", "3"], [True, True, False, False]),
        # Text isn't read as a number, on either side
        ([1.0], ["01", " 1 ", "1.00"], [False] * 3),
        (["01", " 1 "], ["01", " 1 ", "1", "1.0"], [True, True, False, False]),
        (["nan", "inf"], ["nan", "inf"], [True, True]),
    ],
)
def test_supp_idvar_text_is_exact(make, parent, idvarvals, expected):
    assert _idvar_results(make, parent, idvarvals) == expected


@_MAKERS
def test_supp_idvar_missing_or_nonfinite_never_matches(make):
    numbers = [float("nan"), float("inf"), float("-inf"), None]
    texts = ["nan", "inf", "-inf", "None"]
    assert _idvar_results(make, numbers, texts) == [False] * 4
    assert _idvar_results(make, texts, numbers) == [False] * 4
    assert _idvar_results(make, numbers, numbers) == [False] * 4


@pytest.mark.parametrize(
    "value, matches, others",
    [
        (np.float64(1.0), ["1", "1.0"], ["0"]),
        (np.float32(1.0), ["1", "1.0"], ["0"]),
        (np.int64(1), ["1"], ["0"]),
        # A bool isn't a number
        (True, ["True"], ["1", "1.0"]),
        (sys.float_info.max, [str(int(sys.float_info.max)), str(sys.float_info.max)], ["0"]),
        # Too large for an integer's text
        (Decimal("1E+5000"), ["1E+5000"], ["0"]),
    ],
)
def test_supp_idvar_object_values(value, matches, others):
    results = _idvar_results(_pandas_object, [value], matches + others)
    assert results == [True] * len(matches) + [False] * len(others)


@pytest.mark.parametrize(
    "value",
    [
        pd.NA,
        pd.NaT,
        np.datetime64("NaT", "ns"),
        np.timedelta64("NaT", "ns"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("inf"),
    ],
)
def test_supp_idvar_object_missing_or_nonfinite(value):
    assert _idvar_results(_pandas_object, [value], [str(value)]) == [False]
    assert _idvar_results(_pandas_object, [str(value)], [value]) == [False]


@pytest.mark.parametrize(
    "missing, present",
    [
        (np.datetime64("NaT", "ns"), np.datetime64("2024-01-02")),
        (np.timedelta64("NaT", "ns"), np.timedelta64(5, "ns")),
    ],
    ids=["datetime64", "timedelta64"],
)
@pytest.mark.parametrize("text_in_parent", [False, True])
def test_supp_idvar_numpy_nat_conformance(missing, present, text_in_parent):
    values, texts = [missing, present, present], ["NaT", str(present), str(present)]
    parent, idvarvals = (texts, values) if text_in_parent else (values, texts)
    ae = _ae(["S1-001"] * 3).assign(AESEQ=pd.Series(parent, dtype=object))
    supp = _suppae([1, 2, 3]).assign(IDVARVAL=pd.Series(idvarvals, dtype=object))
    study = SubmissionPackage(datasets={"DM": _dm(), "AE": ae, "SUPPAE": supp})

    report = study.validate_conformance(engine="validate")["SUPPAE"]
    (step,) = [s for s in report.validation_info if s.brief and "IDVAR" in s.brief]
    # Only the two rows with the value that isn't missing match
    assert (step.n_passed, step.n_failed) == (2, 1)


def test_supp_idvar_from_xpt_folder(tmp_path):
    pyreadstat = pytest.importorskip("pyreadstat")
    datasets = {"DM": _dm(), "AE": _ae(["S1-001", "S1-001"]), "SUPPAE": _suppae([1, 2, 99])}
    for name, df in datasets.items():
        pyreadstat.write_xport(df, str(tmp_path / f"{name.lower()}.xpt"), table_name=name)

    study = SubmissionPackage.from_folder(tmp_path)
    assert study["AE"]["AESEQ"].tolist() == [1.0, 2.0]
    assert study["AE"]["AESEQ"].dtype == "float64"

    supp = study.validate_conformance(engine="validate")["SUPPAE"]
    (step,) = [s for s in supp.validation_info if s.brief and "IDVAR" in s.brief]
    assert (step.n_passed, step.n_failed) == (2, 1)


def test_supp_rdomain_must_be_present():
    supp = _suppae([1, 1])  # two rows
    supp["RDOMAIN"] = "ZZ"  # not a present domain
    study = SubmissionPackage(datasets={"DM": _dm(), "AE": _ae(["S1-001"]), "SUPPAE": supp})
    report = study.validate_conformance(engine="validate")
    supp_v = report["SUPPAE"]
    rdom_steps = [s for s in supp_v.validation_info if s.brief and "RDOMAIN" in s.brief]
    assert rdom_steps[0].n_failed == 2


# ── Conformance: ADaM traceability ───────────────────────────────────────────


def _adsl(usubjids=("S1-001", "S1-002")):
    n = len(usubjids)
    return pd.DataFrame(
        {
            "STUDYID": ["S1"] * n,
            "USUBJID": list(usubjids),
            "SUBJID": [u.split("-")[-1] for u in usubjids],
            "ARM": ["Arm A", "Arm B"][:n],
            "ARMCD": ["A", "B"][:n],
            "TRT01P": ["Arm A", "Arm B"][:n],
            "AGE": [40, 50][:n],
            "SEX": ["M", "F"][:n],
            "RACE": ["WHITE", "ASIAN"][:n],
            "COUNTRY": ["USA", "USA"][:n],
            "SAFFL": ["Y", "Y"][:n],
        }
    )


def test_adam_adsl_traces_to_dm():
    # ADSL has a subject not in DM
    study = SubmissionPackage(
        datasets={"DM": _dm(["S1-001", "S1-002"]), "ADSL": _adsl(["S1-001", "S1-777"])},
        standard="adamig",
        standard_version="1.1",
    )
    report = study.validate_conformance(engine="validate")
    adsl = report["ADSL"]
    trace = [s for s in adsl.validation_info if s.brief and "trace to DM" in s.brief]
    assert trace[0].n_failed == 1


def test_adam_dataset_traces_to_adsl():
    adae = pd.DataFrame(
        {
            "STUDYID": ["S1"],
            "USUBJID": ["S1-777"],  # not in ADSL
            "TRT01A": ["Arm A"],
            "AESEQ": [1],
            "AETERM": ["Headache"],
            "TRTEMFL": ["Y"],
        }
    )
    study = SubmissionPackage(
        datasets={"DM": _dm(), "ADSL": _adsl(["S1-001", "S1-002"]), "ADAE": adae},
        standard="adamig",
        standard_version="1.1",
    )
    report = study.validate_conformance(engine="validate")
    adae_v = report["ADAE"]
    trace = [s for s in adae_v.validation_info if s.brief and "trace to ADSL" in s.brief]
    assert trace[0].n_failed == 1


# ── cross_dataset=False disables the extra checks ────────────────────────────


def test_cross_dataset_can_be_disabled():
    study = SubmissionPackage(datasets={"DM": _dm(), "AE": _ae(["S1-001", "S1-999"])})
    report = study.validate_conformance(cross_dataset=False, engine="validate")
    ae = report["AE"]
    assert not any(s.brief and "exist in DM" in s.brief for s in ae.validation_info)


# ── Report API ───────────────────────────────────────────────────────────────


def test_report_issues_and_html():
    study = SubmissionPackage(datasets={"DM": _dm(), "AE": _ae(["S1-001", "S1-999"])})
    report = study.validate_conformance(engine="validate")
    issues = report.issues()
    assert all({"dataset", "step", "assertion", "n_failed"} <= set(i) for i in issues)
    html = report._repr_html_()
    assert "Conformance Report" in html
    assert "AE" in html
    assert "not-a-dataset".upper() not in html
    # repr text
    assert "ConformanceReport" in repr(report)


def test_report_agency_recorded():
    study = SubmissionPackage(datasets={"DM": _dm()})
    report = study.validate_conformance(agency="FDA", engine="validate")
    assert report.agency == "FDA"
    assert "FDA" in report._repr_html_()


# ── from_folder ingestion ────────────────────────────────────────────────────


def test_from_folder_xpt_and_define_autodetect():
    src = pb.load_metadata_example("dm.xpt")
    define_src = pb.load_metadata_example("define.xml")
    d = Path(tempfile.mkdtemp())
    shutil.copy(src, d / "dm.xpt")
    shutil.copy(define_src, d / "define.xml")

    study = SubmissionPackage.from_folder(d)
    assert study.domains == ["DM"]
    assert study.get_dataset("DM").shape[0] == 5
    # Define-XML auto-detected and lazily importable
    assert study.define is not None
    assert study.metadata is not None

    report = study.validate_conformance(engine="validate")
    assert report.all_passed()


def test_from_folder_rejects_non_directory():
    with pytest.raises(NotADirectoryError):
        SubmissionPackage.from_folder(pb.load_metadata_example("dm.xpt"))


def test_from_folder_dataset_json():
    # Dataset-JSON 1.1 columns/rows layout
    doc = {
        "datasetJSONVersion": "1.1.0",
        "name": "DM",
        "columns": [
            {"name": "STUDYID"},
            {"name": "DOMAIN"},
            {"name": "USUBJID"},
            {"name": "SUBJID"},
            {"name": "ARMCD"},
            {"name": "ARM"},
            {"name": "COUNTRY"},
        ],
        "rows": [
            ["S1", "DM", "S1-001", "001", "A", "Arm A", "USA"],
            ["S1", "DM", "S1-002", "002", "B", "Arm B", "USA"],
        ],
    }
    d = Path(tempfile.mkdtemp())
    (d / "dm.json").write_text(json.dumps(doc))
    study = SubmissionPackage.from_folder(d)
    assert study.domains == ["DM"]
    assert study.get_dataset("DM").shape == (2, 7)
    assert study.subject_ids("DM") == {"S1-001", "S1-002"}


# ── Built-in rules engine inputs ─────────────────────────────────────────────


def test_rules_engine_uses_define_metadata_package():
    # A `define` given as an imported MetadataPackage activates the Define-XML rules, just as a
    # path to define.xml does.
    define_path = pb.load_metadata_example("define.xml")
    dm = _dm()

    from_path = SubmissionPackage(datasets={"DM": dm}, define=define_path)
    from_pkg = SubmissionPackage(datasets={"DM": dm}, define=pb.import_metadata(define_path))

    counts_path = from_path.validate_conformance().summary()["status_counts"]
    counts_pkg = from_pkg.validate_conformance().summary()["status_counts"]
    assert "not_applicable" not in counts_path
    assert counts_pkg == counts_path


def test_validate_sdtmig_unknown_version_raises():
    with pytest.raises(ValueError, match="3-3"):
        pb.validate_sdtmig({"DM": _dm()}, version="3.3")
